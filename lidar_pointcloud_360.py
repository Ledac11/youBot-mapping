    # lidar_pointcloud_360.py
# 360-degree LiDAR reader + object detection for dynamic path planning.
#
# Coordinate convention (CoppeliaSim / youBot):
#   Robot local frame: +X = right, +Y = FRONT (forward facing)
#   This module converts local sensor readings to world frame before returning.
#
# How it integrates with main_script_dstar_lite.py:
#   1. Create one LidarObjectDetector per leg (or reuse across legs).
#   2. Call detector.update(sim) every control step or before each replan.
#   3. Call detector.get_detected_obstacle_positions() to get [(wx, wy, dist), ...]
#      and pass those world positions to plan_from_world_pose_to_goal() as
#      extra_obstacle_positions.
#
# Requires: numpy (optional – falls back to pure-Python if missing)

import math
from collections import deque

try:
    import numpy as np
    _NUMPY = True
except ImportError:
    _NUMPY = False

# ── Module-level defaults (can be overridden before instantiation) ────────────
DEFAULT_MAX_RANGE      = 3.5    # metres  – ignore points beyond this distance
DEFAULT_MIN_RANGE      = 0.005   # metres  – ignore points closer than this (noise)
DEFAULT_CLUSTER_RADIUS = 0.1   # metres  – group points in this radius as one object
DEFAULT_MIN_CLUSTER_PTS= 2      # minimum LiDAR points to count as a real object
HISTORY_SIZE           = 6      # scans to keep for temporal smoothing


# ── Utility: simple DBSCAN-like single-pass cluster ──────────────────────────

def _cluster_points(points_xy, eps):
    """
    Very fast single-pass clustering (suitable for real-time use).
    points_xy : list of (x, y) tuples
    eps       : cluster merge radius in metres
    Returns   : list of clusters, each cluster is a list of (x, y)
    """
    clusters = []
    used = [False] * len(points_xy)

    for i, pt in enumerate(points_xy):
        if used[i]:
            continue
        cluster = [pt]
        used[i] = True
        for j in range(i + 1, len(points_xy)):
            if used[j]:
                continue
            dx = points_xy[j][0] - pt[0]
            dy = points_xy[j][1] - pt[1]
            if math.sqrt(dx * dx + dy * dy) <= eps:
                cluster.append(points_xy[j])
                used[j] = True
        clusters.append(cluster)
    return clusters


def _cluster_centroid(cluster):
    """Return the mean (x, y) of a list of (x, y) points."""
    n  = len(cluster)
    cx = sum(p[0] for p in cluster) / n
    cy = sum(p[1] for p in cluster) / n
    return cx, cy


# ── Main class ────────────────────────────────────────────────────────────────

class LidarObjectDetector:
    """
    Reads 360° Hokuyo data from CoppeliaSim, converts to world coordinates,
    clusters into discrete obstacles, and exposes detected positions for
    D* Lite path planning.

    Usage inside main_script_dstar_lite.py
    ──────────────────────────────────────
        from lidar_pointcloud_360 import LidarObjectDetector

        # Initialise once (after sim objects are available):
        lidar = LidarObjectDetector(sim)

        # Every replan or control cycle:
        lidar.update()

        # Get obstacle positions to inject into D* Lite grid:
        lidar_obstacles = lidar.get_detected_obstacle_positions()
        # → [(world_x, world_y, distance), ...]

    Coordinate note
    ───────────────
        CoppeliaSim youBot: local sensor +Y points to the FRONT of the robot.
        Raw getLaserData returns points in sensor-local frame where
            lx = lateral (right +),  ly = forward (front +)
        This module rotates them to world frame using the robot's current yaw.
    """

    def __init__(
        self,
        sim,
        max_range: float      = DEFAULT_MAX_RANGE,
        min_range: float      = DEFAULT_MIN_RANGE,
        cluster_eps: float    = DEFAULT_CLUSTER_RADIUS,
        min_cluster_pts: int  = DEFAULT_MIN_CLUSTER_PTS,
        verbose: bool         = False,
    ):
        """
        Parameters
        ----------
        sim           : CoppeliaSim ZMQ API handle (already connected).
        max_range     : Ignore LiDAR returns farther than this (metres).
        min_range     : Ignore LiDAR returns closer than this (noise floor).
        cluster_eps   : Merge points within this radius into one obstacle.
        min_cluster_pts: Minimum points per cluster to count as real obstacle.
        verbose       : Print each scan result to stdout.
        """
        self._sim             = sim
        self.max_range        = max_range
        self.min_range        = min_range
        self.cluster_eps      = cluster_eps
        self.min_cluster_pts  = min_cluster_pts
        self.verbose          = verbose

        # Resolved on first update() call
        self._hokuyo_script   = None
        self._robot_handle    = None
        self._resolved        = False

        # Latest detection results
        self._detected: list[dict] = []   # [{'wx': , 'wy': , 'dist': , 'pts': N}]
        self._raw_world_pts: list = []   # list of (wx, wy, dist, angle)

        # Scan history for temporal filtering (optional)
        self._history: deque = deque(maxlen=HISTORY_SIZE)

        print("[LidarOD] LidarObjectDetector initialised "
              f"(max={max_range}m, cluster_eps={cluster_eps}m, "
              f"min_pts={min_cluster_pts})")

    # ── Handle resolution ─────────────────────────────────────────────────────

    def _resolve(self):
        """Resolve CoppeliaSim object handles (called lazily on first update)."""
        sim = self._sim
        try:
            hokuyo_obj = sim.getObject('/youBot/fastHokuyo')
            # sim.setObjectVisibility(hokuyo_obj, 0)
        except Exception:
            try:
                hokuyo_obj = sim.getObject('./fastHokuyo')
                # sim.setObjectVisibility(hokuyo_obj, 0)
            except Exception as e:
                print(f"[LidarOD] Cannot find fastHokuyo sensor: {e}")
                return False

        try:
            script_handle = sim.getScript(sim.scripttype_childscript, hokuyo_obj)
        except Exception as e:
            print(f"[LidarOD] Cannot get child script on fastHokuyo: {e}")
            return False

        if script_handle is None or script_handle < 0:
            print("[LidarOD] No child script found on fastHokuyo.")
            return False

        self._hokuyo_script = script_handle
        self._hokuyo_handle = hokuyo_obj

        try:
            self._robot_handle = sim.getObject('/youBot')
        except Exception as e:
            print(f"[LidarOD] Cannot find /youBot handle: {e}")
            return False

        self._resolved = True
        print(f"[LidarOD] Handles resolved: hokuyo_script={self._hokuyo_script}, "
              f"robot={self._robot_handle}")
        return True

    # ── Raw data fetch ────────────────────────────────────────────────────────

    def _get_laser_flat(self) -> list:
        """
        Call getLaserData on the Hokuyo child script.
        Returns flat list [x0, y0, z0, x1, y1, z1, ...] in sensor-local coords,
        or [] on failure.
        """
        try:
            result = self._sim.callScriptFunction(
                'getLaserData', self._hokuyo_script
            )
            if result and len(result) >= 1 and result[0]:
                return list(result[0])
        except Exception as e:
            if self.verbose:
                print(f"[LidarOD] getLaserData error: {e}")
        return []

    def _get_sensor_pose(self):
        """Return (hx, hy, yaw_rad) of the Hokuyo sensor in world frame."""
        pos   = self._sim.getObjectPosition(self._hokuyo_handle, -1)
        euler = self._sim.getObjectOrientation(self._hokuyo_handle, -1)
        return pos[0], pos[1], euler[2]

    # ── Point processing ──────────────────────────────────────────────────────

    def _parse_points(self, flat_pts, hx, hy, yaw):
        """
        Convert flat LiDAR data to world-frame (wx, wy, distance, angle) tuples.
        """
        cos_y = math.cos(yaw)
        sin_y = math.sin(yaw)
        out   = []

        for i in range(0, len(flat_pts) - 2, 3):
            lx = flat_pts[i]      
            ly = flat_pts[i + 1]  

            dist = math.sqrt(lx * lx + ly * ly)
            if dist < self.min_range or dist > self.max_range:
                continue
                
            angle = math.atan2(ly, lx)

            # Rotate from sensor-local to world frame using the sensor's own world yaw
            wx = hx + cos_y * lx - sin_y * ly
            wy = hy + sin_y * lx + cos_y * ly

            out.append((wx, wy, dist, angle))
        return out

    # ── Clustering ────────────────────────────────────────────────────────────

    def _cluster_to_objects(self, world_pts):
        """
        Group world-frame points into discrete obstacles.
        Returns list of dicts:
        """
        if not world_pts:
            return []

        xy_only = [(p[0], p[1]) for p in world_pts]
        # map (wx, wy) to (dist, angle)
        dist_map = {(p[0], p[1]): (p[2], p[3]) for p in world_pts}

        clusters = _cluster_points(xy_only, self.cluster_eps)

        objects = []
        for cl in clusters:
            if len(cl) < self.min_cluster_pts:
                continue
            cx, cy = _cluster_centroid(cl)
            
            # Use distance and angle of the nearest point in the cluster as representative
            cl_info = [dist_map.get(p, (self.max_range, 0.0)) for p in cl]
            min_info = min(cl_info, key=lambda x: x[0])
            
            objects.append({
                'wx':   cx,
                'wy':   cy,
                'dist': min_info[0],
                'angle': min_info[1],
                'pts':  len(cl),
            })
        return objects

    # ── Public API ────────────────────────────────────────────────────────────

    def update(self) -> bool:
        """
        Perform one full LiDAR scan + object detection cycle.

        Call this once per control step or before each D* Lite replan.

        Returns True if at least one object was detected, False otherwise.
        """
        if not self._resolved:
            if not self._resolve():
                return False

        flat = self._get_laser_flat()
        if not flat or len(flat) < 3:
            self._detected = []
            return False

        hx, hy, yaw = self._get_sensor_pose()
        world_pts    = self._parse_points(flat, hx, hy, yaw)
        objects      = self._cluster_to_objects(world_pts)

        self._raw_world_pts = world_pts
        self._detected = objects
        self._history.append(list(objects))

        if self.verbose:
            print(f"[LidarOD] Detected {len(objects)} object(s) from "
                  f"{len(world_pts)} valid points "
                  f"| sensor=({hx:.2f},{hy:.2f}) yaw={math.degrees(yaw):.1f}°")
            for i, obj in enumerate(objects):
                print(f"  [Obj {i+1}] world=({obj['wx']:.3f}, {obj['wy']:.3f})  "
                      f"dist={obj['dist']:.3f}m  pts={obj['pts']}  "
                      f"angle={math.degrees(obj['angle']):.1f}°")

        return len(objects) > 0

    def get_detected_obstacle_positions(
        self,
        max_distance: float = None,
        min_distance: float = None,
    ) -> list:
        """
        Return detected obstacle positions suitable for injecting into the
        D* Lite planning grid.

        Parameters
        ----------
        max_distance : Only return obstacles within this range (default: max_range).
        min_distance : Only return obstacles beyond this range (default: min_range).

        Returns
        -------
        List of (world_x, world_y, distance) tuples.
        Compatible with ``extra_obstacle_positions`` in
        ``plan_from_world_pose_to_goal()`` — just pass the (x, y) pairs.
        """
        max_d = max_distance if max_distance is not None else self.max_range
        min_d = min_distance if min_distance is not None else self.min_range
        return [
            (obj['wx'], obj['wy'], obj['dist'])
            for obj in self._detected
            if min_d <= obj['dist'] <= max_d
        ]

    def get_obstacle_xy_list(
        self,
        max_distance: float = None,
        min_distance: float = None,
    ) -> list:
        """
        Return just [(x, y), ...] tuples – the format expected by
        ``extra_obstacle_positions`` in ``plan_from_world_pose_to_goal()``.
        """
        return [
            (wx, wy)
            for wx, wy, _ in self.get_detected_obstacle_positions(max_distance, min_distance)
        ]

    def get_raw_points_xy(self) -> list:
        """
        Return list of [(wx, wy), ...] for every single LiDAR point (unclustered).
        Used for detailed point cloud visualization.
        """
        return [(p[0], p[1]) for p in self._raw_world_pts]

    def get_nearest_obstacle(self) -> dict | None:
        """
        Return the closest detected obstacle dict, or None if nothing detected.
        Dict keys: 'wx', 'wy', 'dist', 'pts'
        """
        if not self._detected:
            return None
        return min(self._detected, key=lambda o: o['dist'])

    def get_scan_summary(self) -> dict:
        """
        Return a summary dict of the latest scan for logging/debugging.
        """
        return {
            'num_objects': len(self._detected),
            'objects': [
                {'wx': o['wx'], 'wy': o['wy'],
                 'dist': round(o['dist'], 3), 'pts': o['pts']}
                for o in self._detected
            ],
        }

    def reset(self):
        """Clear detection history."""
        self._detected = []
        self._history.clear()
        print("[LidarOD] Detection history cleared.")


# ── Stand-alone demo (run this file directly to visualise detections) ─────────

if __name__ == '__main__':
    import time
    from coppeliasim_zmqremoteapi_client import RemoteAPIClient

    print("=" * 60)
    print(" LidarObjectDetector – stand-alone demo")
    print(" Connect to CoppeliaSim and print detected objects.")
    print("=" * 60)

    client = RemoteAPIClient(host='localhost', port=23000)
    sim    = client.require('sim')
    print("[DEMO] Connected to CoppeliaSim")

    detector = LidarObjectDetector(sim, verbose=True)

    print("[DEMO] Starting scan loop – Ctrl+C to stop\n")
    try:
        while True:
            found = detector.update()
            summary = detector.get_scan_summary()
            if not found:
                print("[DEMO] No objects detected.")
            else:
                nearest = detector.get_nearest_obstacle()
                print(f"[DEMO] Nearest: ({nearest['wx']:.3f}, {nearest['wy']:.3f}) "
                      f"@ {nearest['dist']:.3f} m")
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n[DEMO] Stopped.")
