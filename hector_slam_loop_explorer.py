import time
import math
import random
import numpy as np
import matplotlib.pyplot as plt
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

# Reuse components from the mapper
from hector_slam_mapper import OccupancyGrid, HectorSlamProcessor, bresenham_raycast
from lidar_pointcloud_360 import LidarObjectDetector

# ── Robot physical parameters (youBot) ────────────────────────────────────────
WHEEL_RADIUS = 0.05        # metres
LX = 0.228                 # metres
LY = 0.158                 # metres

def unicycle_to_mecanum(vx_r, vy_r, omega):
    """Convert (vx, vy, omega) → (wFL, wRL, wRR, wFR) for youBot."""
    a = LX + LY
    r = WHEEL_RADIUS
    # vy is forward in our mapping convention (+Y), vx is right (+X)
    # But for the mecanum formula in keyboard_controlled_mapper:
    # wFL = (1/r)*(vx - vy - a*omega)
    # This formula assumes vx=forward, vy=left.
    # In our world: Forward = +Y, Right = +X.
    # So for the formula: vx_internal = vy_world, vy_internal = -vx_world
    
    # Negate inputs to match the scene's coordinate system orientation
    vx_r = -vx_r
    vy_r = -vy_r
    omega = -omega

    v_fwd = vy_r
    v_left = -vx_r
    
    wFL = (1 / r) * (v_fwd - v_left - a * omega)
    wRL = (1 / r) * (v_fwd + v_left - a * omega)
    wRR = (1 / r) * (v_fwd - v_left + a * omega)
    wFR = (1 / r) * (v_fwd + v_left + a * omega)
    return wFL, wRL, wRR, wFR

class AutoExplorer:
    def __init__(self, sim, grid_map, slam, lidar):
        self.sim = sim
        self.map = grid_map
        self.slam = slam
        self.lidar = lidar
        
        self.wheel_joints = [
            sim.getObject('/youBot/rollingJoint_fl'),
            sim.getObject('/youBot/rollingJoint_rl'),
            sim.getObject('/youBot/rollingJoint_rr'),
            sim.getObject('/youBot/rollingJoint_fr')
        ]
        
        self.state = "DRIVING_TO_CORNER"
        
        # Bounding Box targets (Top-Left, Top-Right, Bottom-Right, Bottom-Left)
        # Using +/- 2.0 meters to fit safely within the 5x5 map
        self.target_corners = [
            (-2.0, 2.0),
            (2.0, 2.0),
            (2.0, -2.0),
            (-2.0, -2.0)
        ]
        self.current_target_idx = 0
        self.action_start_time = 0
        self.recovery_vx = 0
        self.recovery_vy = 0
        
        self.wall_dist_threshold = 0.5 # meters
        
        # Stuck detection for infill
        self.last_pos = None
        self.stuck_start_time = None
        self.stuck_threshold = 0.05 # meters
        
        self.consecutive_stuck_count = 0
        self.current_target_cell = None
        self.ignored_cells = set()
        
    def set_velocities(self, vx, vy, omega):
        wFL, wRL, wRR, wFR = unicycle_to_mecanum(vx, vy, omega)
        self.sim.setJointTargetVelocity(self.wheel_joints[0], wFL)
        self.sim.setJointTargetVelocity(self.wheel_joints[1], wRL)
        self.sim.setJointTargetVelocity(self.wheel_joints[2], wRR)
        self.sim.setJointTargetVelocity(self.wheel_joints[3], wFR)

    def stop(self):
        try:
            self.set_velocities(0, 0, 0)
        except Exception:
            # Handle cases where sim is already stopped or ZMQ is disconnected
            pass

    def find_all_frontiers(self):
        """Finds all frontier cells (free but adjacent to unknown)."""
        grid = self.map.grid
        free_thresh = -0.5
        unknown_thresh = 0.1
        
        free_mask = grid < free_thresh
        unknown_mask = np.abs(grid) < unknown_thresh
        
        # Fast neighbor check using numpy array shifting
        unknown_up = np.roll(unknown_mask, 1, axis=0)
        unknown_down = np.roll(unknown_mask, -1, axis=0)
        unknown_left = np.roll(unknown_mask, 1, axis=1)
        unknown_right = np.roll(unknown_mask, -1, axis=1)
        
        frontier_mask = free_mask & (unknown_up | unknown_down | unknown_left | unknown_right)
        
        # Ignore blacklisted cells
        for ix, iy in self.ignored_cells:
            if 0 <= ix < self.map.size_x and 0 <= iy < self.map.size_y:
                frontier_mask[iy, ix] = False
                
        fy, fx = np.where(frontier_mask)
        return list(zip(fx, fy))
        
    def group_frontiers(self, frontiers, distance_threshold=4):
        """Groups adjacent frontier cells into clusters."""
        clusters = []
        for pt in frontiers:
            added = False
            for c in clusters:
                # Simple distance check to the first point of the cluster
                if abs(pt[0] - c[0][0]) + abs(pt[1] - c[0][1]) <= distance_threshold:
                    c.append(pt)
                    added = True
                    break
            if not added:
                clusters.append([pt])
        return clusters

    def run_step(self, current_pose):
        # Transition from Corner Driving to Infill (EXPLORING)
        # We must ignore TURNING state here as it is used for stuck recovery within EXPLORING
        if self.current_target_idx > 3 and self.state not in ["EXPLORING", "TURNING"]:
            print("All corners visited. Starting infill strategy...")
            self.state = "EXPLORING"
            self.stop()
            
        if self.state == "DRIVING_TO_CORNER":
            target = self.target_corners[self.current_target_idx]
            dx = target[0] - current_pose[0]
            dy = target[1] - current_pose[1]
            dist_to_target = math.hypot(dx, dy)
            
            # 3. Check if Corner is reached
            if dist_to_target < 0.5: # ARRIVAL_THRESHOLD
                print(f"Corner {self.current_target_idx} reached!")
                self.current_target_idx += 1
                return True
                
            yaw = current_pose[2]
            target_ang_local = math.atan2(dy, dx) - yaw
            target_ang_local = (target_ang_local + math.pi) % (2*math.pi) - math.pi
            
            # 2. Check for "Hit" (Collision or Proximity)
            collision = False
            flat_pts = self.lidar._get_laser_flat()
            if flat_pts:
                for i in range(0, len(flat_pts) - 2, 3):
                    lx, ly = flat_pts[i], flat_pts[i+1]
                    d = math.hypot(lx, ly)
                    if d < self.wall_dist_threshold:
                        pt_ang = math.atan2(ly, lx)
                        # Check if obstacle is in our direct path (within 45 degrees)
                        ang_diff = abs((pt_ang - target_ang_local + math.pi) % (2*math.pi) - math.pi)
                        if ang_diff < math.radians(45):
                            collision = True
                            break
                            
            if collision:
                print("Obstacle detected! Initiating recovery logic...")
                self.stop()
                self.state = "RECOVERY_BACKWARD"
                self.action_start_time = time.time()
                # Move backward relative to our intended direction
                self.recovery_vx = -0.2 * math.cos(target_ang_local)
                self.recovery_vy = -0.2 * math.sin(target_ang_local)
                return True
                
            # 1. Drive toward the current corner objective
            cos_y = math.cos(yaw)
            sin_y = math.sin(yaw)
            vx_local = dx * cos_y + dy * sin_y
            vy_local = -dx * sin_y + dy * cos_y
            
            speed = 0.2
            self.set_velocities((vx_local / dist_to_target) * speed, (vy_local / dist_to_target) * speed, 0)
            
        elif self.state == "RECOVERY_BACKWARD":
            if time.time() - self.action_start_time < 1.0: # backward for 1s
                self.set_velocities(self.recovery_vx, self.recovery_vy, 0)
            else:
                self.stop()
                self.state = "RECOVERY_TURN"
                self.action_start_time = time.time()
                self.turn_direction = 1 if random.random() > 0.5 else -1
                
        elif self.state == "RECOVERY_TURN":
            if time.time() - self.action_start_time < 1.0: # turn for 1s
                self.set_velocities(0, 0, self.turn_direction * 0.5)
            else:
                self.stop()
                # "Try to navigate around the hit... continue"
                self.state = "DRIVING_TO_CORNER"
                
        elif self.state == "TURNING":
            # This turning state is used by the EXPLORING infill strategy for stuck recovery
            if time.time() - self.action_start_time < 1.0:
                self.set_velocities(0, 0, self.turn_direction * 0.5)
            else:
                self.stop()
                self.state = "EXPLORING"
            return True
                    
        elif self.state == "EXPLORING":
            # 4. Infill strategy (using previous frontier clustering logic)
            current_pos = (current_pose[0], current_pose[1])
            if self.last_pos is None:
                self.last_pos = current_pos
                self.stuck_start_time = time.time()
            else:
                dist_moved = math.hypot(current_pos[0] - self.last_pos[0], 
                                        current_pos[1] - self.last_pos[1])
                if dist_moved > self.stuck_threshold:
                    self.last_pos = current_pos
                    self.stuck_start_time = time.time()
                else:
                    if time.time() - self.stuck_start_time > 1.0:
                        print(f"Robot stuck for 1s! (Consecutive: {self.consecutive_stuck_count + 1})")
                        self.stop()
                        self.consecutive_stuck_count += 1
                        
                        if self.consecutive_stuck_count >= 2 and self.current_target_cell:
                            print(f"Stuck 2 times at target {self.current_target_cell}. Blacklisting area...")
                            tx, ty = self.current_target_cell
                            for dx_ in range(-3, 4):
                                for dy_ in range(-3, 4):
                                    self.ignored_cells.add((tx + dx_, ty + dy_))
                            self.consecutive_stuck_count = 0
                            self.current_target_cell = None

                        self.state = "TURNING"
                        self.turn_direction = 1 if random.random() > 0.5 else -1
                        self.action_start_time = time.time()
                        return True

            frontiers = self.find_all_frontiers()
            if not frontiers:
                print("Map Complete")
                self.stop()
                return False
                
            clusters = self.group_frontiers(frontiers)
            best_frontier = None
            min_cost = float('inf')
            
            rx, ry = self.map.world_to_grid(current_pose[0], current_pose[1])
            
            for cluster in clusters:
                cx = int(sum(p[0] for p in cluster) / len(cluster))
                cy = int(sum(p[1] for p in cluster) / len(cluster))
                
                cost = math.hypot(cx - rx, cy - ry)
                if cost < min_cost:
                    min_cost = cost
                    best_frontier = (cx, cy)
            
            self.current_target_cell = best_frontier
            tx, ty = self.map.grid_to_world(best_frontier[0], best_frontier[1])
            
            dx = tx - current_pose[0]
            dy = ty - current_pose[1]
            dist = math.hypot(dx, dy)
            
            if dist < 0.2:
                self.consecutive_stuck_count = 0
                self.stop()
                return True
                
            
            # World to local velocity
            yaw = current_pose[2]
            # local_vx = dx*cos(yaw) + dy*sin(yaw)
            # local_vy = -dx*sin(yaw) + dy*cos(yaw)
            # But wait, our mapping convention: local +Y is front, +X is right.
            # When yaw=0, front(+Y local) points to world +Y.
            # So world Y is local Y, world X is local X.
            cos_y = math.cos(yaw)
            sin_y = math.sin(yaw)
            
            # Rotation matrix: world to local
            # [vx_local] = [ cos(yaw)  sin(yaw)] [dx]
            # [vy_local]   [-sin(yaw)  cos(yaw)] [dy]
            # Wait, if yaw=0 is aligned with world X, then:
            # local X (right) = world X
            # local Y (front) = world Y
            vx_local = dx * cos_y + dy * sin_y
            vy_local = -dx * sin_y + dy * cos_y
            
            # Normalize and scale
            speed = 0.2
            vx_final = (vx_local / dist) * speed
            vy_final = (vy_local / dist) * speed
            
            self.set_velocities(vx_final, vy_final, 0)
            
        return True

def main():
    print("Connecting to CoppeliaSim...")
    client = RemoteAPIClient()
    sim = client.require('sim')
    
    # Start simulation automatically
    try:
        sim.startSimulation()
        print("[Main] Simulation started.")
    except Exception as e:
        print(f"[Main] Warning: Could not start simulation: {e}")

    lidar = LidarObjectDetector(sim, max_range=5.0)
    
    # Setup Hector SLAM components
    resolution = 0.01
    size = int(5.0 / resolution)
    origin_x = -2.5
    origin_y = -2.5
    grid_map = OccupancyGrid(resolution, size, size, origin_x, origin_y)
    slam = HectorSlamProcessor(grid_map)
    
    explorer = AutoExplorer(sim, grid_map, slam, lidar)
    
    plt.ion()
    fig, ax = plt.subplots(figsize=(8, 8))
    trail_x, trail_y = [], []

    print("Starting Auto-Mapping Loop...")
    
    try:
        while True:
            if not lidar._resolved:
                if not lidar._resolve():
                    time.sleep(1)
                    continue
            
            # 1. Update SLAM
            flat_pts = lidar._get_laser_flat()
            if flat_pts and len(flat_pts) >= 3:
                local_pts = []
                for i in range(0, len(flat_pts) - 2, 3):
                    lx, ly = flat_pts[i], flat_pts[i+1]
                    d = math.sqrt(lx*lx + ly*ly)
                    if lidar.min_range <= d <= lidar.max_range:
                        local_pts.append((lx, ly))
                
                pos = sim.getObjectPosition(lidar._hokuyo_handle, -1)
                euler = sim.getObjectOrientation(lidar._hokuyo_handle, -1)
                pose_hint = [pos[0], pos[1], euler[2]]
                
                pose_est = slam.scan_to_map_match(local_pts, pose_hint)
                
                # Only update the map if we are not in a recovery state or stuck
                # to prevent map "upsizing" or corruption when hitting walls
                is_recovering = explorer.state in ["RECOVERY_BACKWARD", "RECOVERY_TURN", "TURNING"]
                
                if not is_recovering:
                    slam.update_map(pose_est, local_pts)
                
                # 2. Update Explorer
                if not explorer.run_step(pose_est):
                    # Finished mapping
                    break
                
                # 3. Visualization (same style as mapper)
                trail_x.append(pose_est[0])
                trail_y.append(pose_est[1])
                if len(trail_x) > 1000: trail_x.pop(0)

                ax.clear()
                rgb_map = grid_map.get_rgb()
                ax.imshow(rgb_map, origin='lower',
                          extent=[origin_x, origin_x + size * resolution,
                                  origin_y, origin_y + size * resolution])
                ax.plot(trail_x, trail_y, 'b-', alpha=0.5, linewidth=1)
                ax.plot(pose_est[0], pose_est[1], 'ro', markersize=6)
                
                # Heading arrow
                hy = pose_est[2]
                ax.arrow(pose_est[0], pose_est[1], -math.sin(hy)*0.4, math.cos(hy)*0.4,
                         color='red', head_width=0.15, head_length=0.2)
                
                ax.set_title(f"Hector SLAM Explorer - State: {explorer.state}")
                plt.pause(0.01)
            
            if not plt.fignum_exists(fig.number):
                break
                
    except KeyboardInterrupt:
        print("\n[Main] Interrupt received. Stopping...")
    finally:
        explorer.stop()
        
        # Save final map (No Upscaling)
        try:
            from PIL import Image
            rgb_map = grid_map.get_rgb()
            img_u8 = (np.flipud(rgb_map) * 255).astype(np.uint8)
            pil_img = Image.fromarray(img_u8, mode='RGB')
            pil_img.save("hector_slam_auto_map.png")
            print("[Main] Final map saved to hector_slam_auto_map.png (original size)")
        except Exception as e:
            print(f"[Main] Could not save final map: {e}")

        # Stop simulation
        try:
            sim.stopSimulation()
            print("[Main] Simulation stopped.")
        except Exception:
            pass

        plt.close(fig)
        print("[Main] Cleanup complete.")

if __name__ == '__main__':
    main()
