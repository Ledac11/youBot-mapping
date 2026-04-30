import time
import math
import numpy as np
import matplotlib.pyplot as plt
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

# Import the existing LiDAR reader
from lidar_pointcloud_360 import LidarObjectDetector

class OccupancyGrid:
    def __init__(self, resolution, size_x, size_y, origin_x, origin_y):
        self.resolution = resolution
        self.size_x = size_x
        self.size_y = size_y
        self.origin_x = origin_x
        self.origin_y = origin_y
        
        # Log-odds representation. 0 is unknown.
        self.grid = np.zeros((self.size_y, self.size_x), dtype=np.float32)
        
    def world_to_grid(self, x, y):
        gx = int((x - self.origin_x) / self.resolution)
        gy = int((y - self.origin_y) / self.resolution)
        return gx, gy
        
    def grid_to_world(self, gx, gy):
        x = gx * self.resolution + self.origin_x
        y = gy * self.resolution + self.origin_y
        return x, y
        
    def is_valid(self, gx, gy):
        return 0 <= gx < self.size_x and 0 <= gy < self.size_y

    def update_cell(self, gx, gy, log_odds_val):
        if self.is_valid(gx, gy):
            self.grid[gy, gx] += log_odds_val
            # Clamp log-odds to prevent overconfidence
            self.grid[gy, gx] = np.clip(self.grid[gy, gx], -50.0, 50.0)

    def get_prob(self):
        # Convert log-odds to probability: p = 1 / (1 + exp(-l))
        return 1.0 / (1.0 + np.exp(-self.grid))

    def get_rgb(self):
        # Build RGB image: Black for occupied (>0.5), White for free (< -0.5), Gray for unknown
        # Using a slightly higher threshold for clearer visualization
        thresh = 0.5
        img = np.full((self.size_y, self.size_x, 3), 0.5, dtype=np.float32) # Unknown = Gray
        img[self.grid > thresh] = [0.0, 0.0, 0.0]  # Occupied = Black
        img[self.grid < -thresh] = [1.0, 1.0, 1.0] # Free = White
        return img

def bresenham_raycast(x0, y0, x1, y1):
    """Bresenham's line algorithm to get grid cells between (x0,y0) and (x1,y1)"""
    cells = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    x, y = x0, y0
    sx = -1 if x0 > x1 else 1
    sy = -1 if y0 > y1 else 1
    if dx > dy:
        err = dx / 2.0
        while x != x1:
            cells.append((x, y))
            err -= dy
            if err < 0:
                y += sy
                err += dx
            x += sx
    else:
        err = dy / 2.0
        while y != y1:
            cells.append((x, y))
            err -= dx
            if err < 0:
                x += sx
                err += dy
            y += sy
    cells.append((x, y))
    return cells

class HectorSlamProcessor:
    def __init__(self, map_obj):
        self.map = map_obj
        
        # Log-odds update factors
        self.l_free = -0.4
        self.l_occ = 0.85
        
        # Update thresholds
        self.map_update_distance_thresh = 0.2 # meters
        self.map_update_angle_thresh = 0.1 # radians
        
        self.last_map_update_pose = None
        
    def scan_to_map_match(self, local_pts, pose_hint):
        """
        Gauss-Newton optimization to align local_pts to the current map.
        Based on hector_slam.txt scan_to_map_match_multi_res (single-res version).
        """
        pose = np.array(pose_hint, dtype=np.float64) # [x, y, yaw]
        max_iterations = 10
        epsilon = 1e-4
        
        grid_probs = self.map.get_prob()
        
        for _ in range(max_iterations):
            cos_y = math.cos(pose[2])
            sin_y = math.sin(pose[2])
            
            H = np.zeros((3, 3))
            b = np.zeros(3)
            
            for pt in local_pts:
                lx, ly = pt[0], pt[1]
                
                # Transform point to world
                wx = pose[0] + cos_y * lx - sin_y * ly
                wy = pose[1] + sin_y * lx + cos_y * ly
                
                gx, gy = self.map.world_to_grid(wx, wy)
                
                # Need 1-cell border for gradient
                if gx <= 0 or gx >= self.map.size_x - 1 or gy <= 0 or gy >= self.map.size_y - 1:
                    continue
                    
                M_val = grid_probs[gy, gx]
                
                # Error to minimize: we want high map probability, so minimize (1 - M_val)
                error = 1.0 - M_val
                
                # Gradients of map with respect to x and y
                dM_dx = (grid_probs[gy, gx+1] - grid_probs[gy, gx-1]) / 2.0
                dM_dy = (grid_probs[gy+1, gx] - grid_probs[gy-1, gx]) / 2.0
                
                dM_dx /= self.map.resolution
                dM_dy /= self.map.resolution
                
                # Gradients of point transform w.r.t pose
                dwx_dyaw = -sin_y * lx - cos_y * ly
                dwy_dyaw =  cos_y * lx - sin_y * ly
                
                # Chain rule for Jacobian
                J = -np.array([
                    dM_dx,
                    dM_dy,
                    dM_dx * dwx_dyaw + dM_dy * dwy_dyaw
                ])
                
                # Gauss-Newton matrices
                H += np.outer(J, J)
                b += J * error
                
            try:
                # Add small regularization to avoid singular matrix
                H += np.eye(3) * 1e-5
                delta = np.linalg.solve(H, b)
            except np.linalg.LinAlgError:
                break
                
            pose -= delta
            
            if np.linalg.norm(delta) < epsilon:
                break
                
        return pose

    def update_map(self, pose_est, local_pts):
        """Raycast to update map using the estimated pose"""
        if self.last_map_update_pose is not None:
            dist = math.hypot(pose_est[0] - self.last_map_update_pose[0], 
                              pose_est[1] - self.last_map_update_pose[1])
            angle_diff = abs(pose_est[2] - self.last_map_update_pose[2])
            if angle_diff > math.pi:
                angle_diff = 2*math.pi - angle_diff
                
            if dist < self.map_update_distance_thresh and angle_diff < self.map_update_angle_thresh:
                return # Haven't moved enough to justify an update
                
        px, py = pose_est[0], pose_est[1]
        gx0, gy0 = self.map.world_to_grid(px, py)
        
        cos_y = math.cos(pose_est[2])
        sin_y = math.sin(pose_est[2])
        
        for pt in local_pts:
            lx, ly = pt[0], pt[1]
            wx = px + cos_y * lx - sin_y * ly
            wy = py + sin_y * lx + cos_y * ly
            
            gx1, gy1 = self.map.world_to_grid(wx, wy)
            
            ray_cells = bresenham_raycast(gx0, gy0, gx1, gy1)
            
            # Update free space along the ray
            for c in ray_cells[:-1]:
                self.map.update_cell(c[0], c[1], self.l_free)
                
            # Update occupied space at the endpoint
            if len(ray_cells) > 0:
                c = ray_cells[-1]
                self.map.update_cell(c[0], c[1], self.l_occ)
                
        self.last_map_update_pose = tuple(pose_est)


def main():
    print("Connecting to CoppeliaSim...")
    client = RemoteAPIClient()
    sim = client.require('sim')
    
    # Setup LidarObjectDetector
    lidar = LidarObjectDetector(sim, max_range=5.0)
    
    # Setup Hector SLAM components
    # 5m x 5m map with 0.01m resolution
    resolution = 0.01
    size = int(5.0 / resolution)
    origin_x = -2.5
    origin_y = -2.5
    
    grid_map = OccupancyGrid(resolution, size, size, origin_x, origin_y)
    slam = HectorSlamProcessor(grid_map)
    
    print("Starting Hector SLAM loop...")
    plt.ion()
    fig, ax = plt.subplots(figsize=(8, 8))
    
    trail_x = []
    trail_y = []
    
    try:
        while True:
            # 1. Update lidar object to resolve handles
            if not lidar._resolved:
                if not lidar._resolve():
                    time.sleep(1)
                    continue
            
            # 2. Get raw local points directly
            flat_pts = lidar._get_laser_flat()
            if not flat_pts or len(flat_pts) < 3:
                time.sleep(0.1)
                continue
                
            local_pts = []
            for i in range(0, len(flat_pts) - 2, 3):
                lx = flat_pts[i]
                ly = flat_pts[i + 1]
                dist = math.sqrt(lx*lx + ly*ly)
                if lidar.min_range <= dist <= lidar.max_range:
                    local_pts.append((lx, ly))
                    
            if not local_pts:
                continue

            # 3. Get pose hint from CoppeliaSim (acting as IMU/Odometry)
            pos = sim.getObjectPosition(lidar._hokuyo_handle, -1)
            euler = sim.getObjectOrientation(lidar._hokuyo_handle, -1)
            pose_hint = [pos[0], pos[1], euler[2]]
            
            # 4. SLAM: Scan matching
            pose_est = slam.scan_to_map_match(local_pts, pose_hint)
            
            # 5. SLAM: Update map
            slam.update_map(pose_est, local_pts)
            
            # 6. Visualization
            trail_x.append(pose_est[0])
            trail_y.append(pose_est[1])
            if len(trail_x) > 2000:
                trail_x.pop(0)
                trail_y.pop(0)

            ax.clear()
            rgb_map = grid_map.get_rgb()
            
            ax.imshow(rgb_map, origin='lower',
                      extent=[origin_x, origin_x + size * resolution,
                              origin_y, origin_y + size * resolution])
                              
            # Plot trail
            ax.plot(trail_x, trail_y, 'b-', alpha=0.5, linewidth=1, label='Trail')
            
            # Plot robot pose
            ax.plot(pose_est[0], pose_est[1], 'ro', markersize=6, label='Robot')
            
            # Corrected Heading: Robot's front is Y+ in local frame.
            # CoppeliaSim yaw (euler[2]) is CCW from world X+.
            # So at yaw=0, front (+Y local) points to world +Y.
            # Arrow dx/dy should represent this heading.
            # dx = -sin(yaw), dy = cos(yaw)
            heading_yaw = pose_est[2]
            h_dx = -math.sin(heading_yaw) * 0.4
            h_dy = math.cos(heading_yaw) * 0.4
            
            # Wait, let's re-verify:
            # If yaw = 0, h_dx = 0, h_dy = 0.4 -> Points to +Y. Correct.
            # If yaw = pi/2 (90 deg CCW), h_dx = -0.4, h_dy = 0 -> Points to -X. Correct.
            
            ax.arrow(pose_est[0], pose_est[1], h_dx, h_dy, 
                     color='red', head_width=0.15, head_length=0.2, zorder=10)
            
            ax.set_title("Hector SLAM Map (Live) - Heading Corrected")
            ax.set_xlabel("X (meters)")
            ax.set_ylabel("Y (meters)")
            ax.legend(loc='upper right')
            
            plt.pause(0.01)
            
            # Check if matplotlib window was closed
            if not plt.fignum_exists(fig.number):
                break
                
    except KeyboardInterrupt:
        print("\nStopping...")
        
if __name__ == '__main__':
    main()
