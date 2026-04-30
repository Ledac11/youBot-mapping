"""
keyboard_controlled_mapper.py
==============================
Manual youBot control with arrow keys while mapping with 360° LiDAR.

Controls:
  ↑ (Up Arrow)    : Move forward
  ↓ (Down Arrow)  : Move backward
  ← (Left Arrow)  : Turn left
  → (Right Arrow) : Turn right
  A / D           : Strafe left / right
  SPACE           : Stop
  ESC or Q        : Quit and save map

Requires:
    pip install coppeliasim-zmqremoteapi-client numpy matplotlib pynput
"""

import math
import time
import threading
import argparse
import sys
import numpy as np

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from coppeliasim_zmqremoteapi_client import RemoteAPIClient
from lidar_pointcloud_360 import LidarObjectDetector

try:
    from pynput import keyboard
    PYNPUT_AVAILABLE = True
except ImportError:
    print("Warning: pynput not installed. Install with: pip install pynput")
    PYNPUT_AVAILABLE = False


# ── Robot physical parameters (youBot) ────────────────────────────────────────
WHEEL_RADIUS = 0.05        # metres
LX = 0.228                 # metres
LY = 0.158                 # metres

# ── Control parameters ────────────────────────────────────────────────────────
LINEAR_SPEED = 0.25         # m/s for forward/backward/strafe
ANGULAR_SPEED = 0.5         # rad/s for turning

# ── Map settings — 5m x 5m grid ───────────────────────────────────────────────
MAP_RESOLUTION = 0.05
MAP_SIZE_X_M   = 5.0
MAP_SIZE_Y_M   = 5.0
MAP_ORIGIN     = (-2.5, -2.5)

GRID_NX = int(MAP_SIZE_X_M / MAP_RESOLUTION)   # 100 cells wide
GRID_NY = int(MAP_SIZE_Y_M / MAP_RESOLUTION)   # 100 cells tall

L_OCC    =  0.85
L_FREE   = -0.40
L_MAX    =  3.5
L_MIN    = -3.5
L_THRESH =  0.5

# ── Helper functions ──────────────────────────────────────────────────────────
def unicycle_to_mecanum(vx_r: float, vy_r: float, omega: float):
    """Convert (vx, vy, omega) → (wFL, wRL, wRR, wFR) in rad/s for youBot."""
    # Negate inputs to match the scene's coordinate system orientation
    vx_r = -vx_r
    vy_r = -vy_r
    omega = -omega

    a = LX + LY
    r = WHEEL_RADIUS
    wFL = (1 / r) * (vx_r - vy_r - a * omega)
    wRL = (1 / r) * (vx_r + vy_r - a * omega)
    wRR = (1 / r) * (vx_r - vy_r + a * omega)
    wFR = (1 / r) * (vx_r + vy_r + a * omega)
    return wFL, wRL, wRR, wFR

def world_to_grid(wx, wy):
    gx = int((wx - MAP_ORIGIN[0]) / MAP_RESOLUTION)
    gy = int((wy - MAP_ORIGIN[1]) / MAP_RESOLUTION)
    return gx, gy

def bresenham(x0, y0, x1, y1):
    cells = []
    dx = abs(x1 - x0); sx = 1 if x0 < x1 else -1
    dy = abs(y1 - y0); sy = 1 if y0 < y1 else -1
    err = dx - dy
    cx, cy = x0, y0
    while not (cx == x1 and cy == y1):
        cells.append((cx, cy))
        e2 = 2 * err
        if e2 > -dy: err -= dy; cx += sx
        if e2 <  dx: err += dx; cy += sy
    return cells

# ── LidarMapper ───────────────────────────────────────────────────────────────
class LidarMapper:
    def __init__(self, host='localhost', port=23000):
        self.host = host
        self.port = port
        self.NX = GRID_NX
        self.NY = GRID_NY
        self.log_odds = np.zeros((self.NY, self.NX), dtype=np.float32)

        self._lock    = threading.Lock()
        self._running = False
        self._thread  = None
        
        # Latest pose for display
        self._rx, self._ry, self._rtheta = 0.0, 0.0, 0.0

        print(f"[Mapper] Grid  : {self.NX} × {self.NY} cells")
        print(f"[Mapper] Room  : {MAP_SIZE_X_M}m × {MAP_SIZE_Y_M}m")
        print(f"[Mapper] Res   : {MAP_RESOLUTION}m/cell")

    def update_map(self, rx, ry, world_pts):
        rgx, rgy = world_to_grid(rx, ry)
        with self._lock:
            for wx, wy in world_pts:
                hgx, hgy = world_to_grid(wx, wy)

                # Free beam
                for cx, cy in bresenham(rgx, rgy, hgx, hgy):
                    if 0 <= cx < self.NX and 0 <= cy < self.NY:
                        if self.log_odds[cy, cx] < L_THRESH:
                            self.log_odds[cy, cx] = np.clip(
                                self.log_odds[cy, cx] + L_FREE, L_MIN, L_MAX)

                # Hit cell
                if 0 <= hgx < self.NX and 0 <= hgy < self.NY:
                    self.log_odds[hgy, hgx] = np.clip(
                        self.log_odds[hgy, hgx] + L_OCC, L_MIN, L_MAX)

    def _build_rgb(self, lo):
        img = np.ones((self.NY, self.NX, 3), dtype=np.float32)
        img[lo >  L_THRESH] = [0.0, 0.0, 0.0]
        img[lo < -L_THRESH] = [1.0, 1.0, 1.0]
        return img

    def _sense_loop(self):
        print("[Mapper] Sensing loop started")
        # Create a private client for this thread to avoid ZMQ errors
        client = RemoteAPIClient(self.host, self.port)
        sim = client.require('sim')
        lidar = LidarObjectDetector(sim, verbose=False)
        robot_pose_obj = sim.getObject('/youBot')
        
        while self._running:
            try:
                pos   = sim.getObjectPosition(robot_pose_obj, -1)
                euler = sim.getObjectOrientation(robot_pose_obj, -1)
                rx, ry, rtheta = pos[0], pos[1], euler[2]
                
                # Update shared pose for display
                with self._lock:
                    self._rx, self._ry, self._rtheta = rx, ry, rtheta

                lidar.update()
                world_pts = lidar.get_raw_points_xy()
                
                if world_pts:
                    self.update_map(rx, ry, world_pts)
            except Exception as e:
                pass
            time.sleep(0.05)
        print("[Mapper] Sensing loop stopped")

    def start(self):
        self._running = True
        self._thread  = threading.Thread(target=self._sense_loop, daemon=True)
        self._thread.start()
        print("[Mapper] Sensing thread started")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        print("[Mapper] Stopped")

    def save_map(self, filename="occupancy_map_5x5.png"):
        try:
            with self._lock:
                snap = self.log_odds.copy()
            img    = self._build_rgb(snap)
            img    = np.flipud(img)
            img_u8 = (img * 255).astype(np.uint8)

            from PIL import Image
            pil_img = Image.fromarray(img_u8, mode='RGB')
            pil_img.save(filename)
            print(f"[Mapper] Saved → {filename} (original size)")
        except Exception as e:
            print(f"[Mapper] save_map failed: {e}")

    def run_display(self, update_interval=0.4):
        # run_display must be in main thread for GUI responsiveness
        plt.ion()
        fig, ax = plt.subplots(figsize=(6, 6), dpi=120)
        ax.set_title("360° Occupancy Grid — Live (5m × 5m)")
        ax.set_xlabel(f"X (1 cell = {MAP_RESOLUTION}m)")
        ax.set_ylabel(f"Y (1 cell = {MAP_RESOLUTION}m)")

        with self._lock:
            snap = self.log_odds.copy()

        im = ax.imshow(
            self._build_rgb(snap),
            origin="lower",
            extent=[0, self.NX, 0, self.NY],
            interpolation="nearest",
            vmin=0.0, vmax=1.0
        )

        x_ticks = np.linspace(0, self.NX, 6)
        y_ticks = np.linspace(0, self.NY, 6)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([f"{MAP_ORIGIN[0] + t * MAP_RESOLUTION:.1f}m" for t in x_ticks])
        ax.set_yticks(y_ticks)
        ax.set_yticklabels([f"{MAP_ORIGIN[1] + t * MAP_RESOLUTION:.1f}m" for t in y_ticks])

        dot,      = ax.plot([], [], "ro", markersize=8, zorder=5)
        trail_ln, = ax.plot([], [], "r-", linewidth=1.2, alpha=0.7, zorder=4)

        fig.tight_layout()

        trail_xs = []
        trail_ys = []

        print("[Main] Live display running. Press ESC or Q in the console to quit.")
        
        while self._running:
            with self._lock:
                snap = self.log_odds.copy()
                rx, ry = self._rx, self._ry
            
            im.set_data(self._build_rgb(snap))

            try:
                gx = (rx - MAP_ORIGIN[0]) / MAP_RESOLUTION
                gy = (ry - MAP_ORIGIN[1]) / MAP_RESOLUTION

                trail_xs.append(gx)
                trail_ys.append(gy)
                if len(trail_xs) > 3000:
                    trail_xs.pop(0)
                    trail_ys.pop(0)

                trail_ln.set_data(trail_xs, trail_ys)
                dot.set_data([trail_xs[-1]], [trail_ys[-1]])
            except Exception:
                pass

            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            time.sleep(update_interval)
            
            # Check if matplotlib window was closed
            if not plt.fignum_exists(fig.number):
                break
        
        plt.close(fig)

# ── KeyboardController ────────────────────────────────────────────────────────
class KeyboardController:
    def __init__(self, host='localhost', port=23000):
        self.host = host
        self.port = port
        self.vx = 0.0
        self.vy = 0.0
        self.omega = 0.0
        self.running = True
        self.lock = threading.Lock()
        self.keys_pressed = set()
        
        # Will be initialized in the thread
        self.sim = None
        self.wheel_joints = []

    def send_velocity(self, wFL, wRL, wRR, wFR):
        if not self.sim: return
        self.sim.setJointTargetVelocity(self.wheel_joints[0], wFL)
        self.sim.setJointTargetVelocity(self.wheel_joints[1], wRL)
        self.sim.setJointTargetVelocity(self.wheel_joints[2], wRR)
        self.sim.setJointTargetVelocity(self.wheel_joints[3], wFR)

    def send_cmd_vel(self, vx, vy, omega):
        wFL, wRL, wRR, wFR = unicycle_to_mecanum(vx, vy, omega)
        self.send_velocity(wFL, wRL, wRR, wFR)

    def stop(self):
        with self.lock:
            self.vx = 0.0
            self.vy = 0.0
            self.omega = 0.0
        # self.send_velocity is NOT called here to avoid ZMQ threading conflicts.
        # The run() loop will pick up the zero velocities.

    def on_press(self, key):
        try:
            if key == keyboard.Key.up:
                with self.lock: self.keys_pressed.add('up')
            elif key == keyboard.Key.down:
                with self.lock: self.keys_pressed.add('down')
            elif key == keyboard.Key.left:
                with self.lock: self.keys_pressed.add('left')
            elif key == keyboard.Key.right:
                with self.lock: self.keys_pressed.add('right')
            elif key == keyboard.Key.space:
                with self.lock:
                    self.vx = 0.0
                    self.vy = 0.0
                    self.omega = 0.0
            elif key == keyboard.Key.esc:
                self.running = False
            elif hasattr(key, 'char'):
                if key.char in ('q', 'Q'):
                    self.running = False
                elif key.char in ('a', 'A'):
                    with self.lock: self.keys_pressed.add('a')
                elif key.char in ('d', 'D'):
                    with self.lock: self.keys_pressed.add('d')
        except AttributeError:
            pass

    def on_release(self, key):
        try:
            if key == keyboard.Key.up:
                with self.lock: self.keys_pressed.discard('up')
            elif key == keyboard.Key.down:
                with self.lock: self.keys_pressed.discard('down')
            elif key == keyboard.Key.left:
                with self.lock: self.keys_pressed.discard('left')
            elif key == keyboard.Key.right:
                with self.lock: self.keys_pressed.discard('right')
            elif hasattr(key, 'char'):
                if key.char in ('a', 'A'):
                    with self.lock: self.keys_pressed.discard('a')
                elif key.char in ('d', 'D'):
                    with self.lock: self.keys_pressed.discard('d')
        except AttributeError:
            pass

    def update_velocity(self):
        with self.lock:
            vx = 0.0
            vy = 0.0
            omega = 0.0

            # Forward/backward (vx) - Standard mapping to Arrow Up/Down
            if 'up' in self.keys_pressed:
                vx = LINEAR_SPEED
            elif 'down' in self.keys_pressed:
                vx = -LINEAR_SPEED

            # Strafe left/right (vy) - Standard mapping to A/D
            if 'a' in self.keys_pressed:
                vy = LINEAR_SPEED   # Positive vy = Left
            elif 'd' in self.keys_pressed:
                vy = -LINEAR_SPEED  # Negative vy = Right

            # Rotate (omega) - Standard mapping to Arrow Left/Right
            if 'left' in self.keys_pressed:
                # Based on user report: omega > 0 rotated right
                # So to rotate left, we use negative omega
                omega = -ANGULAR_SPEED
            elif 'right' in self.keys_pressed:
                omega = ANGULAR_SPEED

            self.vx = vx
            self.vy = vy
            self.omega = omega

    def run(self):
        # Create a private client for this thread
        client = RemoteAPIClient(self.host, self.port)
        self.sim = client.require('sim')
        self.wheel_joints = [
            self.sim.getObject('/youBot/rollingJoint_fl'),
            self.sim.getObject('/youBot/rollingJoint_rl'),
            self.sim.getObject('/youBot/rollingJoint_rr'),
            self.sim.getObject('/youBot/rollingJoint_fr')
        ]
        
        print("[KeyboardCtrl] Control loop started")
        while self.running:
            self.update_velocity()
            with self.lock:
                vx, vy, omega = self.vx, self.vy, self.omega
            self.send_cmd_vel(vx, vy, omega)
            time.sleep(0.05)
        self.stop()
        print("[KeyboardCtrl] Control loop stopped")

    def close(self):
        self.running = False

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="youBot Keyboard-Controlled Mapper")
    parser.add_argument("--host",       default="localhost")
    parser.add_argument("--port",       type=int, default=23000)
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()

    if not PYNPUT_AVAILABLE:
        print("ERROR: pynput library is required for keyboard control")
        sys.exit(1)

    print("=" * 70)
    print("  youBot  |  Keyboard-Controlled 360° LiDAR Mapper")
    print("=" * 70)

    # Start simulation
    client_main = RemoteAPIClient(args.host, args.port)
    sim_main = client_main.require('sim')
    try:
        sim_main.startSimulation()
        print("[Main] Simulation started.")
    except Exception as e:
        print(f"[Main] Warning: Could not start simulation: {e}")

    # Initialize components
    mapper = LidarMapper(host=args.host, port=args.port)
    ctrl   = KeyboardController(host=args.host, port=args.port)

    # Start sensing in a background thread
    mapper.start()
    time.sleep(1.0)

    # Start control in another background thread
    ctrl_thread = threading.Thread(target=ctrl.run, daemon=True)
    ctrl_thread.start()

    # Keyboard listener
    listener = keyboard.Listener(on_press=ctrl.on_press, on_release=ctrl.on_release)
    listener.start()

    print("\n[Main] Ready! Use arrow keys to control the robot.")
    print("[Main] Use A/D to strafe. Press ESC or Q to quit and save the map.\n")

    try:
        if not args.no_display:
            # Main thread handles display GUI
            mapper.run_display(update_interval=0.4)
        else:
            # Just wait for control thread to finish
            while ctrl.running:
                time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        print("\n[Main] Shutting down...")
        
        # Stop simulation
        try:
            client = RemoteAPIClient(args.host, args.port)
            sim = client.require('sim')
            sim.stopSimulation()
            print("[Main] Simulation stopped.")
        except Exception:
            pass

        ctrl.close()
        ctrl_thread.join(timeout=2.0)
        listener.stop()
        mapper.save_map("youbot_map_5x5.png")
        mapper.stop()
        print("[Main] Shutdown complete.")

if __name__ == "__main__":
    main()
