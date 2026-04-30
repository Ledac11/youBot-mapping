# youBot 360° LiDAR Mapping

This repository provides a Python-based solution for manual control and real-time occupancy grid mapping of a KUKA youBot in CoppeliaSim using a 360° LiDAR sensor.

## 🚀 Features
- **Manual Control Mapping**: Drive the youBot using your keyboard (Arrows for movement, A/D for strafing).
- **Autonomous Mapping**: Map the environment using the LiDAR sensor.
- **360° LiDAR Integration**: Processes point cloud data from the `fastHokuyo` sensor.
- **Real-time Mapping**: Generates a 5m x 5m occupancy grid map at 0.05m resolution.
- **Live Visualization**: See the robot's trail and the growing map in a live Matplotlib window.
- **Thread-Safe Architecture**: Utilizes separate ZMQ clients for sensing and control to ensure stability.

## 🛠️ Requirements
Ensure you have Python 3.x installed along with the following dependencies:
```bash
pip install coppeliasim-zmqremoteapi-client numpy matplotlib pynput Pillow
```
## Set Up
To run this project you need to have coppeliaSim installed. You can download it from the official website: https://www.coppeliarobotics.com/.
After that, open `youbot_env.ttt` scene in coppeliaSim.


## 🎮 How to Move the Robot
To drive the robot and start mapping, run the main script:
```bash
python keyboard_controlled_mapper.py
```

### Controls (manual mapping):
| Key | Action |
| :--- | :--- |
| **↑ (Up Arrow)** | Move Forward |
| **↓ (Down Arrow)** | Move Backward |
| **← (Left Arrow)** | Rotate Left (CCW) |
| **→ (Right Arrow)** | Rotate Right (CW) |
| **A** | Strafe Left |
| **D** | Strafe Right |
| **SPACE** | Immediate Stop |
| **ESC / Q** | Quit and Save Map (`youbot_map_5x5.png`) |

## Generated Manual Method Map Example
![Manual Mapping](youbot_map_5x5.png)

## Generated Autonomous Method Map Example
![Autonomous Mapping](hector_slam_auto_map.png)

## 📂 File Structure
- `keyboard_controlled_mapper.py`: **Main Entry Point**. Handles keyboard input, youBot kinematics, and the mapping logic.
- `lidar_pointcloud_360.py`: Handles LiDAR data acquisition, coordinate transformation, and clustering.

## ⚙️ Configuration
The map is currently configured for a **5m x 5m** area. You can adjust the resolution or size by modifying the constants at the top of `keyboard_controlled_mapper.py`:
- `MAP_SIZE_X_M`: Width of the map in meters.
- `MAP_SIZE_Y_M`: Height of the map in meters.
- `MAP_RESOLUTION`: Size of each grid cell in meters (default is 0.05m).

## Orientation of view while doing mapping
![Orientation of view while doing mapping](orientation-map.png)
