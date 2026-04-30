# youBot 360° LiDAR Mapping

This repository provides a Python-based solution for both manual and autonomous occupancy grid mapping of a KUKA youBot in CoppeliaSim using a 360° LiDAR sensor and Hector SLAM.

## 🚀 Features
- **Autonomous Exploration**: Self-navigating perimeter-first and infill mapping logic.
- **Manual Control**: Drive the youBot using your keyboard (Arrows for movement, A/D for strafing).
- **Hector SLAM**: Real-time scan matching (Gauss-Newton) and log-odds occupancy grid generation.
- **Smart Cleanup**: Automatic map saving (PNG) and simulation control on exit.
- **Corruption Prevention**: Intelligent "No-Update" zone during collisions to keep map walls sharp.

## 🛠️ Requirements
```bash
pip install coppeliasim-zmqremoteapi-client numpy matplotlib pynput Pillow
```

## Orientation Map
![Orientation Map](orientation-map.png)

## To run autonomous mapping
```bash
python hector_slam_loop_explorer.py
```
## Example Result
![Lidar autonomous mapping](hector_slam_auto_map.png)


For manual mapping, check keyboard-mapping branch.