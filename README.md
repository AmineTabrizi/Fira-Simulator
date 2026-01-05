# 🚗 Fira-Sim — Autonomous Driving in Simulation

This repository contains my autonomous driving project built on top of the FIRA simulator and `avisengine`.  
It focuses on lane detection, traffic sign recognition, and vehicle control using classical computer vision and PID control.

---

## ✨ Features

- Lane detection using HSV thresholding and sliding window search
- Lane following using PID control (tuned for smooth and fast driving)
- Traffic sign detection using ArUco / AprilTag markers
- Separate logic for urban and road scenarios
- Modular and easily tunable control parameters

---

## 🧠 Control Strategy

The vehicle is controlled using a PID controller:

- **P (Proportional):** reacts to the current lane error
- **I (Integral):** compensates for long-term drift
- **D (Derivative):** stabilizes oscillations

Control parameters are tuned experimentally for stability and high-speed performance.

---

## 🛠 Requirements

- Python 3.9+
- OpenCV (with aruco module)
- NumPy
- avisengine (provided by the simulator)
- matplotlib (optional, for debugging)

Install dependencies:

```bash
pip install -r requirements.txt
