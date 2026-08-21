# Biomechanical Gait and Kinematics Analysis System

## Overview
This project contains a suite of Python applications designed for biomechanical gait analysis and joint kinematics tracking. It interfaces with LPMS IMU sensors to log raw movement data, process steps and stride metrics, and compute clinical joint angles.

## Core Modules

### 1. GUI Gait Analysis System 
A graphical user interface built with `PyQt6` for live gait tracking and analysis[cite: 2].
* **Sensor Integration**: Searches for and connects to LPMS Bluetooth sensors using the `openzen` library[cite: 2].
* **Live Trial Control**: Allows the user to assign specific sensors to the left and right legs, start/stop logging, and input manual stopwatch measurements[cite: 2].
* **Automated Metrics**: Calculates total steps, cadence (SPM), walking speed (m/s), idle time differences, and step intervals (L->R and R->L)[cite: 2].
* **Signal Processing**: Applies a 4th-order Butterworth low-pass filter with a 6.0 Hz cutoff frequency to remove high-frequency noise from accelerometer, gyroscope, and magnetometer data[cite: 2].
* **Data Management**: Automatically saves calculated metrics to `stride_results.csv` and preserves raw trial data[cite: 2]. Generates an embedded `matplotlib` visualization of the gait cycle[cite: 2].

### 2. Static IMU Gait Logger 
A streamlined, terminal-driven script for continuous trial recording and quick visualization[cite: 3].
* **Continuous Loop**: Prompts the user to start sequential trials without restarting the application[cite: 3].
* **Data Logging**: Records raw IMU data to trial-specific CSV files (e.g., `gait_data_trial_1.csv`)[cite: 3].
* **Interactive Visualization**: Uses `pyqtgraph` to render clean, interactive plots of linear acceleration and angular velocity[cite: 3].
* **Step Detection**: Identifies heel strikes by finding signal troughs in the Y-axis acceleration data[cite: 3].
* **Stride Analytics**: Computes average L->L, R->R, L->R, and R->L step times, as well as overall cadence[cite: 3].

### 3. Kinematic Knee Angle Calculator 
A standalone post-processing script to compute true clinical knee flexion angles from IMU quaternions[cite: 4].
* **Data Synchronization**: Loads quaternion data for the thigh and shank from `knee_quat.csv` and synchronizes them using nearest timestamps[cite: 4].
* **Spherical Calibration**: Uses `scipy.spatial.transform.Rotation` to compute the inverse mean of the initial calibration samples, creating a proper anatomical reference frame[cite: 4].
* **Functional Calibration**: Employs Principal Component Analysis (PCA) on relative rotation vectors to dynamically identify the true dominant hinge axis of the knee[cite: 4].
* **Output Generation**: Projects the 3D movement onto the isolated hinge axis to isolate the flexion/extension angle[cite: 4]. The final smoothed angle is saved to `imu_calculated_angles.csv` and visualized using `matplotlib`[cite: 4].

## Hardware Requirements
* LPMS Bluetooth IMU Sensors[cite: 2]

## Software Dependencies
To run these scripts, ensure you have Python installed along with the following libraries:
* `PyQt6`[cite: 2]
* `pyqtgraph`[cite: 3]
* `matplotlib`[cite: 2, 4]
* `numpy`[cite: 2, 3, 4]
* `pandas`[cite: 2, 4]
* `scipy`[cite: 2, 3, 4]
* `scikit-learn` (for PCA)[cite: 4]
* `openzen`[cite: 2, 3]

## Usage 
1. Ensure your LPMS sensors are powered on and paired with your computer's Bluetooth.
2. Run the desired script (e.g., `python gait_app.py`).
3. Follow the on-screen prompts or GUI buttons to connect the sensors, initialize your start position, and begin logging.
