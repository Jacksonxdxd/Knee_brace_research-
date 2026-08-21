# Biomechanical Gait Analysis System[cite: 1]

A Python-based desktop application built with PyQt6 for recording and analyzing gait biomechanics using LPMS Bluetooth IMU sensors[cite: 1]. The system logs raw sensor data, processes it to detect heel strikes, and calculates spatial-temporal metrics like cadence and walking speed[cite: 1].

## Features
* **Live Sensor Connection**: Scans for and connects to LPMS Bluetooth sensors using the OpenZen library[cite: 1].
* **Custom Assignment**: Includes a dedicated dialog to assign specific sensors to the left and right legs[cite: 1].
* **Real-time Signal Processing**: Applies a 6.0 Hz low-pass Butterworth filter and peak-finding algorithms to detect heel strikes from the Z-axis gyroscope data[cite: 1].
* **Data Visualization**: Features an embedded Matplotlib canvas that automatically plots accelerometer, gyroscope, and magnetometer data for both legs after each trial[cite: 1].
* **Data Management**: Includes a smart trial counter with capabilities to save metrics, clear data, or securely undo the last saved trial[cite: 1].
* **Manual Inputs**: Allows users to input manual stopwatch measurements (distance, left/right leg time, total time) to complement automated calculations[cite: 1].

## Prerequisites
Ensure you have Python installed. You will need to install the following required packages[cite: 1]:
* `PyQt6`[cite: 1]
* `pandas`[cite: 1]
* `numpy`[cite: 1]
* `scipy`[cite: 1]
* `matplotlib`[cite: 1]
* `openzen`[cite: 1]

You can install these via pip:
`pip install PyQt6 pandas numpy scipy matplotlib openzen`

## Usage
1. **Run the Application**: Launch the main Python script to open the GUI[cite: 1]. 
2. **Connect Sensors**: Click **Scan & Connect** to search for available sensors (takes ~12 seconds)[cite: 1]. Select which sensor goes on the left leg and which goes on the right[cite: 1].
3. **Record Data**: Click **Start Logging Trial**[cite: 1]. Have the subject perform a synchronized first step and begin walking[cite: 1].
4. **Analyze**: Click **Stop & Analyze**[cite: 1]. The system will stop recording, process the signal data, and generate plots and computed metrics on the dashboard[cite: 1].
5. **Save or Undo**: Review the plotted data. Click **Save Metrics & Clear** to append the results to the permanent CSV file, or **Undo Last Save & Clear** if the trial was a mistake[cite: 1].

## Output Files
The software automatically generates and manages the following files in the project directory:
* `stride_results.csv`: The main file containing all computed gait metrics (cadence, speed, stride time) and manual stopwatch data across all trials[cite: 1].
* `gait_data.csv`: A temporary working file that stores the raw 9-axis data of the active trial[cite: 1].
* `raw_data_trial_X.csv`: Permanent copies of the raw time-series data saved distinctly for every individual trial (where X is the trial number)[cite: 1].
