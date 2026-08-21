import pandas as pd

import numpy as np

import matplotlib.pyplot as plt

from scipy.signal import butter, filtfilt

from scipy.interpolate import interp1d



# --- 1. CONFIGURATION & HELPERS ---

SAMPLING_RATE = 100.0 # Standard for your IMU data



# Set to 0.0 so both signals naturally start at 0 seconds.

# If they are still slightly misaligned (e.g., by 0.5 seconds), you can manually tweak this later.

MANUAL_TIME_OFFSET = 0.0



def lowpass_filter(data, cutoff=6.0, fs=30.0, order=4):

    """Smooths the video data slightly to remove visual tracking jitter."""

    nyq = 0.5 * fs

    normal_cutoff = cutoff / nyq

    b, a = butter(order, normal_cutoff, btype='low', analog=False)

    return filtfilt(b, a, data)



print("Loading data files...")



# --- 2. LOAD PRE-CALCULATED DATA ---

# Load IMU Data (from your EKF/Madgwick script)

try:

    df_imu = pd.read_csv('imu_calculated_angles.csv')

    imu_time = df_imu['time'].values

    imu_angle = df_imu['angle'].values

except FileNotFoundError:

    print("Error: 'imu_calculated_angles.csv' not found. Run your measuring script first.")

    exit()



# Load Video Data (from your MediaPipe script)

try:

    df_vid = pd.read_csv('video_gait_data.csv')

    vid_time_raw = df_vid['timestamp'].values

    vid_angle_raw = df_vid['active_leg_angle'].values

except FileNotFoundError:

    print("Error: 'video_gait_data.csv' not found. Run your video script first.")

    exit()



# The video angle is already in the clinical format from the CSV, so we pass it through directly

vid_angle_clinical = vid_angle_raw

vid_angle_clean = lowpass_filter(vid_angle_clinical, cutoff=6.0, fs=30.0)



# --- 3. SYNCHRONIZATION (MANUAL ALIGNMENT) ---

print("Aligning timelines...")



# Apply the manual time offset (currently 0.0, so the red line starts at 0s)

vid_time_shifted = vid_time_raw + MANUAL_TIME_OFFSET



# --- 4. INTERPOLATION & ERROR ANALYSIS ---

# Interpolate the time-shifted video data precisely to the IMU timestamps

f_vid_final = interp1d(vid_time_shifted, vid_angle_clean, bounds_error=False, fill_value=np.nan)

vid_angle_aligned = f_vid_final(imu_time)



# Calculate Mean Absolute Error (MAE) where data overlaps

valid_indices = ~np.isnan(vid_angle_aligned)

if np.sum(valid_indices) > 0:

    mae = np.mean(np.abs(imu_angle[valid_indices] - vid_angle_aligned[valid_indices]))

    print(f"Mean Absolute Error (MAE): {mae:.2f} degrees")

else:

    mae = 0.0

    print("Warning: No overlapping data found. Check your timestamps.")



# --- 5. PLOTTING THE COMPARISON ---

plt.figure(figsize=(12, 6))



plt.plot(imu_time, imu_angle, label='IMU Sensor Angle', color='#0052cc', linewidth=2)

plt.plot(vid_time_shifted, vid_angle_clean, label='Video Camera Angle', color='#e60000', linestyle='--', linewidth=2)



plt.title(f"Sensor vs. Video Angle Validation\nMAE = {mae:.2f}°", fontsize=14, fontweight='bold')

plt.xlabel("Time (seconds)", fontsize=12)

plt.ylabel("Knee Flexion Angle (Degrees)", fontsize=12)

plt.grid(True, linestyle=':', alpha=0.7)

plt.axhline(0, color='black', linewidth=1, linestyle='-')

plt.legend(loc='upper right')

plt.tight_layout()

plt.show()
