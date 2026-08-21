import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from scipy.signal import butter, filtfilt
from sklearn.decomposition import PCA

# --- CONFIGURATION ---
SAMPLING_RATE = 100.0 
THIGH_NAME = '53E93F'  
SHANK_NAME = '53E9C7'   
CALIBRATION_SECONDS = 3.0

def lowpass_filter(data, cutoff=6.0, fs=100.0, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, cutoff / nyq, btype='low', analog=False)
    return filtfilt(b, a, data)

# --- 1. LOAD AND PREPARE DATA ---
try:
    df = pd.read_csv('knee_quat.csv')
except FileNotFoundError:
    print("Error: 'knee_quat.csv' not found.")
    exit()

thigh_df = df[df['sensor_name'].str.contains(THIGH_NAME, na=False)].sort_values('timestamp').reset_index(drop=True)
shank_df = df[df['sensor_name'].str.contains(SHANK_NAME, na=False)].sort_values('timestamp').reset_index(drop=True)

# Synchronize timestamps
merged = pd.merge_asof(thigh_df, shank_df, on='timestamp', suffixes=('_thigh', '_shank'), direction='nearest').dropna()
merged = merged.reset_index(drop=True)

if len(merged) < 100:
    print("Error: Not enough overlapping data between sensors.")
    exit()

# FIX: Restore microsecond to second conversion
time = merged['timestamp'].values - merged['timestamp'].values[0]
if np.max(time) > 10000:
    time = time / 1e6

# --- 2. EXTRACT QUATERNIONS ---
q_thigh_scipy = merged[['qx_thigh', 'qy_thigh', 'qz_thigh', 'qw_thigh']].to_numpy()
q_shank_scipy = merged[['qx_shank', 'qy_shank', 'qz_shank', 'qw_shank']].to_numpy()

rot_thigh = R.from_quat(q_thigh_scipy)
rot_shank = R.from_quat(q_shank_scipy)

# --- 3. PROPER RELATIVE ROTATION CALIBRATION ---
# Find how many samples make up the initial standing phase
calibration_samples = len(time[time <= CALIBRATION_SECONDS])
if calibration_samples < 10:
    calibration_samples = 100 # Fallback

# Average initial orientations
rot_thigh_0 = rot_thigh[:calibration_samples].mean()
rot_shank_0 = rot_shank[:calibration_samples].mean()

# Calculate the initial relative alignment (Shank relative to Thigh at t=0)
rot_rel_0 = rot_thigh_0.inv() * rot_shank_0

# Calculate the ongoing relative alignment at all times t
rot_rel_t = rot_thigh.inv() * rot_shank

# FIX: Zero out the baseline strictly in the Thigh's local frame
rot_knee = rot_rel_t * rot_rel_0.inv()

# --- 4. FUNCTIONAL CALIBRATION (PCA HINGE AXIS) ---
rot_vecs = rot_knee.as_rotvec()

# FIX: Only fit PCA on active movement to prevent fitting on static noise
mags = np.linalg.norm(rot_vecs, axis=1)
# Print the absolute maximum 3D rotation the sensors saw
max_raw_3d_angle = np.degrees(np.max(mags))
print(f"Max 3D Rotation (Before PCA): {max_raw_3d_angle:.2f}°")
active_indices = mags > np.radians(10) # Only look at angles > 10 degrees

pca = PCA(n_components=3)
if np.sum(active_indices) > 50:
    pca.fit(rot_vecs[active_indices])
else:
    pca.fit(rot_vecs) # Fallback if there is no large movement

true_hinge_axis = pca.components_[0]

# Project the 3D movement strictly onto the true hinge axis
flexion_rad = np.dot(rot_vecs, true_hinge_axis)
flexion_deg = np.degrees(flexion_rad)

# Ensure flexion tracks as a positive angle
if np.sum(flexion_deg) < 0:
    flexion_deg *= -1

clinical_knee_angle = lowpass_filter(flexion_deg, cutoff=6.0, fs=SAMPLING_RATE)

# --- 5. PLOTTING ---
plt.figure(figsize=(12, 6), dpi=150)

plt.plot(time, clinical_knee_angle, label='True Knee Flexion (PCA Corrected)', color='purple', linewidth=2.5)

# Highlight calibration phase
plt.axvspan(0, CALIBRATION_SECONDS, color='gray', alpha=0.2, label='Calibration Window')

plt.title('Clinical Kinematic Knee Angle (Functional Calibration)', fontsize=14, fontweight='bold')
plt.xlabel('Time (seconds)', fontsize=12)
plt.ylabel('Angle (Degrees)', fontsize=12)

max_angle = max(150, int(np.max(clinical_knee_angle)) + 20)
plt.yticks(np.arange(-20, max_angle, 10))

plt.grid(True, linestyle='--', alpha=0.7)
plt.axhline(0, color='black', linewidth=1.5, linestyle='-', label='Full Extension (0°)') 
plt.axhline(90, color='red', linewidth=1.5, linestyle='--', alpha=0.8, label='90° Flexion')

plt.legend(loc='upper right')
df_export = pd.DataFrame({'time': time, 'angle': clinical_knee_angle})
df_export.to_csv('imu_calculated_angles.csv', index=False)
print("Saved calculated IMU angles to 'imu_calculated_angles.csv'")
plt.tight_layout()
plt.show()
