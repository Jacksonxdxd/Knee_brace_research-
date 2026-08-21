import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

mp_pose = mp.solutions.pose

def calculate_angle(a, b, c):
    """Calculates the clinical angle between three points (0 deg = straight)."""
    a = np.array(a) # Hip
    b = np.array(b) # Knee
    c = np.array(c) # Ankle
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    
    if angle > 180.0:
        angle = 360 - angle
        
    # Convert so straight leg = 0 degrees, bending increases angle
    clinical_angle = np.abs(180.0 - angle)
    return clinical_angle 

# --- LOWER BODY CONFIGURATION ---
LOWER_BODY_LANDMARKS = [23, 24, 25, 26, 27, 28, 29, 30, 31, 32]

LOWER_BODY_CONNECTIONS = [
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31), # Left Leg
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32), # Right Leg
    (23, 24) # Connect Hips
]

# --- SETUP VIDEO AND VARIABLES ---
video_path = 'my_video5.mp4' 
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Error: Could not open video file '{video_path}'.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0 or np.isnan(fps):
    fps = 30.0  # Fallback FPS if reading metadata fails

frame_count = 0

# Variables for Real-Time Dashboard tracking
left_min_angle = 180.0
left_max_angle = 0.0

right_min_angle = 180.0
right_max_angle = 0.0

# Lists for Data Analysis & Export
timestamps = []
left_leg_angles = []
right_leg_angles = []

print("Processing video stream...")

# --- 1. PROCESSING LOOP ---
with mp_pose.Pose(model_complexity=2, min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        
        if not ret:
            print("\nFinished processing the video.")
            break
        
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = pose.process(image)
        
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        height, width, _ = image.shape
        
        l_angle, r_angle = 0.0, 0.0
        
        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            
            # --- LEFT KNEE ANGLE ---
            try:
                l_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x, landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
                l_knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x, landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]
                l_ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x, landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
                
                if (landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].visibility > 0.5 and 
                    landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].visibility > 0.5 and 
                    landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].visibility > 0.5):
                    
                    l_angle = calculate_angle(l_hip, l_knee, l_ankle)
                    
                    if l_angle > left_max_angle: left_max_angle = l_angle
                    if l_angle < left_min_angle: left_min_angle = l_angle
                    
                    l_knee_pos = tuple(np.multiply(l_knee, [width, height]).astype(int))
                    cv2.putText(image, f"{int(l_angle)}", l_knee_pos, 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            except Exception:
                pass

            # --- RIGHT KNEE ANGLE ---
            try:
                r_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
                r_knee = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]
                r_ankle = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x, landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]
                
                if (landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].visibility > 0.5 and 
                    landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].visibility > 0.5 and 
                    landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].visibility > 0.5):
                    
                    r_angle = calculate_angle(r_hip, r_knee, r_ankle)
                    
                    if r_angle > right_max_angle: right_max_angle = r_angle
                    if r_angle < right_min_angle: right_min_angle = r_angle
                    
                    r_knee_pos = tuple(np.multiply(r_knee, [width, height]).astype(int))
                    cv2.putText(image, f"{int(r_angle)}", r_knee_pos, 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            except Exception:
                pass
            
            # --- CUSTOM SKELETON DRAWING ---
            for connection in LOWER_BODY_CONNECTIONS:
                pt1_idx, pt2_idx = connection
                pt1 = landmarks[pt1_idx]
                pt2 = landmarks[pt2_idx]
                
                if pt1.visibility > 0.5 and pt2.visibility > 0.5:
                    x1, y1 = int(pt1.x * width), int(pt1.y * height)
                    x2, y2 = int(pt2.x * width), int(pt2.y * height)
                    cv2.line(image, (x1, y1), (x2, y2), (245, 117, 66), 3)
            
            for idx in LOWER_BODY_LANDMARKS:
                lm = landmarks[idx]
                if lm.visibility > 0.5:
                    cx, cy = int(lm.x * width), int(lm.y * height)
                    cv2.circle(image, (cx, cy), 6, (245, 66, 230), -1)

            # Store continuous motion data
            timestamps.append(frame_count / fps)
            left_leg_angles.append(l_angle)
            right_leg_angles.append(r_angle)

        # --- REAL-TIME ROM DASHBOARD ---
        overlay = image.copy()
        cv2.rectangle(overlay, (0, 0), (680, 150), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, image, 0.4, 0, image)
        
        l_rom_total = left_max_angle - left_min_angle if left_max_angle > 0 else 0
        r_rom_total = right_max_angle - right_min_angle if right_max_angle > 0 else 0
        
        # Left Leg Column
        cv2.putText(image, 'LEFT KNEE ROM', (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(image, f"Max Ext (Straight): {int(left_min_angle) if left_min_angle != 180 else 0} deg", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(image, f"Max Flex (Bent): {int(left_max_angle)} deg", (15, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2, cv2.LINE_AA)
        cv2.putText(image, f"Total ROM: {int(l_rom_total)} deg", (15, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        # Right Leg Column
        cv2.putText(image, 'RIGHT KNEE ROM', (365, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(image, f"Max Ext (Straight): {int(right_min_angle) if right_min_angle != 180 else 0} deg", (365, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(image, f"Max Flex (Bent): {int(right_max_angle)} deg", (365, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2, cv2.LINE_AA)
        cv2.putText(image, f"Total ROM: {int(r_rom_total)} deg", (365, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        
        cv2.imshow('Bilateral Lower Body & ROM Analysis', image)

        frame_count += 1

        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

# --- 2. SUMMARY TERMINAL OUTPUT ---
print(f"--- FINAL RANGE OF MOTION ---")
print(f"LEFT KNEE  -> Max Ext: {round(left_min_angle if left_min_angle != 180 else 0, 1)} deg | Max Flex: {round(left_max_angle, 1)} deg | Total ROM: {round(left_max_angle - (left_min_angle if left_min_angle != 180 else 0), 1)} deg")
print(f"RIGHT KNEE -> Max Ext: {round(right_min_angle if right_min_angle != 180 else 0, 1)} deg | Max Flex: {round(right_max_angle, 1)} deg | Total ROM: {round(right_max_angle - (right_min_angle if right_min_angle != 180 else 0), 1)} deg")

# --- 3. AUTOMATIC ACTIVE LEG DETECTION ---
left_variance = np.var(left_leg_angles) if len(left_leg_angles) > 0 else 0
right_variance = np.var(right_leg_angles) if len(right_leg_angles) > 0 else 0

print("\n--- Leg Movement Detection ---")
print(f"Left Leg Variance:  {left_variance:.2f}")
print(f"Right Leg Variance: {right_variance:.2f}")

if right_variance > left_variance:
    print("-> Active Leg Detected: RIGHT LEG")
    active_angles = right_leg_angles
    active_leg_name = "Right Leg"
else:
    print("-> Active Leg Detected: LEFT LEG")
    active_angles = left_leg_angles
    active_leg_name = "Left Leg"

# --- 4. CSV DATA EXPORT ---
print("\nSaving video gait dataset to 'video_gait_data.csv'...")
df_export = pd.DataFrame({
    'timestamp': timestamps,
    'left_knee_angle': left_leg_angles,
    'right_knee_angle': right_leg_angles,
    'active_leg_angle': active_angles
})
df_export.to_csv('video_gait_data.csv', index=False)
print("Save complete!")

# --- 5. PLOTTING GRAPH ---
plt.figure(figsize=(12, 6))
plt.plot(timestamps, left_leg_angles, label='Left Knee Angle', color='blue', alpha=0.6, linestyle='--')
plt.plot(timestamps, right_leg_angles, label='Right Knee Angle', color='orange', alpha=0.6, linestyle='--')
plt.plot(timestamps, active_angles, label=f'Active Leg ({active_leg_name})', color='red', linewidth=2.5)

plt.title('Bilateral Knee Kinematics Analysis', fontsize=14, fontweight='bold')
plt.xlabel('Time (seconds)', fontsize=12)
plt.ylabel('Knee Flexion Angle (Degrees)', fontsize=12)
plt.grid(True, linestyle=':', alpha=0.7)
plt.axhline(0, color='black', linewidth=1, linestyle='-') 
plt.legend(loc='upper right')
plt.tight_layout()
plt.show()
