import cv2
import mediapipe as mp
import time
import csv
import os
import signal
import sys
from datetime import datetime
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

# --- CONFIGURATION & FOLDERS ---
if not os.path.exists('logs'): os.makedirs('logs')
if not os.path.exists('captures'): os.makedirs('captures')

session_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
csv_file = f"logs/session_{session_id}.csv"

# Logic Variables
distraction_start_time = None
last_capture_time = 0
CAPTURE_THRESHOLD = 5
COOLDOWN_PERIOD = 10
ideal_nose_y = None

# Write CSV Headers
with open(csv_file, mode='w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Timestamp', 'Focus_Status', 'Posture_Error', 'Head_Offset', 'Captured_Image'])

# --- VISUALIZATION ---
def generate_report(file_path):
    print(f"\n--- Generating Session Report ---")
    try:
        df = pd.read_csv(file_path)
        if df.empty: return
        fig, ax = plt.subplots(figsize=(14, 7))
        ax.plot(df['Timestamp'], df['Focus_Status'], label='Focus Level', color='#2ecc71', linewidth=2)
        
        for i, row in df.iterrows():
            if pd.notna(row['Captured_Image']) and os.path.exists(row['Captured_Image']):
                img = plt.imread(row['Captured_Image'])
                imagebox = OffsetImage(img, zoom=0.1)
                ab = AnnotationBbox(imagebox, (row['Timestamp'], 0), xybox=(0, -60),
                                    xycoords='data', boxcoords="offset points",
                                    arrowprops=dict(arrowstyle="->", color='red'))
                ax.add_artist(ab)

        plt.title(f'Productivity Analytics: {session_id}')
        plt.xlabel('Time')
        plt.ylabel('Focused (1) vs Distracted (0)')
        plt.ylim(-0.5, 1.2)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
    except Exception as e: print(f"Graph Error: {e}")

def signal_handler(sig, frame):
    cap.release()
    cv2.destroyAllWindows()
    generate_report(csv_file)
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)

# --- AI SETUP ---
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = "pose_landmarker_heavy.task"
options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO
)

with PoseLandmarker.create_from_options(options) as landmarker:
    cap = cv2.VideoCapture(0)
    last_log_time = time.time()
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success: break
        
        display_frame = frame.copy()
        timestamp_ms = int(time.time() * 1000)
        results = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame), timestamp_ms)

        # UI Defaults
        status_msg = "PLEASE CALIBRATE (Press 'C')"
        status_color = (0, 255, 255) # Yellow
        posture_msg = ""
        posture_color = (255, 255, 255)
        image_to_save = ""

        if results.pose_landmarks:
            landmarks = results.pose_landmarks[0]
            nose, l_eye, r_eye, l_sh, r_sh = landmarks[0], landmarks[2], landmarks[5], landmarks[11], landmarks[12]

            # Handle Calibration
            if cv2.waitKey(1) & 0xFF == ord('c'):
                ideal_nose_y = nose.y
                print("Calibrated!")

            if ideal_nose_y is not None:
                # 1. Calculate Behaviors
                head_offset = nose.x - ((l_eye.x + r_eye.x) / 2)
                shoulder_tilt = abs(l_sh.y - r_sh.y)
                
                is_phone = (nose.y - ideal_nose_y) > 0.07
                is_looking_away = abs(head_offset) > 0.015
                is_bad_posture = shoulder_tilt > 0.04

                # 2. Set Status Message
                if is_phone or is_looking_away:
                    status_msg = "STATUS: DISTRACTED"
                    status_color = (0, 0, 255) # Red
                else:
                    status_msg = "STATUS: WORKING"
                    status_color = (0, 255, 0) # Green

                # 3. Set Posture Message
                if is_bad_posture:
                    posture_msg = "POSTURE: WRONG"
                    posture_color = (0, 0, 255) # Red
                else:
                    posture_msg = "POSTURE: CORRECT"
                    posture_color = (0, 255, 0) # Green

                # 4. Handle Image Capture Logic
                if is_phone or is_looking_away or is_bad_posture:
                    if distraction_start_time is None: distraction_start_time = time.time()
                    if (time.time() - distraction_start_time >= CAPTURE_THRESHOLD) and (time.time() - last_capture_time > COOLDOWN_PERIOD):
                        image_to_save = f"captures/distracted_{datetime.now().strftime('%H-%M-%S')}.jpg"
                        cv2.imwrite(image_to_save, display_frame)
                        last_capture_time = time.time()
                else:
                    distraction_start_time = None

                # 5. Logging (1s interval)
                if time.time() - last_log_time >= 1.0:
                    with open(csv_file, mode='a', newline='') as f:
                        writer = csv.writer(f)
                        current_focus = 0 if (is_phone or is_looking_away or is_bad_posture) else 1
                        writer.writerow([datetime.now().strftime("%H:%M:%S"), current_focus, round(shoulder_tilt, 4), round(head_offset, 4), image_to_save])
                    last_log_time = time.time()

        # Draw UI Overlays
        cv2.rectangle(frame, (0, 0), (350, 80), (0, 0, 0), -1) # Dark background for text
        cv2.putText(frame, status_msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(frame, posture_msg, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, posture_color, 2)
        
        cv2.imshow('FocusGuard AI', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()