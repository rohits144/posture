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

# Global Variables
distraction_start_time = None
last_capture_time = 0
CAPTURE_THRESHOLD = 5
COOLDOWN_PERIOD = 10
latest_image_path = "" # To store the filename for the CSV log

# Write CSV Headers
with open(csv_file, mode='w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Timestamp', 'Focus_Status', 'Posture_Error', 'Head_Offset', 'Captured_Image'])

# --- VISUALIZATION WITH IMAGE OVERLAY ---
def generate_report(file_path):
    print(f"\n--- Generating Session Report with Images ---")
    try:
        df = pd.read_csv(file_path)
        if df.empty: return

        fig, ax = plt.subplots(figsize=(14, 7))
        ax.plot(df['Timestamp'], df['Focus_Status'], label='Focus Level', color='#2ecc71', linewidth=2)
        ax.fill_between(df['Timestamp'], df['Focus_Status'], color="#2ecc71", alpha=0.1)

        # Loop through data to find rows where an image was captured
        for i, row in df.iterrows():
            if pd.notna(row['Captured_Image']) and os.path.exists(row['Captured_Image']):
                # Load and shrink the image for the chart
                img = plt.imread(row['Captured_Image'])
                imagebox = OffsetImage(img, zoom=0.1) # Adjust zoom to change thumbnail size
                
                # Position the image at the timestamp (x) and status 0 (y)
                ab = AnnotationBbox(imagebox, (row['Timestamp'], 0),
                                    xybox=(0, -60), # Move image below the point
                                    xycoords='data',
                                    boxcoords="offset points",
                                    arrowprops=dict(arrowstyle="->", color='red'))
                ax.add_artist(ab)

        plt.title(f'Productivity Analytics: {session_id}')
        plt.xlabel('Time')
        plt.ylabel('Focused (1) vs Distracted (0)')
        plt.ylim(-0.5, 1.2)
        plt.xticks(rotation=45)
        plt.tight_layout()
        print("Done! Close the graph to exit.")
        plt.show()
    except Exception as e:
        print(f"Graph Error: {e}")

def signal_handler(sig, frame):
    cap.release()
    cv2.destroyAllWindows()
    generate_report(csv_file)
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)

# --- AI & LOOP ---
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = "pose_landmarker_heavy.task"
ideal_nose_y = None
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
        results = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame), int(time.time() * 1000))

        if results.pose_landmarks:
            landmarks = results.pose_landmarks[0]
            nose, l_sh, r_sh = landmarks[0], landmarks[11], landmarks[12]

            if cv2.waitKey(1) & 0xFF == ord('c'):
                ideal_nose_y = nose.y
                print("Calibrated.")

            if ideal_nose_y is not None:
                is_distracted = (nose.y - ideal_nose_y) > 0.07 # Simplified for example
                
                # Handle Image Capture
                image_to_save = ""
                if is_distracted:
                    if distraction_start_time is None: distraction_start_time = time.time()
                    if (time.time() - distraction_start_time >= CAPTURE_THRESHOLD) and (time.time() - last_capture_time > COOLDOWN_PERIOD):
                        image_to_save = f"captures/distracted_{datetime.now().strftime('%H-%M-%S')}.jpg"
                        cv2.imwrite(image_to_save, display_frame)
                        last_capture_time = time.time()
                else:
                    distraction_start_time = None

                # Logging
                if time.time() - last_log_time >= 1.0:
                    with open(csv_file, mode='a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([datetime.now().strftime("%H:%M:%S"), 0 if is_distracted else 1, 0, 0, image_to_save])
                    last_log_time = time.time()

        cv2.imshow('FocusGuard (Visual Analytics)', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break