This is a complete README file for your project, titled **FocusGuard AI**. It is designed to be clear, professional, and easy for any user (or your future self) to follow.

---

# FocusGuard AI: Real-Time Behavior & Posture Monitor

**FocusGuard AI** is a computer vision-powered productivity tool that uses your webcam to monitor your work habits. It tracks your posture, head orientation, and phone usage in real-time, providing visual feedback and logging your performance data into detailed reports.

When you finish a session, the application automatically generates a productivity graph featuring "evidence snapshots" of moments where you were distracted.

## 🚀 Key Features

* **Posture Correction:** Detects slouching or uneven shoulder alignment.
* **Phone/Distraction Detection:** Identifies when your head drops below a calibrated baseline (common when using a smartphone).
* **Focus Tracking:** Monitors head rotation to detect when you are looking away from your primary monitor.
* **Evidence Capture:** Automatically captures and saves a photo if you remain distracted for more than 5 seconds.
* **Data Analytics:** Logs session data to CSV and generates a Matplotlib-based visual report upon exit.

---

## 🛠️ Prerequisites

Before running the project, ensure you have **Python 3.10+** installed.

### 1. Install Dependencies

Run the following command in your terminal to install the necessary libraries:

```bash
pip install opencv-python mediapipe pandas matplotlib Pillow

```

### 2. Download the AI Model

This project requires the MediaPipe Pose Landmarker model to function.

1. Download the **pose_landmarker_heavy.task** file from [Google's MediaPipe Models](https://www.google.com/search?q=https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task).
2. Place the downloaded `.task` file in the **same directory** as your `main.py`.

---

## 📂 Project Structure

* `main.py`: The core application script.
* `pose_landmarker_heavy.task`: The AI model (must be downloaded manually).
* `/logs/`: Directory where session CSV files are stored.
* `/captures/`: Directory where distraction evidence photos are stored.

---

## 📖 How to Use

### Step 1: Grant Permissions (macOS Users)

If you are on a Mac, you must allow your Terminal/IDE to access the camera:

* Go to **System Settings** > **Privacy & Security** > **Camera**.
* Toggle the switch for your **Terminal** or **VS Code** to **ON**.

### Step 2: Run the Script

Execute the script using Python:

```bash
python3 main.py

```

### Step 3: Calibration

Once the webcam window opens, sit in your ideal, upright working position looking directly at your monitor. **Press the 'C' key** on your keyboard.

* The system will lock in your nose and shoulder position as the "Productive Baseline."
* Calibration is essential for accurate distraction detection.

### Step 4: Work and Monitor

* **Green Text:** You are working properly.
* **Orange/Yellow Text:** Your posture needs correction or you are looking away.
* **Red Text:** You are distracted (e.g., looking down at your phone).
* If you stay in a **Red** state for more than 5 seconds, the script will save a photo to the `/captures` folder.

### Step 5: Stop and View Report

To end your session, go to the terminal and press **Ctrl+C**.

1. The webcam feed will close.
2. The script will process the logged data.
3. A window will pop up showing a graph of your focus levels over time, with your distraction photos pinned to the timeline.

---

## 📊 Understanding the Data

The CSV files in the `/logs` folder use the following logic for the `Focus_Status` column:

* **1:** Focused (Optimal posture and gaze).
* **0:** Distracted (Posture violation, looking away, or phone usage).

The generated graph allows you to visualize exactly when your productivity dipped and provides visual context via the captured thumbnails.

---

## ⚖️ Privacy Note

FocusGuard AI processes all video frames **locally** on your machine using your CPU/GPU. No video data is ever uploaded to the cloud or transmitted over the internet. Images are only saved to your local `/captures` folder.