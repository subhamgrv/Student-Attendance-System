# Face Recognition Attendance System

An automated **Student Attendance System** built with Python, OpenCV, Tkinter, and deep learning. The system registers students by capturing face samples, trains a face recognizer, then performs real-time recognition during attendance tracking — simultaneously detecting the student's **emotion** and **head pose**.

---

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Core Modules](#core-modules)
- [Models & Assets](#models--assets)
- [Data Files & Directories](#data-files--directories)
- [Prerequisites & Installation](#prerequisites--installation)
- [How to Run](#how-to-run)
- [Detailed Workflow](#detailed-workflow)
- [GUI Reference](#gui-reference)
- [Face Detection Comparison Tool](#face-detection-comparison-tool)
- [Head Pose Estimation Details](#head-pose-estimation-details)
- [Emotion Detection Details](#emotion-detection-details)
- [Known Limitations & Notes](#known-limitations--notes)

---

## Features

| Feature | Description |
|---|---|
| **Student Registration** | Capture ~60 face samples from a webcam, linked to ID, Name, and Phone Number |
| **LBPH Model Training** | Trains an OpenCV LBPH Face Recognizer on captured samples |
| **Real-time Recognition** | Identifies registered students live from webcam feed |
| **Emotion Detection** | Classifies 7 emotions (angry, disgust, scared, happy, sad, surprised, neutral) |
| **Head Pose Estimation** | Detects head orientation: Up, Down, Left, Right |
| **Automatic Attendance Logging** | Exports a timestamped CSV with Id, Name, Date, Time per session |
| **Unknown Face Capture** | Saves unrecognized faces to `ImagesUnknown/` for manual review |
| **Database Logging** | Appends tab-separated session records to `Database.txt` |
| **Tkinter GUI** | Clean desktop UI with buttons for all major operations |

---

## Project Structure

```
Attendence/
│
├── merge.py                          # Main application (full feature set incl. head pose GUI button)
├── train.py                          # Alternative main application (no head pose button)
│
├── face_detector.py                  # DNN-based face detection utility
├── face_landmarks.py                 # 68-point CNN facial landmark detection utility
├── head_pose_estimation.py           # Standalone head pose estimation script
│
├── haarcascade_frontalface_default.xml  # Haar Cascade for frontal face detection
├── _mini_XCEPTION.102-0.66.hdf5     # Pre-trained emotion classification model
├── Database.txt                      # Tab-separated session audit log
│
├── models/                           # DNN and ML model files
│   ├── res10_300x300_ssd_iter_140000.caffemodel  # SSD face detector (Caffe)
│   ├── deploy.prototxt               # Caffe model configuration
│   ├── opencv_face_detector_uint8.pb # Quantized TF face detector
│   ├── opencv_face_detector.pbtxt    # TF model config
│   ├── face_spoofing.pkl             # Face anti-spoofing model
│   ├── yolov3.weights                # YOLOv3 weights (~248 MB)
│   ├── classes.TXT                   # Object class labels for YOLO
│   └── pose_model/                   # TensorFlow SavedModel for facial landmarks
│
├── face_detection/                   # Standalone face detector comparison tool
│   ├── faces_detection.py            # Compares MTCNN, Dlib, DNN, Haar detectors
│   ├── README.md                     # Sub-module readme
│   └── models/                       # Models used by comparison tool
│
├── Attendance/                       # Output: timestamped attendance CSV files
├── StudentDetails/
│   └── StudentDetails.csv            # Registered student registry (Id, name, phone)
├── TrainingImage/                    # Raw captured face images for training
├── TrainingImageLabel/
│   └── Trainner.yml                  # Saved LBPH recognizer model
├── ImagesUnknown/                    # Saved frames of unrecognized faces
└── Backup/
    └── train.py                      # Backup of an earlier training script version
```

---

## Core Modules

### `merge.py` — Main Application
The primary entry point. Launches the Tkinter GUI and includes all five operations: DataSet capture, Training, Recognition, Head Pose, and Quit. It integrates:
- **Haar Cascade** (`haarcascade_frontalface_default.xml`) for face detection during dataset capture and recognition.
- **LBPH Recognizer** (`cv2.face.LBPHFaceRecognizer_create()`) for face identification.
- **mini-XCEPTION Keras model** for real-time emotion classification.
- Inline head pose logic (functions imported and also replicated directly in the file).

### `train.py` — Alternative Application
Functionally identical to `merge.py` but uses `tensorflow.keras.utils.img_to_array` instead of `keras.preprocessing.image.img_to_array`, runs at `1920x1080` resolution, and does **not** include the head pose button. Useful as a more stable/updated alternative.

### `face_detector.py` — DNN Face Detection Utility
Wraps OpenCV's DNN module for high-accuracy face detection using a **ResNet-10 SSD** model (Caffe or quantized TF).

| Function | Description |
|---|---|
| `get_face_detector(modelFile, configFile, quantized)` | Loads the DNN face detection model. Defaults to Caffe (`res10_300x300_ssd_iter_140000.caffemodel` + `deploy.prototxt`). Set `quantized=True` for TF uint8 model. |
| `find_faces(img, model)` | Detects faces in an image. Returns a list of `[x, y, x1, y1]` bounding boxes for detections with confidence > 0.5. |
| `draw_faces(img, faces)` | Draws red rectangles around all detected faces on the image in-place. |

### `face_landmarks.py` — CNN Facial Landmark Detection Utility
Uses a **TensorFlow SavedModel** (`models/pose_model`) to predict 68 facial landmark points (x, y) on a detected face region.  
*Original model from:* https://github.com/yinguobing/cnn-facial-landmark

| Function | Description |
|---|---|
| `get_landmark_model(saved_model)` | Loads the TF SavedModel from `models/pose_model`. |
| `get_square_box(box)` | Normalizes a face bounding box into a square for consistent cropping. |
| `move_box(box, offset)` | Translates a bounding box by a given pixel offset vector. |
| `detect_marks(img, model, face)` | Crops and resizes the face region to 128×128 px, runs inference, and returns 68 landmark `(x, y)` coordinate pairs scaled back to the original image. |
| `draw_marks(image, marks, color)` | Draws 2-pixel circles at each of the 68 landmark positions. |

### `head_pose_estimation.py` — Standalone Head Pose Script
A standalone script (also integrated into `merge.py`) that determines 3D head orientation from 2D facial landmark positions using **`cv2.solvePnP`** (UPNP method).

**3D Reference Points Used (generic face model):**

| Point | 3D Coordinates |
|---|---|
| Nose tip | (0.0, 0.0, 0.0) |
| Chin | (0.0, -330.0, -65.0) |
| Left eye left corner | (-225.0, 170.0, -135.0) |
| Right eye right corner | (225.0, 170.0, -135.0) |
| Left mouth corner | (-150.0, -150.0, -125.0) |
| Right mouth corner | (150.0, -150.0, -125.0) |

**Camera Matrix** is estimated from the image dimensions assuming no lens distortion:
```
[[focal_length,      0,        center_x],
 [     0,       focal_length,  center_y],
 [     0,            0,            1   ]]
```

**Head Position Logic (angle thresholds ≥ 48°):**

| Condition | Detected Pose |
|---|---|
| `ang1 >= 48` | Head down |
| `ang1 <= -48` | Head up |
| `ang2 >= 48` | Head right |
| `ang2 <= -48` | Head left |

---

## Models & Assets

| File | Purpose | Size |
|---|---|---|
| `haarcascade_frontalface_default.xml` | OpenCV Haar Cascade for frontal face detection (used in DataSet & Recognition steps) | ~928 KB |
| `_mini_XCEPTION.102-0.66.hdf5` | Keras mini-XCEPTION emotion classifier. Input: 64×64 grayscale ROI. Output: 7-class probability | ~853 KB |
| `models/res10_300x300_ssd_iter_140000.caffemodel` | ResNet-10 SSD face detector (Caffe). Used by `face_detector.py` | ~10.2 MB |
| `models/deploy.prototxt` | Caffe model network configuration | ~27 KB |
| `models/opencv_face_detector_uint8.pb` | Quantized TF face detector (alternative to Caffe) | ~2.6 MB |
| `models/opencv_face_detector.pbtxt` | TF model configuration | ~34 KB |
| `models/pose_model/` | TF SavedModel for 68-point facial landmark prediction | — |
| `models/face_spoofing.pkl` | Anti-spoofing classifier pickle | ~179 KB |
| `models/yolov3.weights` | YOLOv3 object detection weights | ~248 MB |
| `models/classes.TXT` | COCO class names for YOLOv3 | ~624 B |

---

## Data Files & Directories

### `StudentDetails/StudentDetails.csv`
Registry of all enrolled students. Written to by the **DataSet** step.

```
Id,name,phone
1,Mudassir,8377874564
2,Aman,1234567890
3,Shahid,9521428701
4,Subham,8228009897
```

### `Attendance/` — Session CSV Files
A new attendance file is created every time a recognition session ends (user presses `q`). Filename format:
```
Attendance_YYYY-MM-DD_HH-MM-SS.csv
```
Columns:
```
Id, Name, Date, Time
```
Duplicate entries (same Id in one session) are automatically dropped, keeping the first occurrence.

### `TrainingImage/`
Stores raw grayscale face images captured during the DataSet step. Naming convention:
```
{Name}.{Id}.{sampleNumber}.jpg
```
Up to **60 samples** are captured per student per registration.

### `TrainingImageLabel/Trainner.yml`
The serialized LBPH Face Recognizer model trained from the `TrainingImage/` dataset. Generated by the **Training** step.

### `ImagesUnknown/`
Stores frames of faces that could not be recognized (confidence > 77). Naming: `Image{N}.jpg`.

### `Database.txt`
A plain-text audit log. Each time the main script starts, a header line is appended:
```
DATE     TIME            TEACHER NAME        STUDENT NAME
```
On session end (when the flag is set), the actual teacher/student data lines are written in tab-separated format.

---

## Prerequisites & Installation

**Python 3.7–3.9 is recommended** for best compatibility between OpenCV contrib, Keras, and TensorFlow versions.

### Required Libraries

```bash
pip install opencv-python
pip install opencv-contrib-python
pip install numpy
pip install pandas
pip install pillow
pip install imutils
pip install tensorflow
pip install keras
```

> ⚠️ **Important:** Both `opencv-python` and `opencv-contrib-python` must be installed. The contrib package provides `cv2.face.LBPHFaceRecognizer_create()` used for recognition.

### Optional (for `face_detection/faces_detection.py` comparison tool only)

```bash
pip install mtcnn
pip install dlib
```

> Tkinter is bundled with standard Python on Windows. No separate installation needed.

### Directory Setup
Ensure these directories exist before running:
```bash
mkdir Attendance
mkdir StudentDetails
mkdir TrainingImage
mkdir TrainingImageLabel
mkdir ImagesUnknown
```

---

## How to Run

### Main Application (Full Features)
```bash
python merge.py
```

### Alternative Application (No Head Pose Button)
```bash
python train.py
```

### Standalone Head Pose Estimation (Webcam)
```bash
python head_pose_estimation.py
```

### Face Detector Comparison Tool
```bash
cd face_detection
python faces_detection.py
```

---

## Detailed Workflow

```
1. REGISTER STUDENT
   ├── Enter Student USN (numeric)
   ├── Enter Student Name (alphabetical only)
   ├── Enter Phone Number
   └── Click [DataSet]
         └── Webcam opens → Haar Cascade detects face
               └── 60 grayscale face images saved to TrainingImage/
                     └── Student info appended to StudentDetails.csv

2. TRAIN MODEL
   └── Click [Training]
         └── All images in TrainingImage/ are loaded & labeled by ID
               └── LBPH Recognizer trained → Trainner.yml saved

3. TAKE ATTENDANCE
   └── Click [Recognition]
         ├── Webcam opens
         ├── For each detected face:
         │     ├── LBPH predicts ID + confidence
         │     │     ├── conf < 70  → Recognized: log Id, Name, Date, Time
         │     │     └── conf ≥ 70  → "Unknown"
         │     └── Emotion classifier predicts from 64×64 ROI
         │           └── Label drawn on frame
         └── Press [q] to quit
               └── Attendance CSV exported → Attendance/Attendance_DATE_TIME.csv

4. HEAD POSE (merge.py only)
   └── Click [headpose]
         └── Webcam opens
               ├── DNN detects faces
               ├── CNN predicts 68 landmarks
               ├── solvePnP computes rotation + translation vectors
               └── Angle thresholds determine: Up/Down/Left/Right
```

---

## GUI Reference

The Tkinter window (`merge.py`) is laid out as follows:

| Widget | Position | Action |
|---|---|---|
| **Enter Student USN** label + entry | y=50 | Input for numeric student ID |
| **Enter Student Name** label + entry | y=150 | Input for alphabetical student name |
| **Enter Phone NO** label + entry | y=250 | Input for phone number |
| **Updates** label + message | y=430 | Status feedback after each operation |
| **Attendance** label + message2 | y=580 | Displays attendance DataFrame on session end |
| **Clear** (×3) buttons | x=830, y=59/159/259 | Clears respective entry fields |
| **DataSet** button | x=300, y=500 | Starts face image capture |
| **Training** button | x=500, y=500 | Trains the LBPH model |
| **Recognition** button | x=700, y=500 | Starts attendance tracking |
| **headpose** button | x=800, y=500 | Starts head pose estimation (`merge.py` only) |
| **Quit** button | x=900, y=500 | Closes the application window |

**Confidence Threshold:**
- `conf < 70` → Face is recognized, attendance is logged.
- `70 ≤ conf ≤ 77` → Face is "Unknown", nothing logged.
- `conf > 77` → Face is "Unknown" **and** the frame is saved to `ImagesUnknown/`.

---

## Face Detection Comparison Tool

Located in `face_detection/faces_detection.py`. Demonstrates and visually compares **four different face detection algorithms** on the same image set from a `faces/` folder:

| Detector | Library | Method |
|---|---|---|
| **MTCNN** | `mtcnn` | Deep learning multi-task cascaded CNN |
| **Dlib HOG** | `dlib` | Histogram of Oriented Gradients + SVM |
| **OpenCV DNN** | `cv2.dnn` | ResNet-10 SSD Caffe model |
| **Haar Cascade** | `cv2` | Traditional cascade classifier |

All four detections are displayed in separate windows simultaneously for side-by-side comparison. Press any key to advance to the next image.

---

## Head Pose Estimation Details

The head pose pipeline (in `head_pose_estimation.py` and integrated into `merge.py`):

1. **Face Detection** — Uses `get_face_detector()` (ResNet SSD via OpenCV DNN).
2. **Landmark Detection** — Uses `get_landmark_model()` (TF SavedModel at `models/pose_model`). Detects 68 landmarks; key ones used:
   - `marks[30]` → Nose tip
   - `marks[8]` → Chin
   - `marks[36]` → Left eye left corner
   - `marks[45]` → Right eye right corner
   - `marks[48]` → Left mouth corner
   - `marks[54]` → Right mouth corner
3. **`cv2.solvePnP` (UPNP)** — Solves the Perspective-n-Point problem to get the rotation and translation vectors describing the head's 3D position relative to the camera.
4. **Projection** — Projects a point 1000 units along the Z-axis from the nose tip to draw the gaze direction line.
5. **Angle Calculation** — Computes pitch (`ang1`) and yaw (`ang2`) from the slope of the projected vectors using `math.atan`.
6. **3D Annotation Box** — `draw_annotation_box()` projects a 3D bounding cuboid onto the image plane using `get_2d_points()`.

---

## Emotion Detection Details

The emotion classifier uses the **mini-XCEPTION** architecture, a lightweight depth-wise separable convolution model:

- **Input:** 64×64 grayscale face ROI, normalized to [0, 1].
- **Output:** Softmax probability over 7 emotion classes.
- **Classes (in order):** `angry`, `disgust`, `scared`, `happy`, `sad`, `surprised`, `neutral`.
- **Model file:** `_mini_XCEPTION.102-0.66.hdf5` (trained for 102 epochs, ~66% validation accuracy).
- The predicted class label with `np.argmax()` is displayed above the face bounding box during recognition.

---

## Known Limitations & Notes

- **Directory creation**: The `Attendance/`, `StudentDetails/`, `TrainingImage/`, `TrainingImageLabel/`, and `ImagesUnknown/` folders must exist before running. The application does not create them automatically.
- **Training prerequisite**: At least one student must be registered (DataSet step completed) before clicking Training.
- **Recognition prerequisite**: Training must be done at least once so `Trainner.yml` exists.
- **`merge.py` import conflict**: `cv2` and `numpy` are imported twice at the top of `merge.py`. This is harmless but redundant.
- **`np.float` deprecation**: `np.float` is deprecated in NumPy ≥ 1.24. Replace with `float` or `np.float64` in `head_pose_estimation.py` line 33 and `merge.py` line 311 if you encounter a `TypeError`.
- **Database.txt growth**: The header line is appended every time the script starts. This file grows unboundedly and currently only writes actual data when a specific flag condition is met.
- **Camera index**: All webcam calls use `cv2.VideoCapture(0)`. Change the index if using an external camera.
- **Student name validation**: `TakeImages()` requires the name field to be purely alphabetical (`name.isalpha()`). Names with spaces or hyphens will fail validation.
