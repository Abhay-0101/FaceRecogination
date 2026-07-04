# Task 5 - Face Detection and Recognition

**CodSoft AI Internship**

## About
A face detection and recognition system using OpenCV:
- **Detection**: OpenCV's pre-trained Haar Cascade classifier locates faces
  in a webcam feed in real time.
- **Recognition**: An LBPH (Local Binary Patterns Histograms) recognizer,
  trained on your own captured face images, identifies *who* each detected
  face belongs to.

## Files
| File | Purpose |
|---|---|
| `face_detector.py` | Shared detection logic (Haar Cascade) used by the other scripts |
| `capture_faces.py` | Captures ~30 face images from your webcam to build a training dataset |
| `train_recognizer.py` | Trains the LBPH recognizer on the captured dataset |
| `recognize_faces.py` | Runs live detection + recognition on your webcam feed |

## How it works
1. **Haar Cascade Detection**: A classical machine-learning object detector
   trained on thousands of positive/negative face images, using simple
   rectangular features to quickly scan the image for face-like patterns.
2. **LBPH Recognition**: Each detected face is divided into small regions;
   a texture histogram is computed for each region using local binary
   patterns. A new face is recognized by comparing its histogram to the
   histograms of known faces from training — the closest match (lowest
   distance) wins, provided it's below a confidence threshold.

## How to run

**Step 1 — Build your dataset** (run once per person):
```bash
python capture_faces.py "YourName"
```
This opens your webcam and saves ~30 cropped face images to `dataset/YourName/`.
Repeat for anyone else you want the AI to recognize.

**Step 2 — Train the recognizer:**
```bash
python train_recognizer.py
```
This trains on everyone in `dataset/` and saves `face_model.yml` + `labels.txt`.

**Step 3 — Run live detection & recognition:**
```bash
python recognize_faces.py
```
Green boxes are drawn around detected faces, labeled with the recognized
name and confidence score (or "Unknown" if no good match is found).
Press `q` to quit.

> Note: If you skip Steps 1–2, `recognize_faces.py` still works — it will
> simply run face **detection** only, labeling every face as "Face".

## Requirements
```bash
pip install opencv-contrib-python numpy
```
(`opencv-contrib-python` is required, not just `opencv-python` — the `cv2.face`
module used for LBPH recognition lives in the contrib package.)

## Tech used
- Python 3
- OpenCV (Haar Cascade for detection, LBPH for recognition)
- NumPy

---
Part of the CodSoft Artificial Intelligence Internship (Task 5 of 5).
