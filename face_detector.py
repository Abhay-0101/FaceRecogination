"""
Face Detection utility
CodSoft AI Internship - Task 5

Uses OpenCV's pre-trained Haar Cascade classifier to detect faces
in an image (or a video frame). This is the "detection" half of
the task; recognition is handled separately in face_recognizer.py.
"""

import cv2
import os

# Load the pre-trained Haar Cascade for frontal face detection.
# We bundle the XML file directly alongside this script instead of relying
# on cv2.data.haarcascades, because some OpenCV pip builds (notably on
# Windows) don't reliably ship/locate the data files internally.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_CASCADE_PATH = os.path.join(_SCRIPT_DIR, "haarcascade_frontalface_default.xml")

FACE_CASCADE = cv2.CascadeClassifier(_CASCADE_PATH)

if FACE_CASCADE.empty():
    raise IOError(
        f"Could not load Haar Cascade file at '{_CASCADE_PATH}'. "
        "Make sure 'haarcascade_frontalface_default.xml' is in the same "
        "folder as this script."
    )


def detect_faces(gray_frame):
    """
    Detects faces in a grayscale image/frame.
    Returns a list of bounding boxes: (x, y, width, height)
    """
    faces = FACE_CASCADE.detectMultiScale(
        gray_frame,
        scaleFactor=1.1,     # how much the image size is reduced at each scale
        minNeighbors=5,      # higher = fewer false positives
        minSize=(30, 30)     # ignore detections smaller than this
    )
    return faces


def draw_faces(frame, faces, labels=None):
    """
    Draws bounding boxes (and optional labels) around detected faces
    directly on the given color frame.
    """
    for i, (x, y, w, h) in enumerate(faces):
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        if labels and i < len(labels):
            cv2.putText(
                frame, labels[i], (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
            )
    return frame
