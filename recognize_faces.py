"""
Face Detection and Recognition (Live Webcam)
CodSoft AI Internship - Task 5

Detects faces in a live webcam feed (Haar Cascade) and, if a trained
model exists, recognizes who each detected face belongs to (LBPH).

If no trained model is found, this simply runs face DETECTION only,
so you can demo detection even before training a recognizer.

Usage:
    python3 recognize_faces.py
Press 'q' to quit.
"""

import cv2
import os
from face_detector import detect_faces

MODEL_PATH = "face_model.yml"
LABELS_PATH = "labels.txt"
CONFIDENCE_THRESHOLD = 80  # LBPH: LOWER distance = more confident match


def load_recognizer():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH)):
        return None, None

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)

    with open(LABELS_PATH) as f:
        label_names = [line.strip() for line in f.readlines()]

    return recognizer, label_names


def run():
    recognizer, label_names = load_recognizer()
    recognition_enabled = recognizer is not None

    if recognition_enabled:
        print(f"Recognition enabled. Known people: {label_names}")
    else:
        print("No trained model found — running detection only.")
        print("(Run capture_faces.py then train_recognizer.py to enable recognition.)")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: could not access the webcam.")
        return

    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray)

        for (x, y, w, h) in faces:
            label = "Face"

            if recognition_enabled:
                face_crop = cv2.resize(gray[y:y + h, x:x + w], (200, 200))
                predicted_label, confidence = recognizer.predict(face_crop)
                # Lower confidence value = better match in LBPH
                if confidence < CONFIDENCE_THRESHOLD:
                    label = f"{label_names[predicted_label]} ({confidence:.0f})"
                else:
                    label = "Unknown"

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Face Detection & Recognition - press q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
