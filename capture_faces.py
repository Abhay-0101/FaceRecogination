"""
Dataset Capture Tool
CodSoft AI Internship - Task 5

Captures face images from your webcam to build a training dataset
for the recognizer. Run this once per person you want the AI to
recognize (e.g. once for yourself, once for a friend).

Usage:
    python3 capture_faces.py "Abhay"

This saves cropped, grayscale face images to:
    dataset/Abhay/1.jpg, dataset/Abhay/2.jpg, ...
"""

import cv2
import os
import sys
from face_detector import detect_faces

SAMPLES_TO_CAPTURE = 30
DATASET_DIR = "dataset"


def capture_faces(person_name):
    save_dir = os.path.join(DATASET_DIR, person_name)
    os.makedirs(save_dir, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: could not access the webcam.")
        return

    print(f"Capturing {SAMPLES_TO_CAPTURE} face samples for '{person_name}'.")
    print("Look at the camera. Press 'q' to stop early.")

    count = 0
    while count < SAMPLES_TO_CAPTURE:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray)

        for (x, y, w, h) in faces:
            count += 1
            face_crop = gray[y:y + h, x:x + w]
            face_crop = cv2.resize(face_crop, (200, 200))
            filepath = os.path.join(save_dir, f"{count}.jpg")
            cv2.imwrite(filepath, face_crop)

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"Sample {count}/{SAMPLES_TO_CAPTURE}",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            break  # only capture one face per frame

        cv2.imshow("Capturing Faces - press q to stop", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. Saved {count} images to '{save_dir}'.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 capture_faces.py <person_name>")
        sys.exit(1)

    capture_faces(sys.argv[1])
