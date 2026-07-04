"""
Face Recognizer Training Script
CodSoft AI Internship - Task 5

Trains an LBPH (Local Binary Patterns Histograms) face recognizer
on the images collected by capture_faces.py, then saves the trained
model to disk for use in recognize_faces.py.

LBPH works by dividing each face image into small regions, computing
a texture histogram for each region, and comparing histograms between
faces. It's lightweight, doesn't need a GPU, and works well with
small datasets — a good fit for a from-scratch internship project.

Usage:
    python3 train_recognizer.py
"""

import cv2
import os
import numpy as np

DATASET_DIR = "dataset"
MODEL_PATH = "face_model.yml"
LABELS_PATH = "labels.txt"


def load_training_data():
    faces = []
    labels = []
    label_names = []

    if not os.path.isdir(DATASET_DIR):
        raise FileNotFoundError(
            f"No '{DATASET_DIR}' folder found. Run capture_faces.py first."
        )

    people = sorted(os.listdir(DATASET_DIR))
    for label_id, person_name in enumerate(people):
        person_dir = os.path.join(DATASET_DIR, person_name)
        if not os.path.isdir(person_dir):
            continue

        label_names.append(person_name)
        for filename in os.listdir(person_dir):
            filepath = os.path.join(person_dir, filename)
            img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            faces.append(img)
            labels.append(label_id)

    return faces, np.array(labels), label_names


def train():
    faces, labels, label_names = load_training_data()

    if len(faces) == 0:
        print("No training images found. Run capture_faces.py first.")
        return

    print(f"Training on {len(faces)} images across {len(label_names)} people: {label_names}")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, labels)
    recognizer.save(MODEL_PATH)

    with open(LABELS_PATH, "w") as f:
        for name in label_names:
            f.write(name + "\n")

    print(f"Training complete. Model saved to '{MODEL_PATH}', labels saved to '{LABELS_PATH}'.")


if __name__ == "__main__":
    train()
