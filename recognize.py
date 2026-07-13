import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model

# ---------------- CONFIG ----------------
CONFIDENCE_THRESHOLD = 75
MARGIN_THRESHOLD = 25
IMG_SIZE = 100
MODEL_PATH = "model/face_recognition_model.h5"
DATASET_PATH = "dataset"
# ----------------------------------------

# Load model
model = load_model(MODEL_PATH)

# Load labels safely (ONLY directories)
labels = sorted([
    d for d in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, d))
])

# Face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
        face = face / 255.0
        face = face.reshape(1, IMG_SIZE, IMG_SIZE, 1)

        probs = model.predict(face, verbose=0)[0]
        top1 = np.max(probs) * 100
        label_index = np.argmax(probs)
        predicted_label = labels[label_index]

        if len(probs) > 1:
            top2 = np.sort(probs)[-2] * 100
            margin = top1 - top2
        else:
            margin = top1

        # FINAL UNKNOWN LOGIC
        if top1 < CONFIDENCE_THRESHOLD:
            final_label = "Unknown"
        elif len(probs) > 1 and margin < MARGIN_THRESHOLD:
            final_label = "Unknown"
        else:
            final_label = predicted_label

        color = (0, 255, 0) if final_label != "Unknown" else (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(
            frame,
            f"{final_label} ({int(top1)}%)",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
