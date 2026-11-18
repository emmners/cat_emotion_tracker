import numpy as np
import os
import cv2
import torch 
import torch.nn as nn

MODEL_PATH = 'resnet18_fer2013.pth'
IMAGE_PATH = 'dataset'

COLORS = {  # BGR
    "angry": (0, 0, 255), "disgust": (0, 128, 0), "fear": (128, 0, 128),
    "happy": (0, 220, 255), "neutral": (200, 200, 200),
    "sad": (255, 100, 0), "surprise": (0, 165, 255),
}

# --- MODEL 

# --- FACE DETECTOR

# --- WEBCAM
def main():
    cap = cv2.VideoCapture(0)  # change index if you have multiple cameras
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    history = {}            
    frame_count = 0
    last_faces = []
   
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        cv2.imshow("Emotion Tracker (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()