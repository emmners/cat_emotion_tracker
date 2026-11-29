import numpy as np
import os
import cv2
import torch 
import torch.nn as nn
import json
from torchvision import models, transforms
from PIL import Image
from collections import deque

MODEL_PATH = 'resnet18_fer2013.pth'
IMAGE_PATH = 'dataset'
CLASS_PATH = 'class_names.json'
LAST_N_FRAMES = 8

COLORS = {  # BGR
    "angry": (0, 0, 255), "disgust": (0, 128, 0), "fear": (128, 0, 128),
    "happy": (0, 220, 255), "neutral": (200, 200, 200),
    "sad": (255, 100, 0), "surprise": (0, 165, 255),
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- MODEL 
if os.path.exists(CLASS_PATH):
    with open(CLASS_PATH) as f:
        class_names = json.load(f)

weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights = weights)
model.fc = nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(torch.load(MODEL_PATH, map_location = device))
model.to(device).eval()

preprocess = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# --- FACE DETECTOR
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)   

@torch.no_grad()
def predict_probs(rgb):
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    tensor = preprocess(Image.fromarray(rgb)).unsqueeze(0).to(device)
    return torch.softmax(model(tensor), dim=1)[0].cpu().numpy()

def pad_box(x, y, w, h, frame_w, frame_h, pad=0.15):
    dx, dy = int(w*pad), int(h*pad)
    x1, y1 = max(0, x - dx), max(0, y-dy)
    x2, y2 = min(frame_w, x+w+dx), min(frame_h, y+h+dy)
    return x1, y1, x2, y2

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

        h_frame, w_frame = frame.shape[:2]
        frame_count += 1

        processing_interval = 1 #change for more/less frames to count
        if frame_count % processing_interval == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
            faces = sorted(faces, key=lambda b: b[0])

        results = []
        for i, (x,y,w,h) in enumerate(faces):
            x1, y1, x2, y2 = pad_box(x,y,w,h, w_frame, h_frame)
            face = frame[y1:y2, x1:y2]
            if face.size == 0:
                continue

            probs = predict_probs(face)
            buf = history.setdefault(i, deque(maxlen=LAST_N_FRAMES))
            buf.append(probs)
            avg = np.mean(buf, axis = 0)
            idx = int(avg.argmax())
            results.append((x1, y1, x2, y2, class_names[idx], float(avg[idx]), avg))
        last_faces = results
        for k in list(history):
            if k >= len(faces):
                del history[k]
        for x1, y1, x2, y2, label, conf, avg in last_faces:
            #frame, color, text
            color = COLORS.get(label, (255,255,255))
            cv2.rectangle(frame, (x1,y1),(x2,y2), color)
            cv2.putText(frame, f'{label} {conf * 100:.0f}%', (x1, max(20,y1-8)), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 1)

        cv2.imshow("Emotion Tracker (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()