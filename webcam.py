import numpy as np
import os
import cv2 
import torch 
import torch.nn as nn
import json
from torchvision import models, transforms
from PIL import Image
from collections import deque
import random

#settings
MODEL_PATH = 'resnet18_fer2013.pth'
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_PATH = os.path.join(BASE_DIR, 'dataset')
CLASS_PATH = 'class_names.json'
LAST_N_FRAMES = 8 #n last frames used to predict class
PROCESSING_INTERVAL = 1 #increase for bigger frame intervals for detection if lagging
IMAGE_SIZE = 150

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

model = models.resnet18(weights = None)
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

def load_emotion_image(label):
    folder = os.path.join(IMAGE_PATH, label)
    if not os.path.isdir(folder):
        print(f'folder not found: {folder}')
        return None

    files = [f for f in os.listdir(folder)
             if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not files:
        print(f'no images found in {folder}')
        return None

    img = cv2.imread(os.path.join(folder, random.choice(files)))
    if img is None:
        return None
    return cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        

def overlay_image(frame, img, x, y):
    h,w = img.shape[:2]
    if x < 0 or y < 0 or x + w > frame.shape[1] or y + h > frame.shape[0]:
        return  
    frame[y:y + h, x:x + w] = img
        
# --- WEBCAM
def main():
    cap = cv2.VideoCapture(0)  # change index if you have multiple cameras
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    history = {}            
    frame_count = 0
    last_faces = []
    current_image = None
    current_label = None
   
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        h_frame, w_frame = frame.shape[:2]
        frame_count += 1

        if frame_count % PROCESSING_INTERVAL == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
            faces = sorted(faces, key=lambda b: b[0])

            results = []
            for i, (x,y,w,h) in enumerate(faces):
                x1, y1, x2, y2 = pad_box(x,y,w,h, w_frame, h_frame)
                face = frame[y1:y2, x1:x2]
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

        for x1, y1, x2, y2, label, conf, avg in last_faces: #draw rectangle around detected face frame, show predicted emotion + confidence level
            color = COLORS.get(label, (255,255,255))
            cv2.rectangle(frame, (x1,y1),(x2,y2), color)
            cv2.putText(frame, f'{label} {conf * 100:.0f}%', (x1, max(20,y1-8)), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 1)
        if last_faces:
            top_label = last_faces[0][4]
            if top_label != current_label:
                current_label = top_label
                current_image = load_emotion_image(top_label)
        else:
            current_label, current_image = None, None

        if current_image is not None:
            overlay_image(frame, current_image, w_frame - IMAGE_SIZE - 10, 40)
        elif current_label is not None:
            cv2.putText(frame, f'no image for {current_label}', (10, h_frame - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
### Return cat image
        
        cv2.imshow("Emotion Tracker (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()