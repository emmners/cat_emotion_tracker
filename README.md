# Live Cat Emotion Tracker
A real-time emotion recognition app that uses built-in webcams to detect human emotions and return random cat images based on the mood.

Emotion recognition model trained on [FER-2013 Kaggle Dataset](https://www.kaggle.com/datasets/msambare/fer2013)

## Requirements
* OpenCV (4.8)
* Pillow
* torch and torchvision 

## Executing Program
1. Clone the repo  
`git clone <https://github.com/emmners/cat_emotion_tracker>`
2. Navigate to repository folder  
`cd <cat_emotion_tracker>`
3. Install requirements located in requirements.txt  
`pip install -r requirements.txt`
4. Run webcam.py in terminal  
`python webcam.py`
5. Press 'q' to quit program

## Files
| File | Description |
| :---- | :---- |
| dataset | Folder containing images sorted by emotion: ex. <angry/angry_1.jpg> |
| class_names.json | JSON file with emotion classes |
| DS340_Project.ipynb | Jupyter notebook to train model |
| requirements.txt | File with list of requirements for reproducibility |
| resnet18_fer2013.pth | Trained model with weights from DS340_Project.ipynb code |
| webcam.py | Code containing webcam and cat picture features |


## Authors
Emma Jee [@emmners]  
Arsheya Jaishiva [@ArsheyaJai]

### Sources
- Claude was used to help debug issues with webcam.py
