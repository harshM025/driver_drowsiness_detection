## Driver Drowsiness Detection System

Detects driver drowsiness in real-time using a webcam.
Built with MobileNetV2 (transfer learning), OpenCV, and TensorFlow.

### How it works
- Detects face using Haar Cascade
- Classifies eyes as Open/Closed using a trained CNN
- Triggers an audio alert if eyes stay closed for more than 4 seconds

### Files
- `drowsiness_project.ipynb` - Main notebook
- `train.py` - Model training script
- `app.py` - Real-time detection script
