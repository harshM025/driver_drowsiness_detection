import cv2
import numpy as np
import tensorflow as tf
import time
import winsound

# ------------------ LOAD ------------------
model = tf.keras.models.load_model("drowsiness_model.h5")
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml") 

# ------------------ BUFFERS ------------------
pred_buffer, state_buffer = [], []
BUFFER_SIZE = 7
STATE_BUFFER_SIZE = 7

closed_start = None
prev_time = 0

alert_on = False

# ------------------ PREDICTION ------------------
def predict_frame(frame):
    global pred_buffer

    # Face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) > 0:
        x, y, w, h = faces[0]
        face = frame[y:y+h, x:x+w]
    else:
        face = frame

    # Eye region
    h, w = face.shape[:2]
    eye_region = face[0:int(0.5*h), :]

    # Preprocess
    img = cv2.resize(eye_region, (224,224)) / 255.0
    img = np.expand_dims(img, axis=0)

    # Prediction
    pred = model.predict(img, verbose=0)[0][0]

    # Smooth prediction
    pred_buffer.append(pred)
    if len(pred_buffer) > BUFFER_SIZE:
        pred_buffer.pop(0)

    avg_pred = sum(pred_buffer) / len(pred_buffer)

    # Threshold
    if avg_pred < 0.3:
        return "Closed", avg_pred
    elif avg_pred > 0.6:
        return "Open", avg_pred
    else:
        return "Uncertain", avg_pred


# ------------------ DROWSINESS ------------------
def check_drowsiness(state):
    global closed_start

    if state == "Closed":
        if closed_start is None:
            closed_start = time.time()

        duration = time.time() - closed_start

        if duration > 4:
            winsound.Beep(1000, 80)
            return "DROWSY ALERT"
        else:
            return f"Closed {duration:.1f}s"

    else:
        closed_start = None
        return "Active"


# ------------------ MAIN ------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Prediction
    state, conf = predict_frame(frame)

    # Smooth state
    if state != "Uncertain":
        state_buffer.append(state)

    if len(state_buffer) > STATE_BUFFER_SIZE:
        state_buffer.pop(0)

    # If buffer empty, fallback
    if len(state_buffer) == 0:
        final_state = "Uncertain"
    else:
        final_state = max(set(state_buffer), key=state_buffer.count)

    # Drowsiness
    status = check_drowsiness(final_state)

    # FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time + 1e-5)
    prev_time = curr_time

    # UI color
    color = (0,255,0) if final_state == "Open" else (0,0,255) if final_state == "Closed" else (0,255,255)

    # Display
    cv2.putText(frame, f"State: {final_state}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.putText(frame, f"Confidence: {conf:.2f}", (20,80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.putText(frame, status, (20,120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    cv2.putText(frame, f"FPS: {int(fps)}", (20,160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.imshow("Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()