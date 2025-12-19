import cv2
from ultralytics import YOLO
from collections import deque

# 1. Load your fine-tuned model
model = YOLO('runs/detect/yolo11_ball_only3/weights/best.pt')

# 2. Camera Setup (Index 0 as per saved instructions)
cap = cv2.VideoCapture(0)

# 3. Smoothing Parameters
# We store the last 5 frames. If the ball is in ANY of them, we say "SEES BALL"
buffer_size = 5
detection_buffer = deque(maxlen=buffer_size)

print("Arbiter active. Top bar indicates ball presence.")

while True:
    ret, frame = cap.read()
    if not ret: break

    # Run inference (Optimized for Mac MPS)
    results = model(frame, device='mps', conf=0.3, verbose=False)

    # Check if ball detected in THIS frame
    has_ball = len(results[0].boxes) > 0
    detection_buffer.append(has_ball)

    # Logic: If at least ONE frame in the last 5 had a ball, keep it Green
    if any(detection_buffer):
        status_text = "BALL DETECTED"
        bg_color = (0, 200, 0) # Neon Green
    else:
        status_text = "NO BALL"
        bg_color = (0, 0, 200) # Warning Red

    # UI Rendering: Full-width top bar
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 70), bg_color, -1)
    cv2.putText(frame, status_text, (30, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 4)

    cv2.imshow('Neon Pong Arbiter', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()