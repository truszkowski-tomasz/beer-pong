import cv2
from ultralytics import YOLO
from collections import deque

# 1. Load your fine-tuned model
# Ensure this path is correct after your training
model = YOLO('runs/detect/yolo11_ball_only/weights/best.pt')

# 2. Camera Setup (Index 0 as per instructions)
cap = cv2.VideoCapture(1)

# 3. Smoothing Parameters
buffer_size = 5
detection_buffer = deque(maxlen=buffer_size)

print("Arbiter active. Drawing detections and status bar...")

while True:
    ret, frame = cap.read()
    if not ret: break

    # Run inference (Using MPS for Mac GPU)
    results = model(frame, device='mps', conf=0.3, verbose=False)

    # Check if ball detected in THIS frame
    boxes = results[0].boxes
    has_ball = len(boxes) > 0
    detection_buffer.append(has_ball)

    # --- NEW: Draw Bounding Box and Confidence ---
    if has_ball:
        for box in boxes:
            # Get coordinates (x1, y1, x2, y2)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            # Get confidence score
            confidence = box.conf[0].item()
            
            # Draw the rectangle (Neon Green)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label background
            label = f"Ball: {confidence:.2f}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(frame, (x1, y1 - 20), (x1 + w, y1), (0, 255, 0), -1)
            
            # Put text
            cv2.putText(frame, label, (x1, y1 - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

    # --- Logic for Top Bar ---
    if any(detection_buffer):
        status_text = "BALL DETECTED"
        bg_color = (0, 200, 0) # Green
    else:
        status_text = "NO BALL"
        bg_color = (0, 0, 200) # Red

    # UI Rendering: Full-width top bar
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 70), bg_color, -1)
    cv2.putText(frame, status_text, (30, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 4)

    cv2.imshow('Neon Pong Arbiter', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()