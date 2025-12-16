import cv2
import os
import time

# --- CONFIGURATION ---
OUTPUT_FOLDER = 'data'
TARGET_IMAGES = 100
INTERVAL = 0.5
CAMERA_INDEX = 0  # Your camera index
CUP_NR = 0
label = "no_ball" if CUP_NR == 0 else f"cup_{CUP_NR}"

# Here are cup labels, if the ball is in cup it's index is included in file name
# if there is no ball, files start with "no_ball".
#    [6]
#   [4] [5]
#  [1] [2] [3]

# Create folder
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)

# Initialize Camera
cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print(f"Error: Could not open camera {CAMERA_INDEX}.")
    exit()

print("Camera ready.")
print("Press 'ENTER' to start recording.")
print("Press 'q' to quit.")

# --- STEP 1: WAITING LOOP ---
collecting = False
while True:
    ret, frame = cap.read()
    if not ret: break
    
    # Visual cue that we are waiting
    cv2.putText(frame, "READY: Press ENTER to Start", (30, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    
    cv2.imshow('Data Collector', frame)
    
    key = cv2.waitKey(1) & 0xFF
    
    # ASCII 13 is the Enter key
    if key == 13: 
        collecting = True
        print("Starting collection sequence...")
        break
    # ASCII 113 is 'q'
    elif key == ord('q'):
        print("Quitting...")
        cap.release()
        cv2.destroyAllWindows()
        exit()

# --- STEP 2: CAPTURE LOOP ---
num_of_files = sum(f.startswith(label) for f in os.listdir("data") if os.path.isfile(os.path.join("data", f)))

count = 0 + num_of_files
last_save_time = time.time()

while collecting:
    ret, frame = cap.read()
    if not ret: break

    current_time = time.time()
    
    # Save image logic
    if current_time - last_save_time >= INTERVAL:
        img_name = os.path.join(OUTPUT_FOLDER, f"{label}_{count}.jpg")
        cv2.imwrite(img_name, frame)
        print(f"[{count+1}/{TARGET_IMAGES}] Saved {img_name}")
        
        count += 1
        last_save_time = current_time
        
        # Flash effect on frame
        cv2.putText(frame, "REC", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                    1, (0, 0, 255), 3)
        cv2.circle(frame, (20, 40), 10, (0, 0, 255), -1)

    # Show recording status
    cv2.imshow('Data Collector', frame)

    if count >= (TARGET_IMAGES + num_of_files):
        print("Collection complete!")
        break
        
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Stopped by user.")
        break

cap.release()
cv2.destroyAllWindows()