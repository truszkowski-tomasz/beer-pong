import cv2
from ultralytics import YOLO
import numpy as np
from collections import deque
import time
import ctypes
import platform
import threading

# Try to import pygame for sound, fallback to system beep if not available
try:
    import pygame
    pygame.mixer.init()
    SOUND_AVAILABLE = True
except ImportError:
    SOUND_AVAILABLE = False
    print("Warning: pygame not available. Using system beep for sound.")

# ================= CONFIGURATION =================
CUP_CAMERA_1 = 0  # First cup camera for ball detection
CUP_CAMERA_2 = 1  # Second cup camera for ball detection
PLAYER_CAMERA = 2  # Player camera

BUFFER_SECONDS = 10  # Buffer size for recording (circular buffer)
PRE_DETECTION_FRAMES = 65  # Number of frames before detection to show in replay
POST_DETECTION_FRAMES = 15  # Number of frames after detection to show in replay
DETECTION_DELAY = 2  # Seconds to wait after detection before playback
COOLDOWN_DURATION = 15  # Seconds to wait after playback before resuming detection
DETECTION_FRAMES = 5  # Number of frames to average for ball detection

# Sound file path (change this to your sound file)
SOUND_FILE = "CROWD CHEER SOUND EFFECT.mp3"  # Update this path to your sound file
# =================================================

# Load YOLO model
model = YOLO('runs/detect/yolo11_ball_only/weights/best.pt')

def get_screen_resolution():
    """Get screen resolution, cross-platform."""
    if platform.system() == 'Windows':
        user32 = ctypes.windll.user32
        return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    else:
        try:
            import tkinter as tk
            root = tk.Tk()
            width = root.winfo_screenwidth()
            height = root.winfo_screenheight()
            root.destroy()
            return width, height
        except:
            return 1920, 1080

def letterbox(frame, target_w, target_h):
    """Aspect-ratio safe resize"""
    h, w = frame.shape[:2]
    scale = min(target_w / w, target_h / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(frame, (nw, nh))

    top = (target_h - nh) // 2
    bottom = target_h - nh - top
    left = (target_w - nw) // 2
    right = target_w - nw - left

    return cv2.copyMakeBorder(
        resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )

def score_sound():
    """Play score sound when ball is detected"""
    def play_sound():
        if SOUND_AVAILABLE:
            try:
                # Try to load and play the sound file
                sound = pygame.mixer.Sound(SOUND_FILE)
                sound.play()
            except (pygame.error, FileNotFoundError):
                # Fallback to system beep if file not found
                try:
                    import sys
                    if sys.platform == "win32":
                        import winsound
                        winsound.Beep(1000, 500)  # 1000 Hz for 500ms
                    else:
                        print("\a")  # ASCII bell
                except:
                    pass
        else:
            # Fallback to system beep
            try:
                import sys
                if sys.platform == "win32":
                    import winsound
                    winsound.Beep(1000, 500)
                else:
                    print("\a")  # ASCII bell
            except:
                pass
    
    # Play sound in a separate thread to avoid blocking
    thread = threading.Thread(target=play_sound)
    thread.daemon = True
    thread.start()

def process_frame(frame, camera_label):
    """Process a single frame and return frame with detections and confidence"""
    # Run inference (Using MPS for Mac GPU)
    results = model(frame, device='mps', conf=0.3, verbose=False)
    
    # Get detections
    boxes = results[0].boxes
    confidences = []
    
    # Draw bounding boxes and collect confidences
    if len(boxes) > 0:
        for box in boxes:
            # Get coordinates (x1, y1, x2, y2)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            # Get confidence score
            confidence = box.conf[0].item()
            confidences.append(confidence)
            
            # Draw the rectangle (Neon Green)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label background
            label = f"Ball: {confidence:.2f}"
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(frame, (x1, y1 - 20), (x1 + w, y1), (0, 255, 0), -1)
            
            # Put text
            cv2.putText(frame, label, (x1, y1 - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    
    # Add camera label at the top center of the frame
    h, w = frame.shape[:2]
    (text_w, text_h), baseline = cv2.getTextSize(camera_label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    text_x = (w - text_w) // 2
    text_y = 35
    
    # Draw semi-transparent background rectangle
    padding = 10
    cv2.rectangle(frame, (text_x - padding, text_y - text_h - padding), 
                  (text_x + text_w + padding, text_y + baseline + padding), 
                  (0, 0, 0), -1)
    cv2.rectangle(frame, (text_x - padding, text_y - text_h - padding), 
                  (text_x + text_w + padding, text_y + baseline + padding), 
                  (255, 255, 255), 2)
    
    # Draw text with outline for better visibility
    cv2.putText(frame, camera_label, (text_x, text_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)  # Black outline
    cv2.putText(frame, camera_label, (text_x, text_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)  # White text
    
    # Return max confidence (or 0 if no detections)
    max_confidence = max(confidences) if confidences else 0.0
    return frame, max_confidence

# ================= INITIALIZATION =================
# Get screen resolution
SCREEN_W, SCREEN_H = get_screen_resolution()

# Open all cameras
cap_cup1 = cv2.VideoCapture(CUP_CAMERA_1)
cap_cup2 = cv2.VideoCapture(CUP_CAMERA_2)
cap_player = cv2.VideoCapture(PLAYER_CAMERA)

# Check if cameras opened successfully
if not cap_cup1.isOpened():
    print(f"Error: Could not open camera {CUP_CAMERA_1}")
    exit(1)
if not cap_cup2.isOpened():
    print(f"Error: Could not open camera {CUP_CAMERA_2}")
    exit(1)
if not cap_player.isOpened():
    print(f"Error: Could not open camera {PLAYER_CAMERA}")
    exit(1)

print("All cameras initialized. Starting ball detection and recording...")

# FPS fallback
fps_cup1 = cap_cup1.get(cv2.CAP_PROP_FPS)
fps_cup2 = cap_cup2.get(cv2.CAP_PROP_FPS)
fps_player = cap_player.get(cv2.CAP_PROP_FPS)
fps_cup1 = fps_cup1 if fps_cup1 > 0 else 30
fps_cup2 = fps_cup2 if fps_cup2 > 0 else 30
fps_player = fps_player if fps_player > 0 else 30
fps = min(fps_cup1, fps_cup2, fps_player)

# Circular buffers for all cameras (always recording)
buffer_size = int(fps * BUFFER_SECONDS)
buffer_cup1 = deque(maxlen=buffer_size)
buffer_cup2 = deque(maxlen=buffer_size)
buffer_player = deque(maxlen=buffer_size)

# Ball detection buffer (for multi-frame averaging)
frame_buffer = deque(maxlen=DETECTION_FRAMES)

# State management
STATE_DETECTING = "detecting"
STATE_WAITING_FOR_PLAYBACK = "waiting_for_playback"
STATE_PLAYBACK = "playback"
STATE_COOLDOWN = "cooldown"

current_state = STATE_DETECTING
ball_detected_time = None
cooldown_start_time = None

# Pre-detection buffer snapshot (captured at detection moment, contains last N frames)
pre_detection_buffer_cup1 = []
pre_detection_buffer_cup2 = []
pre_detection_buffer_player = []

# Post-detection buffer (captured after detection, contains next N frames)
post_detection_buffer_cup1 = []
post_detection_buffer_cup2 = []
post_detection_buffer_player = []
post_detection_frame_count = 0
capturing_post_detection = False

# Replay buffers
replay_buffer_cup1 = []
replay_buffer_cup2 = []
replay_buffer_player = []
replay_index = 0
replaying = False

# Window setup
WINDOW_NAME = "Ball Detection & Playback"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

# ================= MAIN LOOP =================
try:
    while True:
        # Always read from all cameras
        ret_cup1, frame_cup1 = cap_cup1.read()
        ret_cup2, frame_cup2 = cap_cup2.read()
        ret_player, frame_player = cap_player.read()

        if not ret_cup1 or not ret_cup2 or not ret_player:
            print("Error: Could not read frames from cameras")
            break

        # Always record to buffers
        buffer_cup1.append(frame_cup1.copy())
        buffer_cup2.append(frame_cup2.copy())
        buffer_player.append(frame_player.copy())
        
        # Capture post-detection frames if we're in that mode
        if capturing_post_detection:
            post_detection_buffer_cup1.append(frame_cup1.copy())
            post_detection_buffer_cup2.append(frame_cup2.copy())
            post_detection_buffer_player.append(frame_player.copy())
            post_detection_frame_count += 1
            
            if post_detection_frame_count >= POST_DETECTION_FRAMES:
                capturing_post_detection = False
                print(f"Captured {post_detection_frame_count} frames after detection.")

        current_time = time.time()

        # ========== STATE MACHINE ==========
        if current_state == STATE_DETECTING:
            # Process frames for ball detection
            frame_cup1_processed, conf1 = process_frame(frame_cup1.copy(), "Cup Camera 1")
            frame_cup2_processed, conf2 = process_frame(frame_cup2.copy(), "Cup Camera 2")

            # Add current frame confidences to buffer
            frame_buffer.append((conf1, conf2))

            # Calculate average confidence across last N frames
            if len(frame_buffer) >= DETECTION_FRAMES:
                all_conf1 = [f[0] for f in frame_buffer]
                all_conf2 = [f[1] for f in frame_buffer]

                avg_conf1 = sum(all_conf1) / len(all_conf1)
                avg_conf2 = sum(all_conf2) / len(all_conf2)
                avg_confidence = (avg_conf1 + avg_conf2) / 2.0

                max_conf1 = max(all_conf1)
                max_conf2 = max(all_conf2)
                ball_detected = (avg_confidence > 0.70) or (max_conf1 > 0.90) or (max_conf2 > 0.90)
            else:
                avg_confidence = (conf1 + conf2) / 2.0
                ball_detected = (avg_confidence > 0.75) or (conf1 > 0.90) or (conf2 > 0.90)

            # If ball detected, transition to waiting state
            if ball_detected and not replaying and len(buffer_cup1) > 0:
                score_sound()  # Play score sound immediately
                ball_detected_time = current_time
                
                # Capture PRE_DETECTION_FRAMES frames from the buffer at detection moment
                # (exclude the current frame that just triggered detection)
                if len(buffer_cup1) >= PRE_DETECTION_FRAMES:
                    # Take the most recent PRE_DETECTION_FRAMES (excluding current frame)
                    pre_detection_buffer_cup1 = list(buffer_cup1)[-PRE_DETECTION_FRAMES:-1]
                    pre_detection_buffer_cup2 = list(buffer_cup2)[-PRE_DETECTION_FRAMES:-1]
                    pre_detection_buffer_player = list(buffer_player)[-PRE_DETECTION_FRAMES:-1]
                else:
                    # Buffer not full enough, take what we have (excluding current frame)
                    available_frames = len(buffer_cup1) - 1
                    pre_detection_buffer_cup1 = list(buffer_cup1)[-available_frames:-1] if available_frames > 0 else []
                    pre_detection_buffer_cup2 = list(buffer_cup2)[-available_frames:-1] if available_frames > 0 else []
                    pre_detection_buffer_player = list(buffer_player)[-available_frames:-1] if available_frames > 0 else []
                
                # Start capturing post-detection frames
                post_detection_buffer_cup1 = []
                post_detection_buffer_cup2 = []
                post_detection_buffer_player = []
                post_detection_frame_count = 0
                capturing_post_detection = True
                
                current_state = STATE_WAITING_FOR_PLAYBACK
                print(f"Ball detected! Captured {len(pre_detection_buffer_cup1)} frames before detection. Capturing {POST_DETECTION_FRAMES} frames after detection...")

            # Display detection view
            height = max(frame_cup1_processed.shape[0], frame_cup2_processed.shape[0])
            width1 = int(frame_cup1_processed.shape[1] * height / frame_cup1_processed.shape[0])
            width2 = int(frame_cup2_processed.shape[1] * height / frame_cup2_processed.shape[0])

            frame1_resized = cv2.resize(frame_cup1_processed, (width1, height))
            frame2_resized = cv2.resize(frame_cup2_processed, (width2, height))
            combined_frame = np.hstack([frame1_resized, frame2_resized])

            # Status display
            if ball_detected:
                status_text = "BALL DETECTED"
                text_color = (0, 255, 0)
                bg_color = (0, 200, 0)
            else:
                status_text = "NO BALL"
                text_color = (0, 0, 255)
                bg_color = (0, 0, 200)

            h, w = combined_frame.shape[:2]
            font_scale = 2.5
            thickness = 5
            (text_w, text_h), baseline = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            text_x = (w - text_w) // 2
            text_y = text_h + 50

            padding = 30
            overlay = combined_frame.copy()
            cv2.rectangle(overlay, (text_x - padding, text_y - text_h - padding),
                          (text_x + text_w + padding, text_y + baseline + padding),
                          bg_color, -1)
            combined_frame = cv2.addWeighted(overlay, 0.7, combined_frame, 0.3, 0)
            cv2.rectangle(combined_frame, (text_x - padding, text_y - text_h - padding),
                          (text_x + text_w + padding, text_y + baseline + padding),
                          text_color, 4)
            cv2.putText(combined_frame, status_text, (text_x, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness + 2)
            cv2.putText(combined_frame, status_text, (text_x, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, thickness)

            conf_text = f"Cup1: {conf1:.2f} | Cup2: {conf2:.2f} | Avg: {avg_confidence:.2f}"
            (conf_w, conf_h), _ = cv2.getTextSize(conf_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            conf_x = (w - conf_w) // 2
            conf_y = h - 20
            cv2.putText(combined_frame, conf_text, (conf_x, conf_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow(WINDOW_NAME, combined_frame)

        elif current_state == STATE_WAITING_FOR_PLAYBACK:
            # Wait for DETECTION_DELAY seconds AND until we've captured post-detection frames
            elapsed = current_time - ball_detected_time
            remaining = DETECTION_DELAY - elapsed

            if remaining <= 0 and not capturing_post_detection:
                # Combine pre-detection and post-detection buffers
                replay_buffer_cup1 = pre_detection_buffer_cup1 + post_detection_buffer_cup1
                replay_buffer_cup2 = pre_detection_buffer_cup2 + post_detection_buffer_cup2
                replay_buffer_player = pre_detection_buffer_player + post_detection_buffer_player
                replay_index = 0
                replaying = True
                current_state = STATE_PLAYBACK
                total_frames = len(replay_buffer_cup1)
                print(f"Starting replay of {total_frames} frames ({len(pre_detection_buffer_cup1)} before + {len(post_detection_buffer_cup1)} after detection)...")
            else:
                # Show countdown on detection view
                frame_cup1_processed, _ = process_frame(frame_cup1.copy(), "Cup Camera 1")
                frame_cup2_processed, _ = process_frame(frame_cup2.copy(), "Cup Camera 2")

                height = max(frame_cup1_processed.shape[0], frame_cup2_processed.shape[0])
                width1 = int(frame_cup1_processed.shape[1] * height / frame_cup1_processed.shape[0])
                width2 = int(frame_cup2_processed.shape[1] * height / frame_cup2_processed.shape[0])

                frame1_resized = cv2.resize(frame_cup1_processed, (width1, height))
                frame2_resized = cv2.resize(frame_cup2_processed, (width2, height))
                combined_frame = np.hstack([frame1_resized, frame2_resized])

                # Show countdown and capture status
                if capturing_post_detection:
                    # countdown_text = f"Capturing frames: {post_detection_frame_count}/{POST_DETECTION_FRAMES}"
                    countdown_text = f"Playback starting in {remaining:.1f}s"
                else:
                    countdown_text = f"Playback starting in {remaining:.1f}s"
                h, w = combined_frame.shape[:2]
                font_scale = 2.0
                thickness = 4
                (text_w, text_h), baseline = cv2.getTextSize(countdown_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
                text_x = (w - text_w) // 2
                text_y = h // 2

                cv2.rectangle(combined_frame, (text_x - 20, text_y - text_h - 20),
                              (text_x + text_w + 20, text_y + baseline + 20),
                              (0, 0, 0), -1)
                cv2.putText(combined_frame, countdown_text, (text_x, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 0), thickness)

                cv2.imshow(WINDOW_NAME, combined_frame)

        elif current_state == STATE_PLAYBACK:
            # Playback mode
            if replay_index < len(replay_buffer_cup1):
                replay_frame_cup1 = replay_buffer_cup1[replay_index]
                replay_frame_cup2 = replay_buffer_cup2[replay_index]
                replay_frame_player = replay_buffer_player[replay_index]
                replay_index += 1
            else:
                # Playback finished
                replaying = False
                cooldown_start_time = current_time
                current_state = STATE_COOLDOWN
                print(f"Playback finished. Starting {COOLDOWN_DURATION} second cooldown...")
                continue
            
            # Display playback view
            player_display = letterbox(replay_frame_player, SCREEN_W, SCREEN_H)
            
            # Use cup camera 1 for overlay (or combine both cup cameras)
            # Make overlay 10% bigger
            overlay_width = int((SCREEN_W // 4) * 1.1)
            overlay_height = int(overlay_width * replay_frame_cup1.shape[0] / replay_frame_cup1.shape[1])
            max_overlay_height = int((SCREEN_H // 3) * 1.1)  # Also increase max height proportionally
            if overlay_height > max_overlay_height:
                overlay_height = max_overlay_height
                overlay_width = int(overlay_height * replay_frame_cup1.shape[1] / replay_frame_cup1.shape[0])
            
            # Ensure overlay doesn't exceed screen bounds (accounting for padding)
            padding = 20
            max_width = SCREEN_W - (2 * padding)
            max_height = SCREEN_H - (2 * padding)
            if overlay_width > max_width:
                overlay_width = max_width
                overlay_height = int(overlay_width * replay_frame_cup1.shape[0] / replay_frame_cup1.shape[1])
            if overlay_height > max_height:
                overlay_height = max_height
                overlay_width = int(overlay_height * replay_frame_cup1.shape[1] / replay_frame_cup1.shape[0])
            
            cup_overlay = cv2.resize(replay_frame_cup1, (overlay_width, overlay_height))
            
            y_start = SCREEN_H - overlay_height - padding
            y_end = SCREEN_H - padding
            x_start = SCREEN_W - overlay_width - padding
            x_end = SCREEN_W - padding
            
            combined = player_display.copy()
            combined[y_start:y_end, x_start:x_end] = cup_overlay
            cv2.rectangle(combined, (x_start - 2, y_start - 2), 
                         (x_end + 2, y_end + 2), (255, 255, 255), 3)
            
            cv2.imshow(WINDOW_NAME, combined)
            
            # Play at natural speed (based on FPS)
            frame_delay_ms = int(1000 / fps)  # Convert FPS to milliseconds per frame
            key = cv2.waitKey(frame_delay_ms) & 0xFF
            if key == ord('q'):
                break
            
        elif current_state == STATE_COOLDOWN:
            # Cooldown period - show detection view but don't trigger playback
            elapsed = current_time - cooldown_start_time
            remaining = COOLDOWN_DURATION - elapsed
            
            if remaining <= 0:
                # Clear frame buffer to start fresh detection
                frame_buffer.clear()
                current_state = STATE_DETECTING
                print("Cooldown finished. Resuming ball detection...")
                continue
            
            # Show cooldown on detection view
            # Still process frames and update buffer to keep it fresh, but don't use for detection
            frame_cup1_processed, conf1 = process_frame(frame_cup1.copy(), "Cup Camera 1")
            frame_cup2_processed, conf2 = process_frame(frame_cup2.copy(), "Cup Camera 2")
            
            # Update frame buffer during cooldown to keep it fresh for when we resume detection
            frame_buffer.append((conf1, conf2))
            
            height = max(frame_cup1_processed.shape[0], frame_cup2_processed.shape[0])
            width1 = int(frame_cup1_processed.shape[1] * height / frame_cup1_processed.shape[0])
            width2 = int(frame_cup2_processed.shape[1] * height / frame_cup2_processed.shape[0])
            
            frame1_resized = cv2.resize(frame_cup1_processed, (width1, height))
            frame2_resized = cv2.resize(frame_cup2_processed, (width2, height))
            combined_frame = np.hstack([frame1_resized, frame2_resized])
            
            # Show cooldown message
            cooldown_text = f"Cooldown: {remaining:.1f}s"
            h, w = combined_frame.shape[:2]
            font_scale = 2.0
            thickness = 4
            (text_w, text_h), baseline = cv2.getTextSize(cooldown_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            text_x = (w - text_w) // 2
            text_y = h // 2
            
            cv2.rectangle(combined_frame, (text_x - 20, text_y - text_h - 20), 
                          (text_x + text_w + 20, text_y + baseline + 20), 
                          (0, 0, 0), -1)
            cv2.putText(combined_frame, cooldown_text, (text_x, text_y), 
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 165, 0), thickness)
            
            cv2.imshow(WINDOW_NAME, combined_frame)

        # Handle quit (playback handles its own timing, others use waitKey(1))
        if current_state != STATE_PLAYBACK:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

finally:
    # Cleanup
    cap_cup1.release()
    cap_cup2.release()
    cap_player.release()
    cv2.destroyAllWindows()
    print("Exiting...")

