# Version 1.0 - adding tracking using SORT
# pre: register_known_faces_3.py : only detection and recognition


# Version 3.0 - RTMP Stream Face Recognition with Timestamped Output (Modified for recognition-based saving) with fps and threading and SORT tracking

import os
import cv2
import argparse
import numpy as np
from datetime import datetime
import time
from collections import deque
from sklearn.metrics.pairwise import cosine_similarity
# from insightface.app import FaceAnalysis
from camera import VideoStreamThread  # Import the threaded grabber
# from sort import Sort  # Import SORT tracker
from face_rec_dict_rec_thread import DictionaryThread  # Import the dictionary thread for saving frames
from ultralytics import YOLO
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ========== Argument Parsing ==========
parser = argparse.ArgumentParser(description="Face recognition on RTMP stream using InsightFace")
parser.add_argument("--rtmp", required=True, help="RTMP stream URL (e.g., rtmp://...)")
parser.add_argument("--save", action="store_true", help="Save snapshots with detections")
args = parser.parse_args()

RTMP_URL = args.rtmp
SAVE_FRAMES = args.save

# ========== CONFIG ==========
EMBEDDINGS_FOLDER = "embeddings"
OUTPUT_FOLDER = "output_results"
SIMILARITY_THRESHOLD = 0.4
FONT = cv2.FONT_HERSHEY_SIMPLEX
fps_buffer = deque(maxlen=30)

# ========== Output Directories ==========
if SAVE_FRAMES:
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_output_folder = os.path.join(OUTPUT_FOLDER, f"{run_timestamp}_stream_output")
    recognized_folder = os.path.join(base_output_folder, "recognized")
    unrecognized_folder = os.path.join(base_output_folder, "unrecognized")
    os.makedirs(recognized_folder, exist_ok=True)
    os.makedirs(unrecognized_folder, exist_ok=True)

# ========== Load Embeddings ==========
known_embeddings = []
known_names = []

for file in os.listdir(EMBEDDINGS_FOLDER):
    if file.endswith(".npy"):
        name = os.path.splitext(file)[0]
        emb = np.load(os.path.join(EMBEDDINGS_FOLDER, file))
        emb = emb / np.linalg.norm(emb)
        known_embeddings.append(emb)
        known_names.append(name)

embedding_matrix = np.vstack(known_embeddings)

# ========== Init Face Detector ==========
# face_app = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
# face_app.prepare(ctx_id=0)
yolo = YOLO('yolov8n_person.engine')  # Load YOLOv8 model for person detection

# ========== Init Tracker ==========
# tracker = Sort(max_age=3, min_hits=2, iou_threshold=0.3)

# ========== Initialize Dictionary Thread =========
dict_thread = DictionaryThread(SAVE_FRAMES=SAVE_FRAMES , 
                                recognized_folder=recognized_folder,
                                unrecognized_folder=unrecognized_folder, 
                                known_embeddings=known_embeddings, 
                                known_names=known_names,
                                similarity_threshold=SIMILARITY_THRESHOLD) 
# ========== Start Video Stream ==========
cap = VideoStreamThread(RTMP_URL)
print(f"[INFO] Streaming from: {RTMP_URL} (press 'q' to quit)")
frame_id = 0
# ========== Main Loop ==========
t = time.time()
while True:
    start_time = time.time()
    ret, frame = cap.read()
    if not ret or frame is None:
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue
    result = yolo.track(frame,device="cuda", persist=True , verbose= False,tracker ="botsort_custom.yaml" )[0]
    # results = yolo.track(frame,device="cuda", persist=True , verbose= False)[0]
        # Get the boxes and track IDs
    if result.boxes and result.boxes.is_track:
        boxes = result.boxes.xyxy.cpu()
        track_ids = result.boxes.id.int().cpu().tolist()
        scores = result.boxes.conf.cpu().tolist()
        # k = len(result.boxes.xyxy.cpu())
        # labels = result.boxes.cls.int().cpu().tolist()
        # for label in labels:
        #     if label != 0:
        #         k-=1    

        # # print(result)
        # Plot the tracks
        for box, track_id,score in zip(boxes, track_ids , scores):
            x1, y1, x2, y2 = map(int, box.tolist())
            y= int(y1 + y2 / 2)
            frame2 = frame[y1:(y1+x2-x1+1) ,  x1 :x2 ].copy()  # Crop the face region
            # cv2.imshow(f"Face ID: {track_id}", frame2)  # Show the cropped face region
            # Draw the tracking lines
            # print(f"Track ID: {track_id}, Score: {score:.2f}")
            dict_thread._update(
            track_id=track_id,
            cframe=frame2.copy(),
            frame=frame.copy(),
            y=y,
            max_sim=score# # Visualize the result on the frame
            )
        frame = result.plot()  
    elapsed_time2 = float(0.1) - time.time() + start_time
    # print(f'{elapsed_time2}')
    if elapsed_time2 > 0.00:
        time.sleep(elapsed_time2)

    # if t +20 < time.time():
    #     time.sleep(1)
    #     t = time.time()
    #     print("[INFO] External Sleep:")

        
    # FPS Calculation
    elapsed_time = time.time() - start_time
    fps_buffer.append(1 / elapsed_time if elapsed_time > 0 else 0)
    smoothed_fps = sum(fps_buffer) / len(fps_buffer)
    fps_ = 1/elapsed_time
    cv2.putText(frame, f"FPS: {fps_:.2f}", (10, 30), FONT, 0.8, (0, 255, 255), 2)
    cv2.putText(frame, f"Smoothed FPS: {smoothed_fps:.2f}", (10, 60), FONT, 0.8, (0, 255, 255), 2)
    # Show Frame
    cv2.imshow("RTMP Face Recognition", frame)
    # # Save frame if enabled
    # if SAVE_FRAMES and faces:
    #     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    #     filename = f"frame_{timestamp}.jpg"
    #     folder = recognized_folder if recognized_anyone else unrecognized_folder
    #     cv2.imwrite(os.path.join(folder, filename), frame)
    #     print(f"[INFO] Saved frame to {os.path.join(folder, filename)}")

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.stop()
cv2.destroyAllWindows()
# dict_thread.stop()  # Stop the dictionary thread gracefully
print("[INFO] Stream ended and resources released.")
