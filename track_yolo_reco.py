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
from insightface.app import FaceAnalysis
from camera import VideoStreamThread  # Import the threaded grabber
# from sort import Sort  # Import SORT tracker
from face_rec_dict import DictionaryThread  # Import the dictionary thread for saving frames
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
SIMILARITY_THRESHOLD = 0.4  # Threshold for face recognition similarity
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
yolo = YOLO('yolov8n.pt')
face_app = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
face_app.prepare(ctx_id=0,det_size=(320, 320))

# ========== Init Tracker ==========
# tracker = Sort(max_age=3, min_hits=2, iou_threshold=0.3)

# ========== Start Video Stream ==========
cap = VideoStreamThread(RTMP_URL)

# ========== Initialize Dictionary Thread ==========
dict_thread = DictionaryThread(SAVE_FRAMES=SAVE_FRAMES , recognized_folder=recognized_folder, unrecognized_folder=unrecognized_folder)

print(f"[INFO] Streaming from: {RTMP_URL} (press 'q' to quit)")
frame_id = 0
track_history = defaultdict(lambda: [])
# ========== Main Loop ==========
while True:
    start_time = time.time()
    ret, frame = cap.read()
    if not ret or frame is None:
        continue
    result = yolo.track(frame,device="cuda", persist=True , verbose= False)[0]    
    t = time.time()
    print(f"[INFO] yolo taken time: {t - start_time:.4f} seconds")
    faces = face_app.get(frame)
    t2 = time.time()
    print(f"[INFO] InsightFace taken time: {t2-t:.4f} seconds")
        # Get the boxes and track IDs
    if result.boxes and result.boxes.is_track:
        boxes = result.boxes.xyxy.cpu()
        track_ids = result.boxes.id.int().cpu().tolist()
        scores = result.boxes.conf.cpu().tolist()
        # Visualize the result on the frame
        # frame = result.plot()
        # print(result)
        # Plot the tracks
        for box, track_id,score in zip(boxes, track_ids , scores):
            x1, y1, x2, y2 = box
            track = track_history[track_id]
            # print(f"Track ID: {track_id}, Score: {score:.2f}")
            matched_face = None
            for idx, face in enumerate(faces):
                bbox = face.bbox.astype(int)
                area_face = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                inter_area = max(0, min(x2, bbox[2]) - max(x1, bbox[0])) * max(0, min(y2, bbox[3]) - max(y1, bbox[1]))
                if inter_area == area_face: 
                    matched_face = face
                    break

            if matched_face is not None:
                emb = matched_face.embedding.reshape(1, -1)
                sims = cosine_similarity(emb, embedding_matrix)[0]
                max_idx = np.argmax(sims)
                max_sim = sims[max_idx]
                name = known_names[max_idx] if max_sim > SIMILARITY_THRESHOLD else "Unknown"
                # recognized_anyone = recognized_anyone or (name != "Unknown")
                label = f"{name} ({max_sim:.2f}) ID {track_id}"
                bbox = matched_face.bbox.astype(int)
            else:
                continue
            # Draw bounding box and label
            cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), (0, 255,0), 2)
            cv2.putText(frame, label, (int(x1), int(y1) - 10), FONT, 0.7, (255, 0, 0), 2)
            dict_thread._update(
            track_id=track_id,
            label=name,
            frame=frame.copy(),
            max_sim=max_sim
            )

            # plot tracking line
            x ,y = int((x1 + x2) / 2), int((y1 +y2) / 2) 
            track.append((float(x), float(y)))  # x, y center point
            if len(track) > 30:  # retain 30 tracks for 30 frames
                track.pop(0)
            # cv2.imshow(f"Face ID: {track_id}", frame2)  # Show the cropped face region
            # Draw the tracking lines
            points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [points], isClosed=False, color=(230, 230, 230), thickness=10)
    
        
        frame = result.plot() 

    print(f"[INFO] Time taken for processing frame {time.time() - t2:.5f} seconds")
        
    
        
    # FPS Calculation
    elapsed_time2 = time.time() - start_time
    # time.sleep(abs(0.1-elapsed_time2))
    elapsed_time = time.time() - start_time
    fps_buffer.append(1 / elapsed_time if elapsed_time > 0 else 0)
    smoothed_fps = sum(fps_buffer) / len(fps_buffer)
    fps_ = 1/elapsed_time

    cv2.putText(frame, f"FPS: {fps_:.2f}", (10, 30), FONT, 0.8, (0, 255, 255), 2)
    cv2.putText(frame, f"Smoothed FPS: {smoothed_fps:.2f}", (10, 60), FONT, 0.8, (0, 255, 255), 2)
    # Show Frame
    cv2.imshow("RTMP Face Recognition", frame)
      # Small delay to allow GUI to update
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
dict_thread.stop()  # Stop the dictionary thread gracefully
print("[INFO] Stream ended and resources released.")
