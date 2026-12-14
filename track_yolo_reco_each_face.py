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
yolo = YOLO('yolov8n.engine')  # Load YOLO model for detection
face_app = FaceAnalysis(name='buffalo_l', providers=['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider'])
# face_app = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
face_app.prepare(ctx_id=0,det_size=(160, 160)) 
for model_name, model in face_app.models.items():
    print(f"{model_name}: {model.session.get_providers()}")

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
    # print(f"[INFO] yolo taken time: {t - start_time:.4f} seconds")
    
    # Get the boxes and track IDs
    if result.boxes and result.boxes.is_track:
        boxes = result.boxes.xyxy.cpu()
        track_ids = result.boxes.id.int().cpu().tolist()
        scores = result.boxes.conf.cpu().tolist()
        labels = result.boxes.cls.int().cpu().tolist()
        # Visualize the result on the frame
        # frame = result.plot()
        # print(result)
        # Plot the tracks
        for box, track_id,score , label in zip(boxes, track_ids , scores , labels):
            x1, y1, x2, y2 = map(int, box.tolist())
            if label != 0 :  # Only process person detections (label 0) 
                continue  # Skip non-person detections    
            x ,y = int((x1 + x2) / 2), int((y1 +y2) / 2) 
            dict_thread.add_center(track_id=track_id, center=(x, y))  # Add center point to the dictionary thread
            track = dict_thread.get_centers(track_id=track_id)  # Get the track history for this ID
            # track.append((float(x), float(y)))  # x, y center point
            points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
            # cv2.polylines(frame, [points], isClosed=False, color=(230, 230, 230), thickness=10)
            dy = 0 
            if len(points) > 1:
                last_sec_point = tuple(points[-2][0])
                end_point = tuple(points[-1][0])
                dy = end_point[1] - last_sec_point[1]
                
                
            if dy <= 5: # If the person is moving up or stationary, skip processing
                continue
            person_frame = frame[y1:(y1+x2-x1+1) ,  x1 :x2 ].copy()  # Crop the person framelabe
            print(f"size {x2-x1} for {track_id}" )
            # print(f'{dy} for track ID {track_id}')
            faces = face_app.get(person_frame)
            for idx, face in enumerate(faces):
                emb = face.embedding.reshape(1, -1)
                sims = cosine_similarity(emb, embedding_matrix)[0]
                max_idx = np.argmax(sims)
                max_sim = sims[max_idx]
                name = known_names[max_idx] if max_sim > SIMILARITY_THRESHOLD else "Unknown"
                name = f"{name}_{track_id}"  # Append track ID to the name for uniqueness
                # recognized_anyone = recognized_anyone or (name != "Unknown")
                label = f"{name} ({max_sim:.2f}) ID {track_id}"
                # Draw bounding box and label
                cv2.rectangle(frame, (x1, y1+5), (x2, y1+x2-x1), (0, 255,0), 2)
                cv2.putText(frame, label, (int(x1), int(y2) - 10), FONT, 0.7, (255, 0, 0), 2)
                
                dict_thread._update(
                track_id=track_id,
                label=name,
                frame=frame.copy(),
                max_sim=max_sim
                )
                if last_sec_point and end_point:
                    cv2.arrowedLine(frame, last_sec_point, end_point, color=(0, 255, 0), thickness=4, tipLength=0.5)            
            # cv2.imshow(f"Face ID: {track_id}", frame2)  # Show the cropped face region
            # Draw the tracking lines
        # t2 = time.time()
        # print(f"[INFO] InsightFace taken time: {t2-t:.4f} seconds")
        # frame = result.plot() 

    # print(f"[INFO] Time taken for processing frame {time.time() - t2:.5f} seconds")
        
    # # FPS Calculation
    elapsed_time2 = float(0.1) - time.time() + start_time
    # print(f'{elapsed_time2}')
    if elapsed_time2 > 0.00:
        time.sleep(elapsed_time2)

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
