#Version 2.2
# Pre: recognize_faces.py
# A script to recognize faces from a folder of test images and give output with bb in a folder with timestamp.

import os
import cv2
import numpy as np
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity
from insightface.app import FaceAnalysis
from face_recognition import compare_faces
import time 
# ==========
# CONFIG
# ==========
EMBEDDINGS_FOLDER = "embeddings"           # Where .npy files are stored
TEST_IMAGES_FOLDER = "test"         # Folder with images to process
OUTPUT_FOLDER = "output_results"           # Save results with drawn boxes
SIMILARITY_THRESHOLD = 0.3                 # Tune this if needed
FONT = cv2.FONT_HERSHEY_SIMPLEX

# ==========
# Load known embeddings
# ==========
known_embeddings = []
known_names = []

for file in os.listdir(EMBEDDINGS_FOLDER):
    if file.endswith(".npy"):
        name = os.path.splitext(file)[0]
        path = os.path.join(EMBEDDINGS_FOLDER, file)
        emb = np.load(path)
        emb = emb / np.linalg.norm(emb)  # Just to be sure
        known_embeddings.append(emb)
        known_names.append(name)

embedding_matrix = np.vstack(known_embeddings)  # Shape: (N, 512)

# ==========
# Init model
# ==========
face_app = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
face_app.prepare(ctx_id=0 , det_size=(160, 160))

# ==========
# Create timestamped output folder 
# ==========

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_SUBFOLDER = os.path.join(OUTPUT_FOLDER, f"{timestamp}_output")
os.makedirs(OUTPUT_SUBFOLDER, exist_ok=True)

# ==========
# Process test images
# ==========
for file in os.listdir(TEST_IMAGES_FOLDER):
    if file.lower().endswith(('.jpg', '.png', '.jpeg')):
        path = os.path.join(TEST_IMAGES_FOLDER, file)
        img = cv2.imread(path)
        if img is None:
            print(f"[WARNING] Failed to load {file}")
            continue
        t = time.time()
        faces = face_app.get(img)
        print(f"[INFO] {file}: {len(faces)} face(s) detected.")
        print(f"[INFO] just detaction {file} in {time.time() - t:.4f} seconds.")
        for face in faces:
            emb = face.embedding.reshape(1, -1)
            sims = cosine_similarity(emb, embedding_matrix)[0]
            max_idx = np.argmax(sims)
            max_sim = sims[max_idx]
            compare_faces_result = compare_faces([known_embeddings[max_idx]], emb)
            det_score = face.det_score if hasattr(face, 'det_score') else 0.0
            if max_sim > SIMILARITY_THRESHOLD:
                name = known_names[max_idx]
            else:
                name = "Unknown"
            bbox = face.bbox.astype(int)
            label = f"{name} ({max_sim:.2f}) ({'Yes' if compare_faces_result[0] else 'No'}) ({det_score:.2f})"
            y_label = max(bbox[1] - 10, 20)

            cv2.rectangle(img, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
            cv2.putText(img, label, (bbox[0], y_label), FONT, 0.7, (255, 0, 0), 2)

        print(f"[INFO] detection {det_score}.")
        t2 = time.time()
        
        print(f"[INFO] Processed {file} in {t2 - t:.4f} seconds.")

        # Save output image
        save_path = os.path.join(OUTPUT_SUBFOLDER, file)
        # save_path = os.path.join(OUTPUT_FOLDER, file)
        cv2.imwrite(save_path, img)
        print(f"[INFO] Saved result to {save_path}")
