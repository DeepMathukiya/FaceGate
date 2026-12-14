# Version 1.1
# generate_embeddings for known faces using InsightFace
# Newer version with traversing through folders available

import os
import cv2
import numpy as np
from insightface.app import FaceAnalysis

# Initialize InsightFace
app = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider'])
app.prepare(ctx_id=0)

# KNOWN_FOLDER = ""  # Folder containing known face images
KNOWN_FOLDER = "Database\\test2"
EMBED_FOLDER = "embeddings"

os.makedirs(EMBED_FOLDER, exist_ok=True)

for filename in os.listdir(KNOWN_FOLDER):
    if filename.lower().endswith(('.jpg', '.png', '.jpeg', '.jfif')):
        path = os.path.join(KNOWN_FOLDER, filename)
        img = cv2.imread(path)

        faces = app.get(img)
        if not faces:
            print(f"No face found in {filename}. Skipping.")
            continue

        # Use most central face if multiple
        if len(faces) > 1:
            h, w = img.shape[:2]
            center = np.array([w / 2, h / 2])

            def face_distance_to_center(face):
                x1, y1, x2, y2 = face.bbox
                face_center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
                return np.linalg.norm(center - face_center)

            face = sorted(faces, key=face_distance_to_center)[0]
        else:
            face = faces[0]

        embedding = face.embedding
        embedding = embedding / np.linalg.norm(embedding)  # Ensure normalization

        name = os.path.splitext(filename)[0]
        emb_path = os.path.join(EMBED_FOLDER, f"{name}.npy")

        np.save(emb_path, embedding)
        print(f"Saved embedding for {name}")
