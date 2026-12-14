# Version 1.2
# Pre: register_known_faces.py
# generate_embeddings for known faces where the images are iside the sub folders in the database and the names of subfolders are the labels

import os
import cv2
import numpy as np
from insightface.app import FaceAnalysis

# Initialize InsightFace
app = FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider'])
app.prepare(ctx_id=0)

KNOWN_FOLDER = r"Database\\test2"
EMBED_FOLDER = "embeddings"

os.makedirs(EMBED_FOLDER, exist_ok=True)

for person_name in os.listdir(KNOWN_FOLDER):
    person_folder = os.path.join(KNOWN_FOLDER, person_name)
    
    if not os.path.isdir(person_folder):
        continue  # Skip files

    # Look for the first image inside this person's folder
    image_found = False
    for file in os.listdir(person_folder):
        if file.lower().endswith(('.jpg', '.png', '.jpeg', '.jfif')):
            img_path = os.path.join(person_folder, file)
            img = cv2.imread(img_path)
            if img is None:
                print(f"[WARNING] Could not read image {img_path}")
                continue

            faces = app.get(img)
            if not faces:
                print(f"[WARNING] No face found in {img_path}. Skipping.")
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
            embedding = embedding / np.linalg.norm(embedding)

            emb_path = os.path.join(EMBED_FOLDER, f"{person_name}.npy")
            np.save(emb_path, embedding)
            print(f"[INFO] Saved embedding for {person_name}")
            image_found = True
            break  # Stop after first valid image

    if not image_found:
        print(f"[WARNING] No valid image found for {person_name}")
