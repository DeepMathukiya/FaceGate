import os
import cv2
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from insightface.app import FaceAnalysis

class FaceRecognition():
    def __init__(self, embedding_matrix=[], known_names=[], similarity_threshold=0.4):
        self.embedding_matrix = embedding_matrix
        self.known_names = known_names
        self.similarity_threshold = similarity_threshold
        os.environ["ORT_TENSORRT_ENGINE_CACHE_ENABLE"] = "1"
        os.environ["ORT_TENSORRT_ENGINE_CACHE_PATH"] = "./trt_engine_cache"
        self.face_app = FaceAnalysis(name='buffalo_l', providers=['TensorrtExecutionProvider','CUDAExecutionProvider', 'CPUExecutionProvider'])
        self.face_app.prepare(ctx_id=0,det_size=(160,160))
        for _ in range(5):
            dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            _ = self.face_app.get(dummy)
        print("Warmup done for FaceAnalysis")

    def recognize_best_face_frame(self , frames):
        best_match = {
            "similarity": -1,
            "slop": False,
            "label": "Unknown",
            "frame": None,
            "bbox": None
        }    
        # Process each frame
        for frame in frames:
            fr = frame.copy()
            # print("Processing frame with SIZE:", fr.size)
            # print("Frame SIZE:", (fr.shape, fr.dtype))
            faces = self.face_app.get(fr)

            for face in faces:
                emb = face.embedding.reshape(1, -1)
                sims = cosine_similarity(emb, self.embedding_matrix)[0]
                max_idx = np.argmax(sims)
                max_sim = sims[max_idx]

                if max_sim > best_match["similarity"]:
                    best_match["similarity"] = max_sim
                    best_match["label"] = self.known_names[max_idx] if max_sim > self.similarity_threshold else "Unknown"
                    best_match["slop"] = True
                    best_match["frame"] = frame.copy()
                    best_match["bbox"] = face.bbox.astype(int)

        if best_match["frame"] is None:
            return  "Unknown", None    
        # Draw bounding box and label
        x1, y1, x2, y2 = best_match["bbox"]
        cv2.rectangle(best_match["frame"], (x1, y1), (x2, y2), (0, 255, 0), 2)
        label_text = f"{best_match['label']} ({best_match['similarity']:.2f})"
        cv2.putText(best_match["frame"], label_text, (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        return best_match["label"], best_match["frame"]

