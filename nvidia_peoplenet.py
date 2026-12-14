import cv2
import numpy as np

# --- Load the ONNX model ---
model_path = "peoplenet.onnx"  # Change this if the file is elsewhere
net = cv2.dnn.readNetFromONNX(model_path)

# Optional: Use GPU if supported
# net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
# net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)

# --- Read and prepare input image ---
image = cv2.imread("friends_1.jpg")  # Replace with your image
original_image = image.copy()

# Resize based on PeopleNet input (typically 544x960 or 368x640, depends on version)
input_size = (960, 544)  # Width, Height — change if needed
blob = cv2.dnn.blobFromImage(image, scalefactor=1.0/255, size=input_size, mean=(0,0,0), swapRB=True, crop=False)
net.setInput(blob)

# --- Run inference ---
outputs = net.forward()

# --- Post-process outputs ---
# PeopleNet outputs detections in the format: [batch, num_detections, 1, 7]
# where each detection is [image_id, label, confidence, x1, y1, x2, y2]
for detection in outputs[0, 0]:
    confidence = float(detection[2])
    if confidence > 0.5:
        x1 = int(detection[3] * original_image.shape[1])
        y1 = int(detection[4] * original_image.shape[0])
        x2 = int(detection[5] * original_image.shape[1])
        y2 = int(detection[6] * original_image.shape[0])

        label = int(detection[1])  # Class ID
        cv2.rectangle(original_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(original_image, f"ID: {label} Conf: {confidence:.2f}", 
                    (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

# --- Show result ---
cv2.imshow("PeopleNet Result", original_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
