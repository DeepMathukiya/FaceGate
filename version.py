
import os
import cv2
import numpy as np
import ultralytics
from collections import defaultdict
import insightface
import warnings
import sklearn
import  onnxruntime
import torch
import lap 
import tensorrt
print("Loading version information...")
print(insightface.__version__ )
print("OpenCV version:", cv2.__version__)
print("NumPy version:", np.__version__)
print("Ultralytics YOLO version:", ultralytics.__version__)
print("Scikit-learn version:", sklearn.__version__)
print("OnnxRuntime version:", onnxruntime.__version__)
print("PyTorch version:", torch.__version__)
print("LAP version:", lap.__version__)