# Entry Gate Person Tracking & Face Recognition

Real-time pipeline that watches an RTMP camera stream, tracks people with YOLOv8 + BoT-SORT, and identifies each person who **enters** by matching their face against a database of registered people (InsightFace `buffalo_l`). For every person, the best face snapshot is saved as *recognized* (with their name) or *unrecognized*.

## How it works

```
RTMP stream
   │
   ▼
camera.py ── VideoStreamThread: background frame grabber, auto-reconnect
   │
   ▼
track_yolo.py ── YOLOv8n person detector (TensorRT) + BoT-SORT tracker
   │              crops the head region of every tracked person
   ▼
face_rec_dict_rec_thread.py ── DictionaryThread: buffers crops per track ID
   │   when a track has been gone for 10 s:
   │     • moved up the frame  → "outgoing", dropped
   │     • otherwise           → run face recognition on all its crops
   ▼
function.py ── FaceRecognition: InsightFace embeddings + cosine similarity
   │              against embeddings/*.npy (threshold 0.4)
   ▼
output_results/<timestamp>_stream_output/{recognized,unrecognized}/
```

The main loop is capped at about 10 FPS and shows a live preview window with an FPS overlay.

## Requirements

- Windows or Linux with an NVIDIA GPU (CUDA). TensorRT is optional but used by default.
- Python 3.11
- CUDA toolkit and cuDNN that match your PyTorch, ONNX Runtime and TensorRT builds

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux: source .venv/bin/activate

# 1. PyTorch with CUDA (choose the index URL for your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 2. Everything else
pip install -r requirements.txt
```

On Windows, `insightface` needs the Microsoft C++ Build Tools to compile.

Check the install:

```bash
python version.py
```

## Models

| File | Purpose | How to get it |
|---|---|---|
| `yolov8n_person.pt` | YOLOv8n person detector | Provided separately (not in git) |
| `yolov8n_person.engine` | TensorRT build of the detector (used by `track_yolo.py`) | `python "model_to tensorrt.py"` |
| `yolov8n_person.onnx` | ONNX export | `python model_export.py` |
| `buffalo_l` | InsightFace face detection + recognition | Downloaded automatically to `~/.insightface/models/` on first run |

TensorRT engines are tied to the GPU and TensorRT version they were built with, so rebuild `yolov8n_person.engine` on each new machine. ONNX Runtime caches its own TensorRT engines in `trt_engine_cache/`. The first run is slow while the cache builds.

## Usage

### 1. Register known people

Put one folder per person in the database. The folder name becomes the person's label:

```
Database/test2/
├── Alice Sharma - Coach/
│   └── photo1.jpg
└── Ravi Patel - Security/
    └── photo1.jpg
```

Then run:

```bash
python register_known_faces_from_folder.py
```

This writes `embeddings/<person name>.npy`, using the first image in each folder where a face is found. If an image has several faces, it uses the one closest to the center. To use a different database folder, change `KNOWN_FOLDER` in the script.

### 2. Run on a stream

```bash
python track_yolo.py --rtmp rtmp://<server>/<app>/<stream> --save
```

| Argument | Description |
|---|---|
| `--rtmp` | Stream URL (required). Anything `cv2.VideoCapture` can open also works, such as a video file path. |
| `--save` | Save snapshots to `output_results/`. **Currently required** (see Known issues). |

Press `q` in the preview window to quit.

Results are saved to `output_results/<YYYYMMDD_HHMMSS>_stream_output/`:
- `recognized/<Name>_<timestamp>_<frames>.jpg`
- `unrecognized/Unknown_<timestamp>_<frames>.jpg`

Each image is the best-matching crop, with the face box and similarity score drawn on it.

## Configuration

| Setting | Where | Default |
|---|---|---|
| Embeddings folder | `EMBEDDINGS_FOLDER` in `track_yolo.py` | `embeddings` |
| Match threshold (cosine) | `SIMILARITY_THRESHOLD` in `track_yolo.py` | `0.4` |
| Track timeout before recognition | `_reco()` in `face_rec_dict_rec_thread.py` | `10` s |
| Face detector input size | `det_size` in `function.py` | `160×160` |
| Tracker parameters | `botsort_custom.yaml` | `track_buffer: 50`, ReID off |
| Frame rate cap | `0.1` s budget in `track_yolo.py` main loop | ~10 FPS |
| Reconnect delay | `retry_interval` in `camera.py` | `5` s |

## Project layout

| File | Role |
|---|---|
| `track_yolo.py` | **Main entry point**: stream, detection, tracking, display |
| `camera.py` | Threaded RTMP frame grabber that reconnects automatically |
| `face_rec_dict_rec_thread.py` | Per-track buffer, in/out direction filter, recognition worker thread |
| `function.py` | `FaceRecognition`: InsightFace wrapper and best-face selection |
| `register_known_faces_from_folder.py` | Builds embeddings from `Database/<person>/` folders |
| `register_known_faces.py` | Older version: one image per person, named by file name |
| `botsort_custom.yaml` | BoT-SORT tracker settings |
| `model_export.py`, `model_to tensorrt.py` | Export the detector to ONNX or TensorRT |
| `version.py` | Prints installed library versions |
| `track_yolo_reco*.py`, `face_rec_dict*.py`, `recognise_faces_check.py`, `nvidia_peoplenet.py` | Earlier versions and experiments |
| `yolov8_tracking/` | Vendored third-party tracking repo (reference only) |

## Data privacy

`Database/`, `embeddings*/` and `output_results/` contain face photos and biometric embeddings of real people. They are excluded by `.gitignore`. Do not commit or share them.

## Known issues

- `track_yolo.py` raises a `NameError` without `--save`, because the output folders are only defined when saving is on.
- `embeddings/` must exist before running. Run the registration step first. The older embeddings are in `embeddings_prev/`.
- The person's vertical center is computed as `y1 + y2 / 2` instead of `(y1 + y2) / 2`, so the in/out direction check mostly follows the bottom edge of the box.
- `DictionaryThread` removes entries from its dictionary outside the lock.
- Crops for each track are kept in memory until the track ends, so memory grows while people stay in view.
- When no frame is available, `VideoStreamThread.read()` returns `(ret, (False, None))` instead of `(False, None)`.
