# SafeSite Backend API & Video Processing Documentation

## 1. Backend Architecture

The SafeSite backend provides an asynchronous FastAPI service and a modular OpenCV video processing pipeline for frame extraction, pose estimation, rule-based safety event detection, annotated video output, and structured JSON reporting.

```
SafeSite/
├── main.py                              # FastAPI entrypoint (uvicorn main:app --reload)
├── pytest.ini                           # Pytest configuration (testpaths = tests)
├── backend/
│   ├── config.py                        # Environment-based configuration & logging
│   ├── schemas.py                       # Pydantic request/response & pipeline models
│   ├── job_store.py                     # Thread-safe in-memory job state store
│   ├── routes.py                        # FastAPI endpoints (/health, /analyze-video, /events/{job_id})
│   └── pipeline/
│       ├── video_loader.py              # Video validation & metadata extraction
│       ├── frame_extractor.py           # Streaming frame sampler with timestamps
│       ├── pose_service.py              # BasePoseEstimator interface & PlaceholderPoseEstimator
│       ├── event_service.py             # Modular SafetyRule engine & EventDetectionService
│       ├── video_writer.py              # OpenCV annotated video writer
│       ├── report_service.py            # Structured JSON report generator
│       └── orchestrator.py              # End-to-end VideoProcessingPipeline
└── tests/
    ├── conftest.py                      # Synthetic video fixtures & TestClient
    ├── test_pipeline.py                 # Pipeline unit tests
    └── test_api.py                      # FastAPI integration tests
```

## 2. Installation & Dependencies

From the `SafeSite` project root:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

Key backend dependencies in `requirements.txt`:
- `fastapi`, `uvicorn`, `python-multipart`, `pydantic`
- `opencv-python`, `numpy`
- `pytest`, `httpx`

## 3. Configuration (Environment Variables)

All settings have safe defaults and can be overridden via environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `SAFESITE_UPLOAD_DIR` | `temp_uploads` | Temporary directory for uploaded videos |
| `SAFESITE_OUTPUT_DIR` | `outputs/backend` | Directory for annotated output videos |
| `SAFESITE_REPORT_DIR` | `outputs/reports` | Directory for JSON event reports |
| `SAFESITE_MAX_UPLOAD_SIZE_MB` | `200` | Maximum allowed upload size in MB |
| `SAFESITE_SUPPORTED_EXTENSIONS` | `.mp4,.avi,.mov` | Comma-separated allowed video extensions |
| `SAFESITE_FRAME_SAMPLE_INTERVAL` | `5` | Process every Nth frame |
| `SAFESITE_LOG_LEVEL` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `SAFESITE_CLEANUP_UPLOADS` | `true` | Delete temporary uploaded video after processing |

## 4. Starting the FastAPI Server

Run from the `SafeSite` root directory:

```bash
uvicorn main:app --reload
```

Interactive API documentation (Swagger UI) is available at:
- `http://127.0.0.1:8000/docs`
- `http://127.0.0.1:8000/redoc`

## 5. Available API Endpoints

### `GET /health`
Checks whether the backend service is operational.

**Response (`200 OK`):**
```json
{
  "status": "ok",
  "service": "SafeSite Video Processing API",
  "version": "1.0.0",
  "timestamp": "2026-12-05T07:45:00Z"
}
```

### `POST /analyze-video`
Uploads a video (`multipart/form-data`, field name `file`) and queues asynchronous analysis.

- Supported formats: `.mp4`, `.avi`, `.mov`
- Returns `400` for unsupported extensions or empty files, `413` if size exceeds `SAFESITE_MAX_UPLOAD_SIZE_MB`.

**Response (`202 Accepted`):**
```json
{
  "job_id": "e4f2c7b8-9d21-4c76-a8f4-2f5a9f0c1234",
  "status": "queued",
  "message": "Video uploaded successfully and queued for processing."
}
```

### `GET /events/{job_id}`
Retrieves job status (`queued`, `processing`, `completed`, or `failed`), video metadata, detected safety events, annotated video path, and JSON report path. Returns `404` for unknown `job_id`.

**Response (`200 OK` when completed):**
```json
{
  "job_id": "e4f2c7b8-9d21-4c76-a8f4-2f5a9f0c1234",
  "status": "completed",
  "filename": "workplace.mp4",
  "video_metadata": {
    "fps": 30.0,
    "width": 1280,
    "height": 720,
    "total_frames": 300,
    "duration_seconds": 10.0,
    "codec": "avc1"
  },
  "events": [
    {
      "event_id": "a1b2c3d4",
      "timestamp_seconds": 0.0,
      "frame_index": 0,
      "event_type": "worker_pose_detected",
      "confidence": 0.75,
      "description": "[Placeholder Rule] Detected 1 pose candidate(s) for safety monitoring.",
      "severity": "info",
      "metadata": {
        "rule": "worker_activity_placeholder",
        "person_count": 1,
        "placeholder": true
      }
    }
  ],
  "annotated_video_path": "outputs/backend/e4f2c7b8-9d21-4c76-a8f4-2f5a9f0c1234_annotated.mp4",
  "report_path": "outputs/reports/e4f2c7b8-9d21-4c76-a8f4-2f5a9f0c1234_report.json",
  "summary": {
    "total_frames_in_video": 300,
    "sampled_frames_processed": 60,
    "frames_with_poses": 60,
    "total_events_detected": 5,
    "processing_time_seconds": 1.42,
    "pose_estimator": "PlaceholderPoseEstimator (mock - not a trained pose model)",
    "event_detector": "RuleBasedEventDetector([worker_activity_placeholder, horizontal_posture_placeholder, low_keypoint_confidence_placeholder])"
  },
  "error": null,
  "created_at": "2026-12-05T07:45:00Z",
  "updated_at": "2026-12-05T07:45:02Z"
}
```

## 6. Video Processing Pipeline

1. **Video Upload & Validation (`routes.py`)**: Streams upload in 1 MB chunks, enforces extension and size limits, assigns a UUID `job_id`, and dispatches background processing.
2. **Video Loading (`video_loader.py`)**: Opens with OpenCV, validates dimensions and decodability, and extracts FPS, resolution, frame count, duration, and codec.
3. **Frame Extraction (`frame_extractor.py`)**: Streams sampled frames (`sample_interval`) with timestamps without loading the entire video into RAM.
4. **Pose Estimation (`pose_service.py`)**: Evaluates each sampled frame via `BasePoseEstimator`.
5. **Safety Event Detection (`event_service.py`)**: Passes pose outputs through modular `SafetyRule` instances.
6. **Video Annotation (`video_writer.py`)**: Draws bounding boxes, keypoints, skeleton edges, timestamps, and event overlays into an MP4 output.
7. **Report Generation (`report_service.py`)**: Persists a structured JSON report matching the API schema.

## 7. Placeholder Pose Model Limitations & Swapping in a Real Model

- **Current Limitation**: `PlaceholderPoseEstimator` does **not** run a trained human pose neural network. It uses image contrast/edge heuristics to emit synthetic 17-keypoint skeletons on non-blank frames so the end-to-end pipeline, annotation, and API can be developed and tested without heavy ML weights.
- **In-Memory Job Store Limitation**: `InMemoryJobStore` stores job states in process memory. State is lost on restart and not shared across multiple worker processes.
- **Replacing with a Real Model**: Subclass `BasePoseEstimator` in `backend/pipeline/pose_service.py` (for example wrapping `ultralytics.YOLO("yolo11n-pose.pt")` or MediaPipe Pose) and pass your estimator instance to `VideoProcessingPipeline(settings=..., pose_estimator=YourPoseEstimator())` in `main.py`. No changes to `frame_extractor.py`, `event_service.py`, `video_writer.py`, `report_service.py`, or `routes.py` are required.

## 8. Testing with Swagger UI, Postman, or Pytest

- **Swagger UI**: Start `uvicorn main:app --reload`, open `http://127.0.0.1:8000/docs`, expand `POST /analyze-video`, click **Try it out**, select an `.mp4`/`.avi`/`.mov` file, execute, copy the returned `job_id`, and query `GET /events/{job_id}`.
- **Postman**: Send a `POST` request to `http://127.0.0.1:8000/analyze-video` with Body → `form-data` → key `file` (type `File`), then `GET http://127.0.0.1:8000/events/<job_id>`.
- **Automated Tests**: Run `pytest -v` from the project root.
