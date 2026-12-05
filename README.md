# 🦺 SafeSite – AI-Powered Workplace Safety Monitoring System

SafeSite is an AI-powered workplace safety monitoring system designed to improve worker safety by detecting Personal Protective Equipment (PPE), tracking workers, identifying potential safety violations, and monitoring restricted areas using computer vision.



The system uses **YOLO11, OpenCV, ByteTrack, and Streamlit** to provide workplace monitoring and safety reporting.

## 🎯 Problem Statement

Many workplace injuries involve missing or improperly worn Personal Protective Equipment (PPE). However, supervisors cannot continuously monitor every worker across an entire workplace.



SafeSite addresses this challenge by analyzing workplace images and videos using computer vision to detect workers and essential protective equipment. It identifies potential PPE violations, tracks workers, monitors restricted areas, and generates safety alerts for human review.



The system aims to support faster safety monitoring while keeping human verification involved in important safety decisions.

## 🚀 Key Features

- **PPE Detection:** Detects helmets, safety vests, gloves, glasses, and other safety-related objects.
- **Worker Detection:** Identifies workers in workplace images and videos.
- **Worker Tracking:** Uses ByteTrack to assign and maintain worker tracking IDs.
- **PPE Association:** Associates detected PPE items with individual workers using bounding-box geometry.
- **Missing PPE Alerts:** Flags potentially missing PPE and marks it for human review.
- **Restricted-Zone Monitoring:** Detects workers entering configured restricted areas.
- **Image Detection:** Performs PPE detection on workplace images.
- **Video Detection:** Processes workplace videos and saves annotated results.
- **Live Webcam Monitoring:** Supports real-time camera-based detection.
- **Interactive Dashboard:** Provides a Streamlit dashboard with monitoring cards and pop-up details.
- **Safety Reports:** Generates CSV reports and a PDF safety summary.

## 🛠️ Technology Stack

| Technology | Purpose                    |
| ---------- | -------------------------- |
| Python     | Main programming language  |
| YOLO11     | Object detection           |
| OpenCV     | Image and video processing |
| ByteTrack  | Worker tracking            |
| PyTorch    | Deep learning framework    |
| Streamlit  | Interactive dashboard      |
| NumPy      | Numerical operations       |
| ReportLab  | PDF report generation      |
| CSV        | Safety report storage      |

## 🧠 AI Detection Models

SafeSite includes YOLO-based PPE detection models: a 17-class model.

### 17-Class Detection Model

**Purpose:** Detect a wider range of workplace objects and personal protective equipment.



**Model files:**

- `models/best_17class_backup.pt`
- `models/best.pt`

**Detection classes:**

1. person
2. ear
3. ear-mufs
4. face
5. face-guard
6. face-mask
7. foot
8. tool
9. glasses
10. gloves
11. helmet
12. hands
13. head
14. medical-suit
15. shoes
16. safety-suit
17. safety-vest

**Use cases:**

- Detailed PPE detection.
- Identification of different protective equipment.
- Detection of workers and workplace-related objects.
- Analysis of potential missing PPE.
- Detailed workplace safety assessment.

###

## 📊 Model Evaluation

The 17-class model was evaluated on the validation dataset.

| Metric    | Result |
| --------- | ------ |
| Precision | 62.19% |
| Recall    | 48.05% |
| mAP@50    | 50.70% |
| mAP@50-95 | 31.11% |

*Results are from the project's validation run. Performance may vary with camera angle, lighting, distance, and object visibility.*

### Evaluation Visualizations

The following evaluation graphs are available in `reports/17class_evaluation/`:

- `BoxP_curve.png` – Precision curve
- `BoxR_curve.png` – Recall curve
- `BoxF1_curve.png` – F1-score curve
- `BoxPR_curve.png` – Precision-Recall curve
- `confusion_matrix.png` – Confusion matrix
- `confusion_matrix_normalized.png` – Normalized confusion matrix

## 📁 Project Structure
```
SafeSite/
│
├── dashboard/
│   └── app.py
│
├── src/
│   ├── detect_image.py
│   ├── detect_video.py
│   ├── webcam_detection.py
│   ├── worker_tracking.py
│   ├── ppe_association.py
│   ├── alert_manager.py
│   ├── zone_monitor.py
│   ├── test_ppe_association.py
│   ├── test_missing_ppe_alerts.py
│   ├── test_zone_monitor.py
│   ├── report_generator.py
│   └── evaluate_model.py
│
├── models/
│   ├── 7class/
│   │   └── safesite_7class_best.pt
│   ├── best.pt
│   └── best_17class_backup.pt
│
├── input_images/
├── input_videos/
├── reports/
├── requirements.txt
├── safesite_colab_training.ipynb
├── yolo11n.pt
├── .gitignore
└── README.md
```

## ⚙️ Installation

### 1. Clone the repository
```
git clone https://github.com/sakshi012906/SafeSite.git
```

### 2. Navigate to the project directory
```
cd SafeSite
```

### 3. Create a virtual environment
```
python -m venv .venv
```

### 4. Activate the virtual environment

**Windows:**
```
.venv\Scripts\activate
```

### 5. Install dependencies
```
pip install -r requirements.txt
```

## ▶️ Running SafeSite

Run the following commands from the project root directory.

### 1. Image Detection

**Input:** `input_images/workplace.jpg`
```
python src/detect_image.py
```

Processes a workplace image and performs PPE detection.

### 2. Workplace Video Detection

**Input:** `input_videos/workplace.mp4`
```
python src/detect_video.py
```

Processes a workplace video and performs PPE detection.

### 3. Real-Time Webcam Detection
```
python src/webcam_detection.py
```

Performs live PPE detection through a connected webcam.

### 4. Worker Tracking
```
python src/worker_tracking.py
```

Tracks detected workers using tracking IDs.

### 5. PPE Association Testing
```
python src/test_ppe_association.py
```

Tests the association of detected PPE items with individual workers.

### 6. Missing PPE Alert Testing
```
python src/test_missing_ppe_alerts.py
```

Tests potential missing PPE alerts and human-review handling.

### 7. Restricted-Zone Monitoring
```
python src/test_zone_monitor.py
```

Tests restricted-area monitoring and violation detection.

### 8. Generate Safety Reports
```
python src/report_generator.py
```

Generates safety reports in CSV and PDF formats.

### 9. Launch the Dashboard
```
streamlit run dashboard/app.py
```

Opens the SafeSite interactive monitoring dashboard.

### 10. Launch the FastAPI Video Processing Backend
```
uvicorn main:app --reload
```

Starts the REST API (`POST /analyze-video`, `GET /events/{job_id}`, `GET /health`) with Swagger UI at `http://127.0.0.1:8000/docs`. See [docs/BACKEND.md](docs/BACKEND.md) for full backend architecture, configuration, and testing details.



**Note:** Input paths, output paths, model-weight selection, and command-line arguments depend on each script's implementation. Refer to the corresponding source files before changing execution parameters.



## 🎬 Project Demonstration

Add a demonstration video or GIF showing:

- Workplace image and video detection.
- PPE identification.
- Worker tracking.
- Missing PPE alerts.
- Restricted-zone monitoring.
- Interactive dashboard and report generation.

**Demo Video:** Coming soon.

## 📄 Safety Reports

SafeSite generates the following reports:

- `worker_detection_report.csv`
- `ppe_compliance_report.csv`
- `missing_ppe_alerts.csv`
- `restricted_zone_violations.csv`
- `SafeSite_Safety_Report.pdf`

These reports provide information about worker detection, PPE compliance, potential safety violations, and restricted-zone activity.

## ⚠️ Important Notes

- Potential missing PPE detections are flagged for human review; a missed detection does not prove that a worker is violating safety rules.
- PPE association currently uses geometric bounding-box relationships.
- Restricted-zone boundaries can be configured in `src/zone_monitor.py`.
- The dashboard currently includes report-download functionality; live detection integration is a separate step.
- The report generator currently creates sample records unless connected to actual detection logs.
- The project uses a CPU-compatible PyTorch setup; model training was performed separately.

##

## 👩‍💻 Credits & Contributions

**Project:** SafeSite – AI-Powered Workplace Safety Monitoring System



**Technologies:** Python, YOLO11, OpenCV, ByteTrack, PyTorch, and Streamlit.



Contributions, suggestions, and improvements are welcome.



*SafeSite aims to make workplaces safer through AI-powered monitoring and human-reviewed safety alerts.*