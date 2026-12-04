    # 🦺 SafeSite – AI-Powered Workplace Safety Monitoring System

SafeSite is an AI-powered workplace safety monitoring system designed to improve worker safety by detecting Personal Protective Equipment (PPE), tracking workers, identifying potential safety violations, and monitoring restricted areas using computer vision.

The system uses **YOLO11, OpenCV, ByteTrack, and Streamlit** to provide real-time workplace monitoring and safety reporting.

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

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLO11 | Object detection |
| OpenCV | Image and video processing |
| ByteTrack | Worker tracking |
| PyTorch | Deep learning framework |
| Streamlit | Interactive dashboard |
| NumPy | Numerical operations |
| ReportLab | PDF report generation |
| CSV | Safety report storage |

## 🧠 AI Model

SafeSite uses a trained **YOLO11n 17-class object detection model**.

The model detects the following classes:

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

The trained model files are stored in the `models/` directory.

## 📊 Model Evaluation

The 17-class model was evaluated on the validation dataset.

| Metric | Result |
|---|---:|
| Precision | 62.19% |
| Recall | 48.05% |
| mAP@50 | 50.70% |
| mAP@50-95 | 31.11% |

*Results are from the project's validation run. Performance may vary with camera angle, lighting, distance, and object visibility.*

## 📁 Project Structure

```text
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
│   ├── best.pt
│   └── best_17class_backup.pt
│
├── input_images/
├── input_videos/
├── outputs/
├── runs/
├── reports/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## ▶️ Running SafeSite

Run the following commands from the project root directory.

### 1. Image Detection

```bash
python src/detect_image.py
```

### 2. Workplace Video Detection

```bash
python src/detect_video.py
```

### 3. Real-Time Webcam Detection

```bash
python src/webcam_detection.py
```

### 4. Worker Tracking

```bash
python src/worker_tracking.py
```

### 5. PPE Association Testing

```bash
python src/test_ppe_association.py
```

### 6. Missing PPE Alert Testing

```bash
python src/test_missing_ppe_alerts.py
```

### 7. Restricted-Zone Monitoring

```bash
python src/test_zone_monitor.py
```

### 8. Generate Safety Reports

```bash
python src/report_generator.py
```

### 9. Launch the Dashboard

```bash
streamlit run dashboard/app.py
```

## 📄 Safety Reports

SafeSite generates:

- `worker_detection_report.csv`
- `ppe_compliance_report.csv`
- `missing_ppe_alerts.csv`
- `restricted_zone_violations.csv`
- `SafeSite_Safety_Report.pdf`

## ⚠️ Important Notes

- Potential missing PPE detections are flagged for human review; a missed detection does not prove that a worker is violating safety rules.
- PPE association currently uses geometric bounding-box relationships.
- Restricted-zone boundaries can be configured in `src/zone_monitor.py`.
- The dashboard currently includes report-download functionality; live detection integration is a separate step.
- The report generator currently creates sample records unless connected to actual detection logs.
- The project uses a CPU-compatible PyTorch setup; model training was performed separately.

## 🔮 Future Improvements

- Improve PPE detection accuracy.
- Integrate live detection data into the dashboard.
- Add persistent safety alert logging.
- Improve PPE-to-worker association.
- Add multi-camera monitoring.
- Implement automated notifications.
- Improve restricted-zone configuration.

## 👩‍💻 Project

**SafeSite – AI-Powered Workplace Safety Monitoring System**

Built using Python, YOLO11, OpenCV, ByteTrack, and Streamlit.

---

*SafeSite aims to make workplaces safer through AI-powered monitoring and human-reviewed safety alerts.*