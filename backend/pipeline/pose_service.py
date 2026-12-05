"""Modular pose estimation service interface and placeholder implementation.

IMPORTANT:
    The default `PlaceholderPoseEstimator` does NOT perform real human pose
    estimation. It inspects frame visual activity (foreground/contrast regions)
    to emit synthetic 17-keypoint COCO-format skeletons solely for pipeline
    integration, testing, and demonstration until a real pose model (such as
    YOLO11-pose or MediaPipe) is plugged in.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import cv2
import numpy as np

from backend.schemas import FramePoseResult, Keypoint, PoseDetection

logger = logging.getLogger("safesite.pipeline.pose_service")

COCO_KEYPOINT_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


class BasePoseEstimator(ABC):
    """Abstract interface for pose estimation backends."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier for this pose estimator."""

    @abstractmethod
    def estimate(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp_seconds: float,
    ) -> FramePoseResult:
        """Estimate human poses in a single BGR video frame."""


class PlaceholderPoseEstimator(BasePoseEstimator):
    """Placeholder pose estimator for pipeline integration and testing.

    This class does NOT run a trained neural pose model. It checks whether a
    frame contains sufficient visual structure (non-uniform intensity / contours)
    and, if so, generates a deterministic synthetic skeleton inside the active
    region. Uniform/blank frames return `pose_detected=False`.
    """

    def __init__(self, min_std_threshold: float = 8.0) -> None:
        self._min_std_threshold = min_std_threshold

    @property
    def name(self) -> str:
        return "PlaceholderPoseEstimator (mock - not a trained pose model)"

    def estimate(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp_seconds: float,
    ) -> FramePoseResult:
        if frame is None or frame.size == 0:
            return FramePoseResult(
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                pose_detected=False,
                poses=[],
            )

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        std_dev = float(np.std(gray))

        # Blank, solid-color, or featureless frames yield no pose detections.
        if std_dev < self._min_std_threshold:
            return FramePoseResult(
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                pose_detected=False,
                poses=[],
            )

        height, width = frame.shape[:2]
        bbox = self._find_salient_bbox(gray, width, height)
        if bbox is None:
            return FramePoseResult(
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                pose_detected=False,
                poses=[],
            )

        x1, y1, x2, y2 = bbox
        keypoints = self._build_synthetic_keypoints(x1, y1, x2, y2)
        pose = PoseDetection(
            person_id=1,
            bbox=[x1, y1, x2, y2],
            confidence=0.75,
            keypoints=keypoints,
        )
        return FramePoseResult(
            frame_index=frame_index,
            timestamp_seconds=timestamp_seconds,
            pose_detected=True,
            poses=[pose],
        )

    @staticmethod
    def _find_salient_bbox(
        gray: np.ndarray, width: int, height: int
    ) -> tuple[int, int, int, int] | None:
        edges = cv2.Canny(gray, 50, 150)
        ys, xs = np.where(edges > 0)
        if len(xs) < 10:
            # Fallback to central region when contrast exists without sharp edges
            x1 = int(width * 0.3)
            y1 = int(height * 0.15)
            x2 = int(width * 0.7)
            y2 = int(height * 0.9)
            return (x1, y1, x2, y2)

        x1 = max(0, int(np.min(xs)))
        y1 = max(0, int(np.min(ys)))
        x2 = min(width - 1, int(np.max(xs)))
        y2 = min(height - 1, int(np.max(ys)))

        if (x2 - x1) < 10 or (y2 - y1) < 10:
            return None
        return (x1, y1, x2, y2)

    @staticmethod
    def _build_synthetic_keypoints(
        x1: int, y1: int, x2: int, y2: int
    ) -> list[Keypoint]:
        """Generate normalized synthetic COCO-17 keypoints inside the bounding box."""
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)

        relative_coords: dict[str, tuple[float, float, float]] = {
            "nose": (0.50, 0.10, 0.85),
            "left_eye": (0.46, 0.08, 0.82),
            "right_eye": (0.54, 0.08, 0.82),
            "left_ear": (0.42, 0.10, 0.76),
            "right_ear": (0.58, 0.10, 0.76),
            "left_shoulder": (0.35, 0.25, 0.88),
            "right_shoulder": (0.65, 0.25, 0.88),
            "left_elbow": (0.25, 0.42, 0.80),
            "right_elbow": (0.75, 0.42, 0.80),
            "left_wrist": (0.20, 0.55, 0.74),
            "right_wrist": (0.80, 0.55, 0.74),
            "left_hip": (0.40, 0.55, 0.85),
            "right_hip": (0.60, 0.55, 0.85),
            "left_knee": (0.38, 0.75, 0.80),
            "right_knee": (0.62, 0.75, 0.80),
            "left_ankle": (0.38, 0.95, 0.75),
            "right_ankle": (0.62, 0.95, 0.75),
        }

        keypoints: list[Keypoint] = []
        for name in COCO_KEYPOINT_NAMES:
            rx, ry, conf = relative_coords[name]
            keypoints.append(
                Keypoint(
                    name=name,
                    x=round(x1 + rx * bw, 2),
                    y=round(y1 + ry * bh, 2),
                    confidence=conf,
                )
            )
        return keypoints
