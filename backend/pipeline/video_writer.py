"""Annotated video generation using OpenCV."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from backend.schemas import FramePoseResult, PoseDetection, SafetyEvent

logger = logging.getLogger("safesite.pipeline.video_writer")

# Standard COCO-17 skeleton edges using keypoint names
SKELETON_EDGES: tuple[tuple[str, str], ...] = (
    ("nose", "left_eye"),
    ("nose", "right_eye"),
    ("left_eye", "left_ear"),
    ("right_eye", "right_ear"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
)


def _draw_pose(frame: np.ndarray, pose: PoseDetection) -> None:
    x1, y1, x2, y2 = pose.bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 210, 90), 2)
    cv2.putText(
        frame,
        f"Person {pose.person_id} ({pose.confidence:.2f})",
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 210, 90),
        1,
        cv2.LINE_AA,
    )

    kp_map = {kp.name: kp for kp in pose.keypoints}
    for start_name, end_name in SKELETON_EDGES:
        start_kp = kp_map.get(start_name)
        end_kp = kp_map.get(end_name)
        if start_kp and end_kp and start_kp.confidence > 0.2 and end_kp.confidence > 0.2:
            cv2.line(
                frame,
                (int(start_kp.x), int(start_kp.y)),
                (int(end_kp.x), int(end_kp.y)),
                (255, 190, 0),
                2,
            )

    for kp in pose.keypoints:
        if kp.confidence > 0.2:
            cv2.circle(frame, (int(kp.x), int(kp.y)), 3, (0, 120, 255), -1)


def annotate_frame(
    frame: np.ndarray,
    pose_result: FramePoseResult | None,
    events: list[SafetyEvent],
    timestamp_seconds: float,
) -> np.ndarray:
    """Return a copy of `frame` annotated with poses, events, and timestamp."""
    annotated = frame.copy()

    if pose_result and pose_result.pose_detected:
        for pose in pose_result.poses:
            _draw_pose(annotated, pose)

    # Timestamp banner
    cv2.putText(
        annotated,
        f"t = {timestamp_seconds:.2f}s",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Safety event overlays
    for idx, event in enumerate(events[:3]):
        y_pos = 52 + idx * 24
        color = (0, 0, 255) if event.severity == "critical" else (0, 165, 255)
        if event.severity == "info":
            color = (255, 220, 0)
        cv2.putText(
            annotated,
            f"[{event.event_type}] ({event.confidence:.2f})",
            (12, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    return annotated


class VideoAnnotationWriter:
    """Manages OpenCV VideoWriter initialization, frame writing, and cleanup."""

    def __init__(
        self,
        output_path: str | Path,
        fps: float,
        width: int,
        height: int,
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps if fps > 0 else 30.0
        self.width = width
        self.height = height
        self._writer: cv2.VideoWriter | None = None

    def open(self) -> None:
        """Initialize the underlying OpenCV VideoWriter."""
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(self.output_path),
            fourcc,
            self.fps,
            (self.width, self.height),
        )
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(
                f"Failed to initialize VideoWriter for {self.output_path}"
            )
        self._writer = writer
        logger.debug("Opened VideoWriter at %s", self.output_path)

    def write(self, frame: np.ndarray) -> None:
        """Write a single BGR frame to the output video."""
        if self._writer is None:
            raise RuntimeError("VideoAnnotationWriter is not opened.")
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height))
        self._writer.write(frame)

    def close(self) -> None:
        """Release the VideoWriter resource."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None
            logger.debug("Closed VideoWriter at %s", self.output_path)

    def __enter__(self) -> "VideoAnnotationWriter":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
