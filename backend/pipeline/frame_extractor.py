"""Streaming frame extractor with configurable sampling intervals."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from backend.pipeline.video_loader import VideoLoadError

logger = logging.getLogger("safesite.pipeline.frame_extractor")


@dataclass
class ExtractedFrame:
    """A single video frame with its index and timestamp."""

    frame_index: int
    timestamp_seconds: float
    frame: np.ndarray


def extract_frames(
    video_path: str | Path,
    sample_interval: int = 1,
    fps_override: float | None = None,
) -> Iterator[ExtractedFrame]:
    """Yield sampled frames from a video without loading all frames into memory.

    Args:
        video_path: Path to the input video file.
        sample_interval: Yield every Nth frame (1 yields every frame).
        fps_override: Optional FPS value used for timestamp fallback.

    Yields:
        ExtractedFrame instances containing frame index, timestamp, and BGR array.

    Raises:
        ValueError: If sample_interval < 1.
        VideoLoadError: If the video cannot be opened.
    """
    if sample_interval < 1:
        raise ValueError("sample_interval must be >= 1")

    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise VideoLoadError(f"Unable to open video for frame extraction: {path.name}")

    try:
        reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = fps_override if (fps_override and fps_override > 0) else (
            reported_fps if reported_fps > 0 else 30.0
        )

        frame_index = 0
        yielded = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_index % sample_interval == 0:
                pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                if pos_msec > 0.0:
                    timestamp_seconds = round(pos_msec / 1000.0, 3)
                else:
                    timestamp_seconds = round(frame_index / fps, 3)

                yielded += 1
                yield ExtractedFrame(
                    frame_index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    frame=frame,
                )

            frame_index += 1

        logger.debug(
            "Frame extraction finished for %s: yielded %d/%d frames (interval=%d)",
            path.name,
            yielded,
            frame_index,
            sample_interval,
        )
    finally:
        cap.release()
