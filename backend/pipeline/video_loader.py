"""Video loading and metadata extraction using OpenCV."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2

from backend.schemas import VideoMetadata

logger = logging.getLogger("safesite.pipeline.video_loader")


class VideoLoadError(Exception):
    """Raised when a video file cannot be opened or is invalid/corrupted."""


def _decode_fourcc(fourcc_int: int) -> str | None:
    if fourcc_int <= 0:
        return None
    chars = [chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]
    codec = "".join(c for c in chars if 32 <= ord(c) <= 126).strip()
    return codec or None


def load_video_metadata(video_path: str | Path) -> VideoMetadata:
    """Open a video with OpenCV, validate readability, and extract metadata.

    Raises:
        VideoLoadError: If the file does not exist, cannot be opened, has invalid
            dimensions, or contains no readable frames.
    """
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        raise VideoLoadError(f"Video file does not exist: {path}")

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoLoadError(f"Unable to open video file: {path.name}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)

        if width <= 0 or height <= 0:
            raise VideoLoadError(
                f"Invalid video dimensions ({width}x{height}) in {path.name}"
            )

        # Verify at least one frame can actually be decoded.
        ret, _ = cap.read()
        if not ret:
            raise VideoLoadError(
                f"Video contains no readable frames or is corrupted: {path.name}"
            )

        if total_frames <= 0:
            # Fallback count when container header omits frame count
            count = 1
            while cap.read()[0]:
                count += 1
            total_frames = count

        effective_fps = fps if fps > 0.0 else 30.0
        duration_seconds = round(total_frames / effective_fps, 3)

        metadata = VideoMetadata(
            fps=round(fps, 3),
            width=width,
            height=height,
            total_frames=total_frames,
            duration_seconds=duration_seconds,
            codec=_decode_fourcc(fourcc_int),
        )
        logger.info(
            "Loaded video %s (%dx%d, %.2f fps, %d frames, %.2fs)",
            path.name,
            metadata.width,
            metadata.height,
            metadata.fps,
            metadata.total_frames,
            metadata.duration_seconds,
        )
        return metadata
    finally:
        cap.release()
