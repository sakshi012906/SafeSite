"""Shared pytest fixtures for SafeSite backend tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from main import create_app


def create_synthetic_video(
    path: Path,
    *,
    num_frames: int = 15,
    fps: float = 15.0,
    width: int = 320,
    height: int = 240,
    blank: bool = False,
) -> Path:
    """Create a small synthetic MP4 video for testing."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), f"Could not create synthetic video at {path}"

    for idx in range(num_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        if not blank:
            # Draw a moving high-contrast rectangle simulating a foreground subject
            x_offset = (idx * 6) % 80
            cv2.rectangle(
                frame,
                (80 + x_offset, 40),
                (160 + x_offset, 200),
                (220, 220, 220),
                -1,
            )
            cv2.circle(frame, (120 + x_offset, 60), 15, (0, 180, 255), -1)
        writer.write(frame)

    writer.release()
    return path


@pytest.fixture
def sample_video(tmp_path: Path) -> Path:
    """Return path to a valid 15-frame synthetic MP4 video."""
    return create_synthetic_video(tmp_path / "sample.mp4")


@pytest.fixture
def blank_video(tmp_path: Path) -> Path:
    """Return path to a valid blank/black synthetic MP4 video."""
    return create_synthetic_video(tmp_path / "blank.mp4", blank=True)


@pytest.fixture
def corrupted_video(tmp_path: Path) -> Path:
    """Return path to a corrupted file with .mp4 extension."""
    bad_file = tmp_path / "corrupted.mp4"
    bad_file.write_bytes(b"not a valid mp4 video stream 1234567890")
    return bad_file


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Return isolated Settings using temporary directories."""
    return Settings(
        upload_dir=tmp_path / "uploads",
        output_dir=tmp_path / "outputs",
        report_dir=tmp_path / "reports",
        max_upload_size_mb=5,
        frame_sample_interval=3,
        cleanup_uploads=True,
    )


@pytest.fixture
def client(test_settings: Settings) -> TestClient:
    """Return a FastAPI TestClient wired with isolated test settings."""
    app = create_app(settings=test_settings)
    with TestClient(app) as test_client:
        yield test_client
