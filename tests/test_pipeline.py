"""Unit tests for the SafeSite video processing pipeline modules."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.pipeline.event_service import (
    EventDetectionService,
    HorizontalPosturePlaceholderRule,
    LowKeypointConfidencePlaceholderRule,
    SafetyRule,
)
from backend.pipeline.frame_extractor import extract_frames
from backend.pipeline.pose_service import PlaceholderPoseEstimator
from backend.pipeline.report_service import generate_event_report
from backend.pipeline.video_loader import VideoLoadError, load_video_metadata
from backend.pipeline.video_writer import VideoAnnotationWriter, annotate_frame
from backend.schemas import (
    FramePoseResult,
    JobStatus,
    Keypoint,
    PoseDetection,
    ProcessingSummary,
    SafetyEvent,
)


def test_video_metadata_extraction(sample_video: Path) -> None:
    metadata = load_video_metadata(sample_video)
    assert metadata.width == 320
    assert metadata.height == 240
    assert metadata.fps > 0
    assert metadata.total_frames == 15
    assert metadata.duration_seconds > 0


def test_video_loader_rejects_missing_and_corrupted(
    tmp_path: Path, corrupted_video: Path
) -> None:
    with pytest.raises(VideoLoadError):
        load_video_metadata(tmp_path / "does_not_exist.mp4")

    with pytest.raises(VideoLoadError):
        load_video_metadata(corrupted_video)


def test_frame_extraction_sampling_and_timestamps(sample_video: Path) -> None:
    frames = list(extract_frames(sample_video, sample_interval=5))
    assert [f.frame_index for f in frames] == [0, 5, 10]
    assert frames[0].timestamp_seconds == 0.0
    assert frames[1].timestamp_seconds > frames[0].timestamp_seconds
    assert frames[0].frame.shape == (240, 320, 3)

    with pytest.raises(ValueError):
        list(extract_frames(sample_video, sample_interval=0))


def test_placeholder_pose_estimation_structured_and_blank() -> None:
    estimator = PlaceholderPoseEstimator()

    # Blank frame -> no pose detected
    blank_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    blank_result = estimator.estimate(blank_frame, frame_index=0, timestamp_seconds=0.0)
    assert blank_result.pose_detected is False
    assert blank_result.poses == []

    # Frame with high-contrast figure -> synthetic pose returned
    active_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(active_frame, (100, 40), (200, 210), (255, 255, 255), -1)
    active_result = estimator.estimate(active_frame, frame_index=1, timestamp_seconds=0.1)
    assert active_result.pose_detected is True
    assert len(active_result.poses) == 1
    assert len(active_result.poses[0].keypoints) == 17
    assert 0.0 < active_result.poses[0].confidence <= 1.0


def test_safety_event_detection_rules() -> None:
    service = EventDetectionService()

    # Horizontal bounding box triggers HorizontalPosturePlaceholderRule
    pose_wide = PoseDetection(
        person_id=1,
        bbox=[20, 100, 260, 180],  # width=240, height=80 -> aspect ratio 3.0
        confidence=0.8,
        keypoints=[Keypoint(name="nose", x=100, y=120, confidence=0.4)],
    )
    frame_res = FramePoseResult(
        frame_index=0,
        timestamp_seconds=1.0,
        pose_detected=True,
        poses=[pose_wide],
    )
    events = service.process_frame(frame_res)
    event_types = {e.event_type for e in events}
    assert "worker_pose_detected" in event_types
    assert "posture_review_candidate" in event_types
    assert "low_visibility_pose" in event_types

    # Custom rule registration works
    class CustomTestRule(SafetyRule):
        @property
        def rule_name(self) -> str:
            return "custom_test"

        def evaluate(self, frame_result, context):
            return [
                SafetyEvent(
                    event_id="custom01",
                    timestamp_seconds=frame_result.timestamp_seconds,
                    frame_index=frame_result.frame_index,
                    event_type="custom_event",
                    confidence=0.9,
                    description="Custom rule triggered",
                )
            ]

    service.register_rule(CustomTestRule())
    events_after = service.process_frame(frame_res)
    assert any(e.event_type == "custom_event" for e in events_after)


def test_video_annotation_and_writer(tmp_path: Path) -> None:
    estimator = PlaceholderPoseEstimator()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.rectangle(frame, (100, 40), (200, 210), (255, 255, 255), -1)
    pose_result = estimator.estimate(frame, frame_index=0, timestamp_seconds=0.5)
    event = SafetyEvent(
        event_id="evt1",
        timestamp_seconds=0.5,
        frame_index=0,
        event_type="worker_pose_detected",
        confidence=0.75,
        description="Test event",
        severity="info",
    )

    annotated = annotate_frame(frame, pose_result, [event], timestamp_seconds=0.5)
    assert annotated.shape == frame.shape
    assert not np.array_equal(annotated, frame)

    out_path = tmp_path / "annotated.mp4"
    with VideoAnnotationWriter(out_path, fps=10.0, width=320, height=240) as writer:
        writer.write(annotated)
        writer.write(annotated)

    assert out_path.exists()
    assert out_path.stat().st_size > 0
    meta = load_video_metadata(out_path)
    assert meta.total_frames >= 1


def test_event_report_generation(tmp_path: Path, sample_video: Path) -> None:
    meta = load_video_metadata(sample_video)
    summary = ProcessingSummary(
        total_frames_in_video=meta.total_frames,
        sampled_frames_processed=5,
        frames_with_poses=5,
        total_events_detected=1,
        processing_time_seconds=0.25,
        pose_estimator="PlaceholderPoseEstimator",
        event_detector="RuleBasedEventDetector",
    )
    event = SafetyEvent(
        event_id="abc12345",
        timestamp_seconds=0.0,
        frame_index=0,
        event_type="worker_pose_detected",
        confidence=0.75,
        description="Test",
    )

    report = generate_event_report(
        job_id="job-test-1",
        status=JobStatus.COMPLETED,
        video_metadata=meta,
        events=[event],
        annotated_video_path="outputs/job-test-1_annotated.mp4",
        summary=summary,
        report_dir=tmp_path / "reports",
    )

    report_file = Path(report.report_path)
    assert report_file.exists()
    parsed = json.loads(report_file.read_text(encoding="utf-8"))
    assert parsed["job_id"] == "job-test-1"
    assert parsed["status"] == "completed"
    assert len(parsed["events"]) == 1
    assert parsed["video_metadata"]["width"] == 320
