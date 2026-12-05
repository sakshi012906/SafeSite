"""End-to-end video processing pipeline orchestrator."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from backend.config import Settings
from backend.job_store import InMemoryJobStore
from backend.pipeline.event_service import EventDetectionService
from backend.pipeline.frame_extractor import extract_frames
from backend.pipeline.pose_service import BasePoseEstimator, PlaceholderPoseEstimator
from backend.pipeline.report_service import generate_event_report
from backend.pipeline.video_loader import VideoLoadError, load_video_metadata
from backend.pipeline.video_writer import VideoAnnotationWriter, annotate_frame
from backend.schemas import JobStatus, ProcessingSummary, SafetyEvent

logger = logging.getLogger("safesite.pipeline.orchestrator")


class VideoProcessingPipeline:
    """Coordinates video loading, frame extraction, pose, events, annotation, and reporting."""

    def __init__(
        self,
        settings: Settings,
        pose_estimator: BasePoseEstimator | None = None,
        event_service: EventDetectionService | None = None,
    ) -> None:
        self.settings = settings
        self.pose_estimator = pose_estimator or PlaceholderPoseEstimator()
        self.event_service = event_service or EventDetectionService()

    def process_job(
        self,
        job_id: str,
        video_path: str | Path,
        job_store: InMemoryJobStore,
    ) -> None:
        """Execute the full processing pipeline for a queued job."""
        source_path = Path(video_path)
        start_time = time.perf_counter()
        job_record = job_store.get_job(job_id)
        created_at = job_record.created_at if job_record else None

        try:
            self.settings.ensure_directories()
            job_store.mark_processing(job_id)
            logger.info("Job %s: started processing %s", job_id, source_path.name)

            metadata = load_video_metadata(source_path)

            annotated_video_path = (
                self.settings.output_dir / f"{job_id}_annotated.mp4"
            )
            output_fps = max(
                1.0,
                (metadata.fps if metadata.fps > 0 else 30.0)
                / self.settings.frame_sample_interval,
            )

            self.event_service.reset()
            all_events: list[SafetyEvent] = []
            sampled_frames = 0
            frames_with_poses = 0

            with VideoAnnotationWriter(
                output_path=annotated_video_path,
                fps=output_fps,
                width=metadata.width,
                height=metadata.height,
            ) as writer:
                for extracted in extract_frames(
                    source_path,
                    sample_interval=self.settings.frame_sample_interval,
                    fps_override=metadata.fps,
                ):
                    sampled_frames += 1
                    pose_result = self.pose_estimator.estimate(
                        extracted.frame,
                        extracted.frame_index,
                        extracted.timestamp_seconds,
                    )
                    if pose_result.pose_detected:
                        frames_with_poses += 1

                    frame_events = self.event_service.process_frame(pose_result)
                    all_events.extend(frame_events)

                    annotated = annotate_frame(
                        extracted.frame,
                        pose_result,
                        frame_events,
                        extracted.timestamp_seconds,
                    )
                    writer.write(annotated)

            elapsed = round(time.perf_counter() - start_time, 3)
            summary = ProcessingSummary(
                total_frames_in_video=metadata.total_frames,
                sampled_frames_processed=sampled_frames,
                frames_with_poses=frames_with_poses,
                total_events_detected=len(all_events),
                processing_time_seconds=elapsed,
                pose_estimator=self.pose_estimator.name,
                event_detector=self.event_service.name,
            )

            report = generate_event_report(
                job_id=job_id,
                status=JobStatus.COMPLETED,
                video_metadata=metadata,
                events=all_events,
                annotated_video_path=str(annotated_video_path),
                summary=summary,
                report_dir=self.settings.report_dir,
                created_at=created_at,
            )

            job_store.mark_completed(
                job_id,
                video_metadata=metadata,
                events=all_events,
                annotated_video_path=str(annotated_video_path),
                report_path=report.report_path or "",
                summary=summary,
            )
            logger.info(
                "Job %s: completed in %.2fs (%d events, %d sampled frames)",
                job_id,
                elapsed,
                len(all_events),
                sampled_frames,
            )

        except VideoLoadError as exc:
            logger.error("Job %s: video validation/load error: %s", job_id, exc)
            job_store.mark_failed(job_id, str(exc))
        except Exception as exc:
            logger.exception("Job %s: unexpected pipeline failure: %s", job_id, exc)
            job_store.mark_failed(job_id, f"Processing failed: {exc}")
        finally:
            if self.settings.cleanup_uploads and source_path.exists():
                try:
                    source_path.unlink()
                    logger.debug("Job %s: cleaned up temp upload %s", job_id, source_path)
                except OSError as cleanup_err:
                    logger.warning(
                        "Job %s: failed to remove temp upload %s: %s",
                        job_id,
                        source_path,
                        cleanup_err,
                    )
