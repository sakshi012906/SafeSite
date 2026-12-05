"""Structured JSON event report generation service."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

from backend.schemas import (
    EventReport,
    JobStatus,
    ProcessingSummary,
    SafetyEvent,
    VideoMetadata,
)

logger = logging.getLogger("safesite.pipeline.report_service")


def generate_event_report(
    *,
    job_id: str,
    status: JobStatus,
    video_metadata: VideoMetadata | None,
    events: list[SafetyEvent],
    annotated_video_path: str | None,
    summary: ProcessingSummary | None,
    report_dir: str | Path,
    created_at: datetime | None = None,
) -> EventReport:
    """Create a structured JSON event report and persist it to disk."""
    target_dir = Path(report_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    report_file = target_dir / f"{job_id}_report.json"

    now = datetime.now(timezone.utc)
    report = EventReport(
        job_id=job_id,
        status=status,
        video_metadata=video_metadata,
        events=events,
        annotated_video_path=annotated_video_path,
        report_path=str(report_file),
        summary=summary,
        created_at=created_at or now,
        completed_at=now,
    )

    report_file.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    logger.info("Generated JSON event report at %s", report_file)
    return report
