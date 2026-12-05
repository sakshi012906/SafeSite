"""Thread-safe in-memory job store for video analysis jobs.

Limitations:
    This initial implementation stores job records in process memory only.
    - Job state is lost when the FastAPI server restarts.
    - State is not shared across multiple Uvicorn/Gunicorn worker processes.
    - Replace with Redis, SQLite, or PostgreSQL for production multi-worker deployments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import RLock

from backend.schemas import (
    JobEventsResponse,
    JobStatus,
    ProcessingSummary,
    SafetyEvent,
    VideoMetadata,
)


@dataclass
class JobRecord:
    """Internal representation of a video processing job."""

    job_id: str
    filename: str
    upload_path: str
    status: JobStatus = JobStatus.QUEUED
    video_metadata: VideoMetadata | None = None
    events: list[SafetyEvent] = field(default_factory=list)
    annotated_video_path: str | None = None
    report_path: str | None = None
    summary: ProcessingSummary | None = None
    error: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_response(self) -> JobEventsResponse:
        """Convert internal job record to the API response schema."""
        return JobEventsResponse(
            job_id=self.job_id,
            status=self.status,
            filename=self.filename,
            video_metadata=self.video_metadata,
            events=list(self.events),
            annotated_video_path=self.annotated_video_path,
            report_path=self.report_path,
            summary=self.summary,
            error=self.error,
            created_at=self.created_at,
            updated_at=self.updated_at,
        )


class InMemoryJobStore:
    """Thread-safe in-memory store for tracking video analysis jobs."""

    def __init__(self) -> None:
        self._jobs: dict[str, JobRecord] = {}
        self._lock = RLock()

    def create_job(self, job_id: str, filename: str, upload_path: str) -> JobRecord:
        """Register a new job in QUEUED state."""
        with self._lock:
            record = JobRecord(
                job_id=job_id,
                filename=filename,
                upload_path=upload_path,
                status=JobStatus.QUEUED,
            )
            self._jobs[job_id] = record
            return record

    def get_job(self, job_id: str) -> JobRecord | None:
        """Retrieve a job record by ID, or None if not found."""
        with self._lock:
            return self._jobs.get(job_id)

    def mark_processing(self, job_id: str) -> None:
        """Transition a job to PROCESSING state."""
        with self._lock:
            record = self._jobs[job_id]
            record.status = JobStatus.PROCESSING
            record.updated_at = datetime.now(timezone.utc)

    def mark_completed(
        self,
        job_id: str,
        *,
        video_metadata: VideoMetadata,
        events: list[SafetyEvent],
        annotated_video_path: str,
        report_path: str,
        summary: ProcessingSummary,
    ) -> None:
        """Transition a job to COMPLETED state with all pipeline outputs."""
        with self._lock:
            record = self._jobs[job_id]
            record.status = JobStatus.COMPLETED
            record.video_metadata = video_metadata
            record.events = list(events)
            record.annotated_video_path = annotated_video_path
            record.report_path = report_path
            record.summary = summary
            record.error = None
            record.updated_at = datetime.now(timezone.utc)

    def mark_failed(self, job_id: str, error: str) -> None:
        """Transition a job to FAILED state with an error message."""
        with self._lock:
            record = self._jobs[job_id]
            record.status = JobStatus.FAILED
            record.error = error
            record.updated_at = datetime.now(timezone.utc)

    def clear(self) -> None:
        """Remove all stored jobs (primarily for testing)."""
        with self._lock:
            self._jobs.clear()
