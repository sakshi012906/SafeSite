"""FastAPI route definitions for SafeSite video processing backend."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

from fastapi import (
    APIRouter,
    BackgroundTasks,
    File,
    HTTPException,
    Request,
    UploadFile,
    status,
)

from backend.config import Settings
from backend.job_store import InMemoryJobStore
from backend.pipeline.orchestrator import VideoProcessingPipeline
from backend.schemas import (
    AnalyzeVideoResponse,
    HealthResponse,
    JobEventsResponse,
    JobStatus,
)

logger = logging.getLogger("safesite.api.routes")

router = APIRouter()

CHUNK_SIZE_BYTES = 1024 * 1024  # 1 MB streaming chunks


def _get_app_state(request: Request) -> tuple[Settings, InMemoryJobStore, VideoProcessingPipeline]:
    return (
        request.app.state.settings,
        request.app.state.job_store,
        request.app.state.pipeline,
    )


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check(request: Request) -> HealthResponse:
    """Verify that the SafeSite backend API is operational."""
    settings, _, _ = _get_app_state(request)
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
    )


@router.post(
    "/analyze-video",
    response_model=AnalyzeVideoResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Video Analysis"],
)
async def analyze_video(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
) -> AnalyzeVideoResponse:
    """Upload a video file and queue asynchronous safety event analysis."""
    settings, job_store, pipeline = _get_app_state(request)
    settings.ensure_directories()

    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must include a filename.",
        )

    extension = Path(file.filename).suffix.lower()
    if extension not in settings.supported_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported video format '{extension or 'none'}'. "
                f"Supported formats: {', '.join(settings.supported_extensions)}"
            ),
        )

    job_id = str(uuid.uuid4())
    dest_path = settings.upload_dir / f"{job_id}{extension}"

    total_bytes = 0
    try:
        with dest_path.open("wb") as out_file:
            while True:
                chunk = await file.read(CHUNK_SIZE_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > settings.max_upload_size_bytes:
                    out_file.close()
                    dest_path.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=(
                            f"File exceeds maximum allowed size of "
                            f"{settings.max_upload_size_mb} MB."
                        ),
                    )
                out_file.write(chunk)
    finally:
        await file.close()

    if total_bytes == 0:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded video file is empty.",
        )

    job_store.create_job(
        job_id=job_id,
        filename=file.filename,
        upload_path=str(dest_path),
    )
    background_tasks.add_task(pipeline.process_job, job_id, dest_path, job_store)

    logger.info(
        "Queued job %s for file '%s' (%d bytes)",
        job_id,
        file.filename,
        total_bytes,
    )

    return AnalyzeVideoResponse(
        job_id=job_id,
        status=JobStatus.QUEUED,
        message="Video uploaded successfully and queued for processing.",
    )


@router.get(
    "/events/{job_id}",
    response_model=JobEventsResponse,
    tags=["Video Analysis"],
)
async def get_job_events(request: Request, job_id: str) -> JobEventsResponse:
    """Retrieve processing status, metadata, and detected safety events for a job."""
    _, job_store, _ = _get_app_state(request)
    record = job_store.get_job(job_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis job '{job_id}' was not found.",
        )
    return record.to_response()
