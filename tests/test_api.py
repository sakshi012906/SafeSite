"""Integration tests for the SafeSite FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import Settings
from main import create_app


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert "service" in payload
    assert "version" in payload


def test_analyze_video_and_retrieve_events(
    client: TestClient, sample_video: Path
) -> None:
    with sample_video.open("rb") as video_file:
        upload_resp = client.post(
            "/analyze-video",
            files={"file": ("workplace_test.mp4", video_file, "video/mp4")},
        )

    assert upload_resp.status_code == 202
    upload_data = upload_resp.json()
    job_id = upload_data["job_id"]
    assert job_id
    assert upload_data["status"] == "queued"

    # TestClient executes FastAPI BackgroundTasks synchronously before returning,
    # so the job should now be completed.
    events_resp = client.get(f"/events/{job_id}")
    assert events_resp.status_code == 200
    events_data = events_resp.json()
    assert events_data["job_id"] == job_id
    assert events_data["status"] == "completed"
    assert events_data["video_metadata"]["width"] == 320
    assert events_data["video_metadata"]["height"] == 240
    assert events_data["annotated_video_path"] is not None
    assert Path(events_data["annotated_video_path"]).exists()
    assert Path(events_data["report_path"]).exists()
    assert len(events_data["events"]) >= 1


def test_unique_job_ids_per_request(
    client: TestClient, sample_video: Path
) -> None:
    job_ids = set()
    for _ in range(3):
        with sample_video.open("rb") as video_file:
            resp = client.post(
                "/analyze-video",
                files={"file": ("clip.mp4", video_file, "video/mp4")},
            )
        assert resp.status_code == 202
        job_ids.add(resp.json()["job_id"])

    assert len(job_ids) == 3


def test_invalid_file_upload_rejected(client: TestClient, tmp_path: Path) -> None:
    # Unsupported extension
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hello", encoding="utf-8")
    with txt_file.open("rb") as handle:
        resp = client.post(
            "/analyze-video",
            files={"file": ("notes.txt", handle, "text/plain")},
        )
    assert resp.status_code == 400

    # Empty file with valid extension
    empty_mp4 = tmp_path / "empty.mp4"
    empty_mp4.write_bytes(b"")
    with empty_mp4.open("rb") as handle:
        resp_empty = client.post(
            "/analyze-video",
            files={"file": ("empty.mp4", handle, "video/mp4")},
        )
    assert resp_empty.status_code == 400


def test_oversized_file_upload_rejected(tmp_path: Path) -> None:
    tiny_limit_settings = Settings(
        upload_dir=tmp_path / "uploads",
        output_dir=tmp_path / "outputs",
        report_dir=tmp_path / "reports",
        max_upload_size_mb=0,  # 0 bytes limit to trigger 413 cleanly
    )
    app = create_app(settings=tiny_limit_settings)
    big_file = tmp_path / "large.mp4"
    big_file.write_bytes(b"0" * 1024)

    with TestClient(app) as local_client:
        with big_file.open("rb") as handle:
            resp = local_client.post(
                "/analyze-video",
                files={"file": ("large.mp4", handle, "video/mp4")},
            )
        assert resp.status_code == 413


def test_invalid_job_id_returns_404(client: TestClient) -> None:
    resp = client.get("/events/nonexistent-job-id")
    assert resp.status_code == 404


def test_corrupted_video_marks_job_failed_without_crashing(
    client: TestClient, corrupted_video: Path
) -> None:
    with corrupted_video.open("rb") as handle:
        upload_resp = client.post(
            "/analyze-video",
            files={"file": ("corrupted.mp4", handle, "video/mp4")},
        )

    assert upload_resp.status_code == 202
    job_id = upload_resp.json()["job_id"]

    status_resp = client.get(f"/events/{job_id}")
    assert status_resp.status_code == 200
    data = status_resp.json()
    assert data["status"] == "failed"
    assert data["error"] is not None

    # Server remains healthy after failed job
    assert client.get("/health").status_code == 200
