"""FastAPI application entrypoint for the SafeSite backend.

Run with:
    uvicorn main:app --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import Settings, configure_logging, get_settings
from backend.job_store import InMemoryJobStore
from backend.pipeline.orchestrator import VideoProcessingPipeline
from backend.routes import router


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory creating a configured FastAPI instance."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        app_instance.state.settings.ensure_directories()
        yield

    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "Backend API and OpenCV video processing pipeline for SafeSite "
            "workplace safety monitoring."
        ),
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.state.settings = resolved_settings
    application.state.job_store = InMemoryJobStore()
    application.state.pipeline = VideoProcessingPipeline(settings=resolved_settings)

    application.include_router(router)
    return application


app = create_app()
