"""
OD Service entry point.

Run from the project root:
    python -m od_service.main

Or directly:
    python od_service/main.py
"""
from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI

# Make od_service importable when run from project root or subdirs
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from od_service.api.dependencies import set_od_service
from od_service.api.routes import router
from od_service.config.settings import load_settings
from od_service.core.service import ODService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("od_service")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load model + start worker. Shutdown: stop worker gracefully."""
    settings = load_settings("configs/od.yaml")
    service = ODService(settings)
    set_od_service(service)
    service.start()
    logger.info(
        "OD Service ready — http://%s:%d",
        settings.server.host, settings.server.port,
    )
    yield
    logger.info("Shutting down OD Service…")
    service.stop()


app = FastAPI(
    title="OD Service",
    description="Obstacle Detection microservice for VisionCare smart glasses.",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)


if __name__ == "__main__":
    settings = load_settings("configs/od.yaml")
    uvicorn.run(
        "od_service.main:app",
        host=settings.server.host,
        port=settings.server.port,
        reload=False,
        log_level="info",
    )
