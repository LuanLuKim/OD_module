"""FastAPI dependency injection — provides the ODService singleton."""
from __future__ import annotations

from ..core.service import ODService

_service: ODService | None = None


def get_od_service() -> ODService | None:
    return _service


def set_od_service(service: ODService) -> None:
    global _service
    _service = service
