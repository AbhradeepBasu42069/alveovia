"""Entry point: uvicorn pneuma.api.main:app --reload --port 8000"""

from pneuma.api.main import app

__all__ = ["app"]
