"""FastAPI application entry point for DataPilot AI."""

import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app import __version__
from app.api.routes import router as api_router
from app.utils.config import get_settings
from app.utils.security import redact_secrets

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    application = FastAPI(
        title=settings.APP_NAME,
        version=__version__,
        description="Automated Business Data Analytics Agent (FastAPI + Streamlit + MySQL + Gemini).",
    )
    application.include_router(api_router, prefix="/api/v1")

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """Catch unexpected errors without leaking stack traces, API keys, or DB passwords."""
        del request
        current = get_settings()
        safe_msg = redact_secrets(
            str(exc),
            secrets=[
                current.GEMINI_API_KEY.get_secret_value(),
                current.DB_PASSWORD.get_secret_value(),
                current.DB_READONLY_PASSWORD.get_secret_value(),
            ],
        )
        logger.error("Unhandled server error (%s): %s", type(exc).__name__, safe_msg)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An unexpected internal error occurred. Check server logs for details."},
        )

    @application.get("/", tags=["System"])
    def root() -> dict[str, str]:
        """Provide quick links to API documentation and health status."""
        return {
            "app": settings.APP_NAME,
            "version": __version__,
            "docs_url": "/docs",
            "health_url": "/api/v1/health",
        }

    return application


app = create_app()
