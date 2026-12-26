from fastapi import FastAPI

from app.api.authentication import check_api_key_middleware
from app.api.internal import internal_router
from app.api.v1 import api_router
from app.core.config import settings
from app.core.config_logger import setup_logging
from app.core.lifespan import lifespan
from app.core.openapi import set_custom_openapi

setup_logging()


app = FastAPI(
    title="Project Cat: AI Server",
    swagger_ui_parameters={"displayRequestDuration": True},
    lifespan=lifespan,
)

app.openapi = lambda: set_custom_openapi(app)


app.middleware("http")(check_api_key_middleware)


app.include_router(api_router, prefix="/api/v1")
app.include_router(internal_router, prefix="/internal/v1")


@app.get("/")
def home():
    return {
        "message": "AI Server is Ready!",
        "version": "v1",
    }


if not settings.AI_VOICE_TRANSLATION_ENABLED:
    @app.get("/internal/v1/voice/deployment-state", include_in_schema=False)
    def voice_deployment_state() -> dict[str, bool]:
        """인증된 배포 검사에만 이 프로세스에서 Voice가 비활성임을 반환한다."""
        return {"enabled": False}
