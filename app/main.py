from fastapi import FastAPI

from app.api.authentication import check_api_key_middleware
from app.api.internal import internal_router
from app.api.v1 import api_router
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
