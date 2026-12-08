import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.analytics.index import cache as analytics_cache
from app.api.analytics_routes import router as analytics_router
from app.api.routes import close_embedder, internal, public
from app.config.settings import get_settings
from app.drive.runner import SyncRunner
from app.vectorstore.mongo_client import close_mongo_clients, get_db


def create_app() -> FastAPI:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level.upper(),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Start the PYQ analytics index (and the first MongoDB connection) in the background, so the first
        # analytics question after a deploy or Render wake-up does not pay for it. /health, /search and
        # general requests never wait for it.
        if settings.analytics_prebuild and settings.environment != "test":
            analytics_cache.start_build(db_factory=lambda: get_db(settings))
        try:
            yield
        finally:
            try:
                await asyncio.to_thread(app.state.sync_runner.shutdown)
            finally:
                try:
                    close_embedder()
                finally:
                    await asyncio.to_thread(close_mongo_clients)

    # No CORS middleware on purpose: browsers must never call this service directly.
    app = FastAPI(title="Sahyog College RAG", version="1.0.0",
                  docs_url=None if settings.environment == "production" else "/docs",
                  redoc_url=None, openapi_url=None if settings.environment == "production" else "/openapi.json",
                  lifespan=lifespan)
    app.state.sync_runner = SyncRunner()
    app.include_router(public)
    app.include_router(internal)
    app.include_router(analytics_router)
    return app


app = create_app()
