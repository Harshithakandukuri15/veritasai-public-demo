import json
import time
import uuid
import logging
from contextlib import asynccontextmanager

import psutil

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.settings import PROJECT_ROOT

from backend.schemas import (
    QueryRequest,
    ResearchRequest,
    VerificationRequest,
)

from backend.repository import ReportRepository
from backend.service import IntelligenceService


logger = logging.getLogger("veritasai.api")


def create_app(
    repository=None,
    intelligence=None,
    warmup_models=True,
):
    config = json.loads(
        (PROJECT_ROOT / "config/api.json")
        .read_text(encoding="utf-8")
    )

    repository = repository or ReportRepository()
    intelligence = intelligence or IntelligenceService()

    started = time.monotonic()

    @asynccontextmanager
    async def lifespan(app):
        if warmup_models:
            intelligence.warmup()

        yield

    app = FastAPI(
        title=config["title"],
        version=config["version"],
        description=(
            "Scientific literature retrieval, research "
            "orchestration and abstract-level evidence "
            "verification."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=config["allowed_origins"],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def request_monitoring(
        request: Request,
        call_next,
    ):
        request_id = uuid.uuid4().hex
        request_started = time.perf_counter()

        response = await call_next(request)

        duration = (
            time.perf_counter() - request_started
        ) * 1000

        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time-MS"] = (
            f"{duration:.3f}"
        )

        response.headers["X-Content-Type-Options"] = (
            "nosniff"
        )

        logger.info(
            "request_id=%s method=%s status=%s duration_ms=%.3f",
            request_id,
            request.method,
            response.status_code,
            duration,
        )

        return response

    @app.exception_handler(FileNotFoundError)
    async def missing_report(request, error):
        return JSONResponse(
            status_code=503,
            content={
                "detail": "Required system data unavailable"
            },
        )

    @app.exception_handler(Exception)
    async def unexpected_error(request, error):
        logger.error(
            "API failure type=%s",
            type(error).__name__,
        )

        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal processing error"
            },
        )

    prefix = config["api_prefix"]

    @app.get("/")
    def root():
        return {
            "project": "VeritasAI",
            "version": config["version"],
            "documentation": "/docs",
            "api_prefix": prefix,
        }

    @app.get(prefix + "/health")
    def health():
        ready = bool(intelligence.ready)

        return JSONResponse(
            status_code=200 if ready else 503,
            content={
                "status": "READY" if ready else "STARTING",
                "project": "VeritasAI",
                "models_ready": ready,
                "version": config["version"],
            },
        )

    @app.get(prefix + "/overview")
    def overview():
        return repository.overview()

    @app.get(prefix + "/corpus")
    def corpus():
        return {
            "ingestion": repository.report("ingestion"),
            "embeddings": repository.report("embeddings"),
            "paper_count": len(repository.papers),
        }

    @app.get(prefix + "/papers")
    def papers(
        page: int = Query(default=1, ge=1),
        page_size: int = Query(
            default=20,
            ge=1,
            le=100,
        ),
        topic: str | None = Query(
            default=None,
            max_length=100,
        ),
        query: str | None = Query(
            default=None,
            max_length=200,
        ),
    ):
        return repository.paper_page(
            page,
            page_size,
            topic,
            query,
        )

    @app.get(prefix + "/graph")
    def graph(
        limit: int = Query(
            default=100,
            ge=10,
            le=150,
        ),
    ):
        return repository.graph(limit)

    @app.get(prefix + "/evaluation")
    def evaluation():
        return repository.evaluation()

    @app.get(prefix + "/monitoring")
    def monitoring():
        return repository.report("observability")

    @app.get(prefix + "/traces")
    def traces():
        records = repository.traces()

        return {
            "scope": "stored_benchmark_traces",
            "total": len(records),
            "items": records,
        }

    @app.get(prefix + "/mcp")
    def mcp():
        return repository.report("mcp")

    @app.get(prefix + "/reports")
    def reports():
        return repository.reports()

    @app.get(prefix + "/reports/{name}")
    def report(name: str):
        try:
            return repository.report(name)

        except KeyError:
            raise HTTPException(
                status_code=404,
                detail="Unknown report",
            )

    @app.get(prefix + "/runtime")
    def runtime():
        process = psutil.Process()

        return {
            "scope": "current_api_process",
            "uptime_seconds": round(
                time.monotonic() - started,
                3,
            ),
            "memory_rss_mb": round(
                process.memory_info().rss / 1024**2,
                3,
            ),
            "thread_count": process.num_threads(),
            "models_ready": intelligence.ready,
        }

    @app.post(prefix + "/search")
    def search(payload: QueryRequest):
        try:
            return intelligence.search(
                payload.query,
                payload.top_k,
                payload.mode,
            )

        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="Invalid search input",
            )

    @app.post(prefix + "/research")
    def research(payload: ResearchRequest):
        try:
            return intelligence.research(
                payload.question
            )

        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="Invalid research input",
            )

    @app.post(prefix + "/verify")
    def verify(payload: VerificationRequest):
        try:
            return intelligence.verify(
                payload.claim
            )

        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="Invalid claim input",
            )

    return app


app = create_app()
