import asyncio
from collections import defaultdict, deque
from contextlib import asynccontextmanager
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import threading
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.app.config import parse_rate_limit, settings
from api.app.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    HealthResponse,
    ReadyResponse,
    VersionResponse,
)
from api.app.services.analyzer import (
    analyze_review,
    detect_runtime_mode,
    get_classical_models,
    get_hybrid_models,
)

access_logger = logging.getLogger("api.access")
if not access_logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    access_logger.addHandler(_handler)
access_logger.setLevel(logging.INFO)


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-IP sliding-window rate limiter."""

    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

    def allow(self, client_ip: str, max_requests: int, window_seconds: float) -> bool:
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            q = self._hits[client_ip]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= max_requests:
                return False
            q.append(now)
            return True


rate_limiter = SlidingWindowRateLimiter()


def _get_git_commit() -> str:
    env_commit = os.getenv("GIT_COMMIT", "").strip()
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(settings.BASE_DIR.parent),
            capture_output=True,
            text=True,
            timeout=2,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return env_commit or "unknown"


def _compute_model_hashes(model_dir: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    if not model_dir.exists():
        return digests
    for p in sorted(model_dir.rglob("*")):
        if not p.is_file() or p.name == ".gitkeep":
            continue
        h = hashlib.sha256()
        with p.open("rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        rel = p.relative_to(model_dir).as_posix()
        digests[rel] = h.hexdigest()
    return digests


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    """Load active models at startup and mark readiness only after completion."""
    app_instance.state.models_ready = False
    mode = detect_runtime_mode()
    if mode == "hybrid":
        get_hybrid_models()
    elif mode == "classical":
        get_classical_models()
    app_instance.state.models_ready = True
    yield
    app_instance.state.models_ready = False


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Backend API for independent Authorship and Deception analysis of reviews.",
    lifespan=lifespan,
)
app.state.models_ready = False

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def structured_access_log_middleware(request: Request, call_next):
    """Emit one safe JSON log line per request without ever logging review text."""
    request_id = str(uuid.uuid4())
    t0 = time.perf_counter()
    text_length = 0

    if request.method == "POST" and request.url.path == "/analyze":
        try:
            body = await request.body()
            if body:
                parsed = json.loads(body)
                if isinstance(parsed, dict) and isinstance(parsed.get("text"), str):
                    text_length = len(parsed["text"])
        except Exception:
            text_length = 0

    response = await call_next(request)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    access_logger.info(
        json.dumps(
            {
                "request_id": request_id,
                "latency_ms": latency_ms,
                "mode": detect_runtime_mode(),
                "text_length": text_length,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
            }
        )
    )
    return response


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """
    Health check returning operational status and current model mode
    ('stub', 'classical', 'transformer', or 'hybrid').
    """
    mode = detect_runtime_mode()
    return HealthResponse(status="ok", mode=mode)


@app.get("/ready", response_model=ReadyResponse)
def readiness_check():
    """Readiness probe returning 200 only after startup model initialization completes."""
    if not getattr(app.state, "models_ready", False):
        return JSONResponse(status_code=503, content={"ready": False, "mode": "loading"})
    return ReadyResponse(ready=True, mode=detect_runtime_mode())


@app.get("/version", response_model=VersionResponse)
def version_info() -> VersionResponse:
    """Return current git commit hash and SHA-256 digests of loaded model artifacts."""
    return VersionResponse(
        git_commit=_get_git_commit(),
        models=_compute_model_hashes(settings.MODEL_DIR),
    )


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(request: Request, payload: AnalyzeRequest) -> AnalyzeResponse:
    """
    Analyze review text across both Authorship and Deception dimensions.
    Enforces per-IP rate limiting, max text length, and a 60-second inference timeout.
    """
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    client_ip = forwarded or (request.client.host if request.client else "unknown")
    max_req, window_sec = parse_rate_limit(settings.RATE_LIMIT)
    if not rate_limiter.allow(client_ip, max_req, window_sec):
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({settings.RATE_LIMIT}). Please try again later.",
        )

    text = payload.text.strip()
    if len(text) < settings.MIN_TEXT_LENGTH or len(text) > settings.MAX_TEXT_CHARS:
        raise HTTPException(
            status_code=422,
            detail=f"Text length must be between {settings.MIN_TEXT_LENGTH} and {settings.MAX_TEXT_CHARS} characters.",
        )

    try:
        return await asyncio.wait_for(
            asyncio.to_thread(analyze_review, text),
            timeout=settings.INFERENCE_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Analysis timed out after 60 seconds")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {type(exc).__name__}") from exc
