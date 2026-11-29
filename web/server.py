import os
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from predict import load_model, solve

ROOT = Path(__file__).resolve().parent
BASE_MODEL = os.getenv("MATH_BASE_MODEL", "Qwen/Qwen2.5-Math-1.5B-Instruct")
ADAPTER = os.getenv("MATH_ADAPTER", "artifacts/mathmodel/best_adapter")

_model = None
_tokenizer = None
_device = None
_model_lock = Lock()
_generation_lock = Lock()

app = FastAPI(
    title="AxiomForge API",
    description="Local-first mathematical problem solving API.",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


class SolveRequest(BaseModel):
    problem: str = Field(min_length=1, max_length=12000)
    max_new_tokens: int = Field(default=768, ge=32, le=1536)


class SolveResponse(BaseModel):
    solution: str
    model: str


def get_runtime():
    global _model, _tokenizer, _device
    if _model is None:
        with _model_lock:
            if _model is None:
                _model, _tokenizer, _device = load_model(BASE_MODEL, ADAPTER)
    return _model, _tokenizer, _device


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "model": BASE_MODEL,
    }


@app.post("/api/solve", response_model=SolveResponse)
def solve_problem(payload: SolveRequest):
    problem = payload.problem.strip()
    if not problem:
        raise HTTPException(status_code=422, detail="Problem cannot be blank.")

    try:
        model, tokenizer, device = get_runtime()
        # Keep generation serialized: a single GPU model should not receive
        # overlapping generation calls from concurrent browser requests.
        with _generation_lock:
            solution = solve(
                problem,
                model,
                tokenizer,
                device,
                max_new_tokens=payload.max_new_tokens,
            )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Model unavailable: {type(exc).__name__}: {exc}",
        ) from exc

    if not solution:
        raise HTTPException(status_code=502, detail="The model returned an empty solution.")
    return SolveResponse(solution=solution, model=BASE_MODEL)
