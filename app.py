from contextlib import asynccontextmanager
from pathlib import Path
import tempfile
import anyio
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from detector import DeepfakeDetector, resolve_head_path

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML = BASE_DIR / "index.html"

detector: DeepfakeDetector | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector
    active_head = resolve_head_path("auto")
    print(f"Initializing DeepfakeDetector on CPU (mode={active_head})...")
    detector = DeepfakeDetector(head_path=active_head, device="cpu")
    print(f"Detector ready (default threshold = {detector.threshold:.4f})")
    yield
    detector = None


app = FastAPI(title="Audio Deepfake Detector", lifespan=lifespan)


@app.get("/", response_class=FileResponse)
async def home():
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=500, detail="templates/index.html not found.")
    return FileResponse(INDEX_HTML)


@app.get("/health")
async def health():
    return {
        "status": "ok" if detector is not None else "initializing",
        "checkpoint_path": detector.head_path if detector is not None else None,
        "checkpoint_stage": detector.stage if detector is not None else None,
        "threshold": detector.threshold if detector is not None else None,
        "asr_available": bool(detector.transcriber and detector.transcriber.available) if detector is not None else False,
        "asr_engine": getattr(detector.transcriber, "engine", None) if detector is not None else None,
        "asr_multilingual": bool(detector.transcriber and getattr(detector.transcriber, "model", None) is not None) if detector is not None else False,
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    threshold: float | None = Form(default=None),
    localize: bool = Form(default=True),
    language: str | None = Form(default=None),
):
    if detector is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded.")

    suffix = Path(file.filename).suffix or ".wav"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await file.read()
            if not content:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")
            tmp.write(content)
            tmp_path = Path(tmp.name)

        result = await anyio.to_thread.run_sync(
            lambda: detector.predict_file(
                str(tmp_path),
                threshold_override=threshold,
                localize=localize,
                language=language,
            )
        )
        result["filename"] = file.filename
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not process audio: {exc}") from exc
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
