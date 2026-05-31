"""
api.py - FastAPI REST interface for the Face Recognition System.

Endpoints:
  GET  /health                 – liveness probe
  GET  /stats                  – database statistics
  POST /register               – register a new person via base64 image
  POST /register/folder        – register from a folder of images (server-side path)
  POST /recognize              – recognise faces in a submitted base64 image
  GET  /persons                – list all registered users
  GET  /famous                 – list all famous persons
  DELETE /persons/{name}       – delete a user record
  DELETE /famous/{name}        – delete a famous-person record

Deployment:
  uvicorn api:app --host 0.0.0.0 --port 8000

Cloud-readiness notes:
  - Stateless request handling; all state lives in SQLite.
  - Replace SQLite with PostgreSQL + pgvector for horizontal scaling.
  - Add an authentication middleware (e.g., API-key header) before exposing
    this service to the internet.
  - The /register and /recognize endpoints accept base64-encoded images to
    avoid multipart form complexity behind proxies.

PRIVACY / SECURITY NOTE:
  This API handles biometric data. Always run it behind HTTPS (TLS).
  Implement rate limiting, authentication, and audit logging before
  any production deployment.
"""

from __future__ import annotations

import sys
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from config import API_HOST, API_PORT, SIMILARITY_THRESHOLD, setup_logging
from recognize import Recognizer, RecognitionResult
from register import Registrar
from utils.db_utils import DatabaseManager
from utils.face_utils import FaceUtils

logger = setup_logging("api")

# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Face Recognition System API",
    description=(
        "REST API for real-time face registration and recognition. "
        "Built for educational use — see project README for ethical guidelines."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS – restrict origins in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Lock down in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Shared singletons (created once at startup)
# ---------------------------------------------------------------------------

_face_utils: Optional[FaceUtils] = None
_db_manager: Optional[DatabaseManager] = None
_recognizer: Optional[Recognizer] = None
_registrar: Optional[Registrar] = None


@app.on_event("startup")
async def _startup() -> None:
    """Initialise shared objects when the ASGI server starts."""
    global _face_utils, _db_manager, _recognizer, _registrar
    logger.info("API server starting up…")
    _face_utils = FaceUtils()
    _db_manager = DatabaseManager()
    _recognizer = Recognizer(face_utils=_face_utils, db_manager=_db_manager)
    _registrar = Registrar(face_utils=_face_utils, db_manager=_db_manager)
    logger.info("Shared objects initialised.")


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class RegisterRequest(BaseModel):
    """Request body for POST /register."""
    name: str = Field(..., description="Unique display name for the person.", example="Alice")
    image_base64: str = Field(
        ...,
        description="Base64-encoded JPEG or PNG image (with or without data-URI prefix).",
    )
    overwrite: bool = Field(False, description="Replace existing record if True.")
    is_famous: bool = Field(False, description="Register in famous database if True.")
    category: str = Field("celebrity", description="Category tag for famous persons.")


class FolderRegisterRequest(BaseModel):
    """Request body for POST /register/folder (server-side path)."""
    name: str = Field(..., description="Unique display name.")
    folder_path: str = Field(..., description="Absolute path to image folder on the server.")
    overwrite: bool = False
    is_famous: bool = False
    category: str = "celebrity"


class RecognizeRequest(BaseModel):
    """Request body for POST /recognize."""
    image_base64: str = Field(
        ...,
        description="Base64-encoded JPEG or PNG image.",
    )
    threshold: Optional[float] = Field(
        None,
        ge=0.0, le=1.0,
        description=f"Override similarity threshold (default: {SIMILARITY_THRESHOLD}).",
    )


class FaceResult(BaseModel):
    """Single-face recognition result included in RecognizeResponse."""
    name: Optional[str]
    display_name: str
    similarity: float
    face_type: str
    facial_area: Dict[str, int]
    is_identified: bool


class RecognizeResponse(BaseModel):
    """Response body returned by POST /recognize."""
    total_faces: int
    results: List[FaceResult]
    threshold_used: float


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_recognizer() -> Recognizer:
    if _recognizer is None:
        raise HTTPException(status_code=503, detail="Recognition service not ready.")
    return _recognizer


def _get_registrar() -> Registrar:
    if _registrar is None:
        raise HTTPException(status_code=503, detail="Registration service not ready.")
    return _registrar


def _get_db() -> DatabaseManager:
    if _db_manager is None:
        raise HTTPException(status_code=503, detail="Database not ready.")
    return _db_manager


def _result_to_schema(r: RecognitionResult) -> FaceResult:
    return FaceResult(
        name=r.name,
        display_name=r.display_name,
        similarity=r.similarity,
        face_type=r.face_type,
        facial_area=r.facial_area,
        is_identified=r.is_identified,
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", tags=["System"])
async def health() -> Dict[str, str]:
    """Liveness probe. Returns 200 OK when the API is running."""
    return {"status": "ok"}


@app.get("/stats", tags=["System"])
async def stats() -> Dict[str, Any]:
    """Return database statistics (user count, famous count, names)."""
    return _get_db().get_stats()


@app.post(
    "/register",
    status_code=status.HTTP_201_CREATED,
    tags=["Registration"],
    summary="Register a person from a single base64 image.",
)
async def register(body: RegisterRequest) -> Dict[str, Any]:
    """
    Extract a face embedding from the supplied base64 image and save it
    to the database.

    - Provide `is_famous=true` to add to the famous-persons database.
    - Provide `overwrite=true` to replace an existing record.
    """
    registrar = _get_registrar()
    face_utils = _face_utils
    assert face_utils is not None

    embedding = face_utils.get_embedding_from_base64(body.image_base64)
    if embedding is None:
        raise HTTPException(
            status_code=422,
            detail="No face detected in the provided image. Please supply a clear frontal face image.",
        )

    success = registrar.register_from_embedding(
        name=body.name,
        embedding=embedding,
        overwrite=body.overwrite,
        is_famous=body.is_famous,
        famous_category=body.category,
    )
    if not success:
        raise HTTPException(
            status_code=409,
            detail=(
                f"'{body.name}' is already registered. "
                "Set overwrite=true to update the existing record."
            ),
        )

    return {
        "message": f"'{body.name}' registered successfully.",
        "name": body.name,
        "database": "famous" if body.is_famous else "users",
    }


@app.post(
    "/register/folder",
    status_code=status.HTTP_201_CREATED,
    tags=["Registration"],
    summary="Register a person from a server-side image folder.",
)
async def register_from_folder(body: FolderRegisterRequest) -> Dict[str, Any]:
    """
    Batch-register from a folder of images on the server.
    Embeddings from all valid images are averaged before storage.
    """
    registrar = _get_registrar()
    success = registrar.register_from_folder(
        name=body.name,
        folder_path=body.folder_path,
        overwrite=body.overwrite,
        is_famous=body.is_famous,
        famous_category=body.category,
    )
    if not success:
        raise HTTPException(
            status_code=422,
            detail=f"Could not register '{body.name}'. Check folder path and image quality.",
        )
    return {
        "message": f"'{body.name}' registered from folder.",
        "folder": body.folder_path,
        "database": "famous" if body.is_famous else "users",
    }


@app.post(
    "/recognize",
    tags=["Recognition"],
    summary="Recognise all faces in a base64 image.",
    response_model=RecognizeResponse,
)
async def recognize(body: RecognizeRequest) -> RecognizeResponse:
    """
    Detect and identify all faces in the supplied image.

    - Returns a list of results, one per detected face.
    - Each result includes the name (or None), similarity score, and face type.
    - Provide a custom `threshold` to override the system default per request.
    """
    recognizer = _get_recognizer()
    face_utils = _face_utils
    assert face_utils is not None

    import base64
    import io
    from PIL import Image

    # Decode base64 → BGR NumPy array
    try:
        b64 = body.image_base64
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        img_bytes = base64.b64decode(b64)
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        frame = np.array(pil_img)[:, :, ::-1].copy()
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid image data: {exc}")

    # Override threshold if provided
    original_threshold = recognizer.threshold
    if body.threshold is not None:
        recognizer.set_threshold(body.threshold)

    try:
        results = recognizer.recognize_image(frame)
    finally:
        # Restore threshold
        if body.threshold is not None:
            recognizer.set_threshold(original_threshold)

    return RecognizeResponse(
        total_faces=len(results),
        results=[_result_to_schema(r) for r in results],
        threshold_used=body.threshold if body.threshold is not None else original_threshold,
    )


@app.get("/persons", tags=["Database"], summary="List all registered users.")
async def list_persons() -> Dict[str, Any]:
    """Return the names of all persons in the custom user database."""
    db = _get_db()
    return {"users": sorted(db.get_all_users().keys())}


@app.get("/famous", tags=["Database"], summary="List all famous persons.")
async def list_famous() -> Dict[str, Any]:
    """Return the names of all persons in the famous-persons database."""
    db = _get_db()
    return {"famous": sorted(db.get_all_famous().keys())}


@app.delete("/persons/{name}", tags=["Database"], summary="Delete a user record.")
async def delete_person(name: str) -> Dict[str, str]:
    """Delete the user with the given name from the database."""
    db = _get_db()
    if not db.delete_user(name):
        raise HTTPException(status_code=404, detail=f"User '{name}' not found.")
    return {"message": f"User '{name}' deleted."}


@app.delete("/famous/{name}", tags=["Database"], summary="Delete a famous-person record.")
async def delete_famous(name: str) -> Dict[str, str]:
    """Delete the famous person with the given name from the database."""
    db = _get_db()
    if not db.delete_famous(name):
        raise HTTPException(status_code=404, detail=f"Famous person '{name}' not found.")
    return {"message": f"Famous person '{name}' deleted."}


# ---------------------------------------------------------------------------
# Dev server entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    logger.info("Starting uvicorn on %s:%d", API_HOST, API_PORT)
    uvicorn.run("api:app", host=API_HOST, port=API_PORT, reload=False)
