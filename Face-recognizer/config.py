"""
config.py - Central configuration for the Face Recognition System.

EDUCATIONAL USE NOTICE:
-----------------------
This system is built for educational and research purposes only.
Face recognition technology raises significant privacy concerns.
Always obtain explicit consent before capturing or storing anyone's biometric data.
Adhere to applicable data protection laws (GDPR, CCPA, etc.).
Do NOT deploy in surveillance contexts without appropriate legal and ethical review.
"""

import os
import logging
from pathlib import Path

# ---------------------------------------------------------------------------
# Base paths (cross-platform Path objects)
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).parent.resolve()
DATABASE_DIR: Path = BASE_DIR / "database"
USERS_DIR: Path = DATABASE_DIR / "users"
FAMOUS_DIR: Path = DATABASE_DIR / "famous"
FAMOUS_IMAGES_DIR: Path = BASE_DIR / "famous_database"
LOGS_DIR: Path = BASE_DIR / "logs"
DB_PATH: Path = DATABASE_DIR / "embeddings.db"

# Ensure all required directories exist
for _dir in [DATABASE_DIR, USERS_DIR, FAMOUS_DIR, FAMOUS_IMAGES_DIR, LOGS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Camera settings
# ---------------------------------------------------------------------------
CAMERA_INDEX: int = int(os.getenv("CAMERA_INDEX", "0"))
FRAME_WIDTH: int = int(os.getenv("FRAME_WIDTH", "640"))
FRAME_HEIGHT: int = int(os.getenv("FRAME_HEIGHT", "480"))
PROCESS_EVERY_N_FRAMES: int = int(os.getenv("PROCESS_EVERY_N_FRAMES", "2"))

# ---------------------------------------------------------------------------
# Recognition settings
# ---------------------------------------------------------------------------
SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.60"))
REGISTRATION_CAPTURE_COUNT: int = int(os.getenv("REGISTRATION_CAPTURE_COUNT", "5"))
# Minimum interval (seconds) between repeated recognition logs for same person
RECOGNITION_COOLDOWN_SECONDS: float = float(os.getenv("RECOGNITION_COOLDOWN_SECONDS", "3.0"))

# ---------------------------------------------------------------------------
# InsightFace model settings (no TensorFlow required — ONNX Runtime only)
# ---------------------------------------------------------------------------
# Model packs available: buffalo_l (recommended), buffalo_m, buffalo_s, antelopev2
# buffalo_l  — RetinaFace detector + ArcFace recogniser (512-D), ~500 MB
# buffalo_s  — lighter/faster, less accurate
# Models are downloaded automatically to ~/.insightface/models/ on first run.
INSIGHTFACE_MODEL: str = os.getenv("INSIGHTFACE_MODEL", "buffalo_l")

# ONNX execution providers (ordered by priority)
# Options: "CPUExecutionProvider", "CUDAExecutionProvider", "TensorrtExecutionProvider"
_providers_env = os.getenv("ONNX_PROVIDERS", "CPUExecutionProvider")
INSIGHTFACE_PROVIDERS: list = [p.strip() for p in _providers_env.split(",")]

# Detection input resolution — larger = better for small/distant faces
_det_w = int(os.getenv("DET_WIDTH", "320"))
_det_h = int(os.getenv("DET_HEIGHT", "320"))
DET_SIZE: tuple = (_det_w, _det_h)

EMBEDDING_DIMENSION: int = 512  # ArcFace output dimension

# ---------------------------------------------------------------------------
# Display settings
# ---------------------------------------------------------------------------
BOX_COLOR_KNOWN: tuple = (0, 255, 0)       # Green for known faces
BOX_COLOR_FAMOUS: tuple = (0, 215, 255)    # Gold for famous faces
BOX_COLOR_UNKNOWN: tuple = (0, 0, 255)     # Red for unknown faces
BOX_THICKNESS: int = 2
FONT_SCALE: float = 0.6
FONT_THICKNESS: int = 2
FPS_DISPLAY_POSITION: tuple = (10, 30)

# ---------------------------------------------------------------------------
# API settings
# ---------------------------------------------------------------------------
API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
API_PORT: int = int(os.getenv("API_PORT", "8000"))

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE: Path = LOGS_DIR / "face_recognition.log"


def setup_logging(name: str = "face_recognition") -> logging.Logger:
    """
    Configure and return a logger that writes to both console and a rotating
    log file.

    Args:
        name: Logger namespace identifier.

    Returns:
        Configured logging.Logger instance.
    """
    from logging.handlers import RotatingFileHandler

    logger = logging.getLogger(name)
    if logger.handlers:
        # Avoid adding duplicate handlers on repeated calls
        return logger

    logger.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))

    fmt = logging.Formatter(
        "[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # Rotating file handler (5 MB per file, keep last 3)
    fh = RotatingFileHandler(
        LOG_FILE, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger
