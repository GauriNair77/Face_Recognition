"""
utils/face_utils.py - Core face processing utilities.

Responsibilities:
  - Face detection + ArcFace embedding extraction via InsightFace (ONNX Runtime)
  - No TensorFlow / Keras required — works on Python 3.10–3.14
  - Cosine similarity computation
  - Drawing overlays (bounding boxes, labels, FPS counter) on frames

Backend: InsightFace buffalo_l
  - RetinaFace detector  (accurate multi-face detection)
  - ArcFace recogniser   (512-D L2-normalised embeddings)
  - Runtime: ONNX Runtime (CPU by default; GPU via onnxruntime-gpu)
  - Models auto-downloaded to ~/.insightface/models/buffalo_l/ on first run (~500 MB)

EDUCATIONAL / PRIVACY NOTE:
  Embeddings are 512-dimensional floating-point vectors derived from facial
  geometry. They constitute biometric data under most privacy regulations.
  Store and transmit them only with the explicit, informed consent of the
  data subject.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

# InsightFace import
try:
    from insightface.app import FaceAnalysis
    INSIGHTFACE_AVAILABLE = True
except ImportError:  # pragma: no cover
    INSIGHTFACE_AVAILABLE = False

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    BOX_COLOR_FAMOUS,
    BOX_COLOR_KNOWN,
    BOX_COLOR_UNKNOWN,
    BOX_THICKNESS,
    FONT_SCALE,
    FONT_THICKNESS,
    FPS_DISPLAY_POSITION,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    INSIGHTFACE_MODEL,
    INSIGHTFACE_PROVIDERS,
    DET_SIZE,
    setup_logging,
)

logger = setup_logging(__name__)


class FaceUtils:
    """
    Utility class that wraps InsightFace for face detection and
    ArcFace embedding extraction, plus pure-NumPy similarity helpers.

    The InsightFace FaceAnalysis model is lazy-loaded on first call and
    cached as a class-level attribute so it is shared across all instances.

    Embedding format (returned dicts)
    ----------------------------------
    {
        "embedding"   : List[float],        # 512-D L2-normalised ArcFace vector
        "facial_area" : {"x", "y", "w", "h"},  # bounding box in pixels
        "confidence"  : float,              # RetinaFace detection score (0–1)
    }
    """

    # Class-level model cache — loaded once per process
    _app: Optional["FaceAnalysis"] = None

    def __init__(
        self,
        model_name: str = INSIGHTFACE_MODEL,
        providers: List[str] = INSIGHTFACE_PROVIDERS,
        det_size: Tuple[int, int] = DET_SIZE,
    ) -> None:
        """
        Initialise FaceUtils, loading the InsightFace model if not yet loaded.

        Args:
            model_name: InsightFace model pack (default: 'buffalo_l').
            providers:  ONNX execution providers (default: ['CPUExecutionProvider']).
            det_size:   Detection input size (width, height).  Larger = more
                        accurate for small/distant faces; smaller = faster.
        """
        if not INSIGHTFACE_AVAILABLE:
            raise ImportError(
                "InsightFace is not installed. Run: pip install insightface"
            )

        self.model_name = model_name
        self.providers = providers
        self.det_size = det_size

        # Load model only once across all instances
        if FaceUtils._app is None:
            logger.info(
                "Loading InsightFace model '%s' (first run downloads ~500 MB)…",
                model_name,
            )
            _app = FaceAnalysis(name=model_name, providers=providers)
            _app.prepare(ctx_id=0, det_size=det_size)
            FaceUtils._app = _app
            logger.info("InsightFace model loaded successfully.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_face_embeddings(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect all faces in *frame* and return normalised ArcFace embeddings
        together with bounding-box coordinates.

        Args:
            frame: BGR image as a NumPy array (as returned by cv2.VideoCapture).

        Returns:
            List of dicts, one per detected face:
            {
                "embedding"   : List[float],             # 512-D ArcFace vector
                "facial_area" : {"x", "y", "w", "h"},   # pixel coordinates
                "confidence"  : float,                   # detection score 0–1
            }
            Returns an empty list if no face is detected.
        """
        try:
            assert FaceUtils._app is not None
            faces = FaceUtils._app.get(frame)
            if not faces:
                return []

            results = []
            for face in faces:
                if face.embedding is None:
                    continue
                x1, y1, x2, y2 = face.bbox.astype(int)
                results.append({
                    "embedding": face.embedding.tolist(),
                    "facial_area": {
                        "x": max(0, x1),
                        "y": max(0, y1),
                        "w": max(0, x2 - x1),
                        "h": max(0, y2 - y1),
                    },
                    "confidence": float(face.det_score),
                })
            return results

        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("Embedding extraction failed: %s", exc)
            return []

    def get_embedding_from_image(self, image_path: str) -> Optional[List[float]]:
        """
        Extract a single ArcFace embedding from an image file on disk.

        If multiple faces are detected, the one with the highest detection
        confidence is used.

        Args:
            image_path: Absolute or relative path to the image file.

        Returns:
            512-D embedding list, or None if extraction fails.
        """
        try:
            frame = cv2.imread(image_path)
            if frame is None:
                logger.warning("cv2.imread returned None for %s", image_path)
                return None
            results = self.get_face_embeddings(frame)
            if not results:
                return None
            # Pick highest-confidence face
            best = max(results, key=lambda r: r["confidence"])
            return best["embedding"]
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("Could not extract embedding from %s: %s", image_path, exc)
            return None

    def get_embedding_from_base64(self, b64_string: str) -> Optional[List[float]]:
        """
        Extract a face embedding from a base64-encoded JPEG/PNG image.

        Useful for the REST API which receives images as base64 strings.

        Args:
            b64_string: Base64-encoded image data (with or without data-URI prefix).

        Returns:
            Embedding list or None on failure.
        """
        try:
            if "," in b64_string:
                b64_string = b64_string.split(",", 1)[1]
            img_bytes = base64.b64decode(b64_string)
            pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            frame = np.array(pil_img)[:, :, ::-1].copy()  # RGB → BGR
            results = self.get_face_embeddings(frame)
            if results:
                best = max(results, key=lambda r: r["confidence"])
                return best["embedding"]
            return None
        except Exception as exc:  # pylint: disable=broad-except
            logger.warning("base64 embedding extraction failed: %s", exc)
            return None

    # ------------------------------------------------------------------
    # Similarity
    # ------------------------------------------------------------------

    @staticmethod
    def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
        """
        Compute the cosine similarity between two embedding vectors.

        Args:
            vec_a: First embedding vector.
            vec_b: Second embedding vector.

        Returns:
            Float in [-1, 1].  Values closer to 1 indicate greater similarity.
        """
        a = np.asarray(vec_a, dtype=np.float64)
        b = np.asarray(vec_b, dtype=np.float64)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    @staticmethod
    def average_embedding(embeddings: List[List[float]]) -> List[float]:
        """
        Compute the element-wise average of a list of embeddings and
        L2-normalise the result.

        Args:
            embeddings: List of equal-length embedding vectors.

        Returns:
            Normalised average embedding as a Python list.
        """
        arr = np.asarray(embeddings, dtype=np.float64)
        mean_vec = arr.mean(axis=0)
        norm = np.linalg.norm(mean_vec)
        if norm > 0:
            mean_vec /= norm
        return mean_vec.tolist()

    # ------------------------------------------------------------------
    # Frame pre-processing
    # ------------------------------------------------------------------

    @staticmethod
    def resize_frame(
        frame: np.ndarray,
        width: int = FRAME_WIDTH,
        height: int = FRAME_HEIGHT,
    ) -> np.ndarray:
        """
        Resize *frame* to the configured (or supplied) dimensions.

        Args:
            frame:  Input BGR frame.
            width:  Target width in pixels.
            height: Target height in pixels.

        Returns:
            Resized frame.
        """
        return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def draw_face_box(
        frame: np.ndarray,
        facial_area: Dict,
        label: str,
        score: float,
        face_type: str = "known",
    ) -> np.ndarray:
        """
        Draw a labelled bounding box around a detected face.

        Args:
            frame:       BGR frame (modified in-place).
            facial_area: Dict with keys 'x', 'y', 'w', 'h'.
            label:       Name string to display above the box.
            score:       Similarity score (0.0 – 1.0).
            face_type:   One of 'known', 'famous', or 'unknown'.

        Returns:
            The annotated frame.
        """
        color_map = {
            "known": BOX_COLOR_KNOWN,
            "famous": BOX_COLOR_FAMOUS,
            "unknown": BOX_COLOR_UNKNOWN,
        }
        color = color_map.get(face_type, BOX_COLOR_UNKNOWN)

        x = facial_area.get("x", 0)
        y = facial_area.get("y", 0)
        w = facial_area.get("w", 0)
        h = facial_area.get("h", 0)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, BOX_THICKNESS)

        display_label = f"{label} ({score:.2f})"
        label_y = max(y - 10, 20)
        cv2.putText(
            frame,
            display_label,
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            FONT_SCALE,
            color,
            FONT_THICKNESS,
            cv2.LINE_AA,
        )
        return frame

    @staticmethod
    def draw_fps(frame: np.ndarray, fps: float) -> np.ndarray:
        """Overlay the current FPS on the top-left corner."""
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            FPS_DISPLAY_POSITION,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )
        return frame

    @staticmethod
    def draw_status(
        frame: np.ndarray,
        message: str,
        position: Optional[Tuple] = None,
    ) -> np.ndarray:
        """Draw a status message at the bottom of the frame."""
        h, w = frame.shape[:2]
        pos = position or (10, h - 15)
        cv2.putText(
            frame,
            message,
            pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
        return frame

    # ------------------------------------------------------------------
    # Camera helpers
    # ------------------------------------------------------------------

    @staticmethod
    def open_camera(index: int = 0) -> cv2.VideoCapture:
        """
        Open the camera at *index*.  Raises RuntimeError if unavailable.

        Args:
            index: Camera device index (0 for default webcam).

        Returns:
            Configured cv2.VideoCapture object.
        """
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera at index {index}. "
                "Check that the device is connected and not in use by another process."
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        logger.info("Camera opened successfully at index %d", index)
        return cap
