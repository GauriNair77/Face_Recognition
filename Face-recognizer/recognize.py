"""
recognize.py - Real-time and single-image face recognition engine.

The Recognizer class decouples the recognition logic from the camera
loop so it can be used both from main.py (webcam) and api.py (REST).

Key design decisions:
  - The recognition result cache prevents the same person from being
    logged/announced repeatedly within the cooldown window.
  - Process-every-N-frames keeps CPU load manageable while still
    providing a fluid UI (the last recognised result is re-drawn on
    skipped frames).
  - Similarity threshold is configurable at construction time so each
    deployment context can tune precision/recall independently.

PRIVACY NOTE:
  Recognition results may constitute processing of biometric data.
  Log and transmit them only as strictly necessary and with appropriate
  legal basis.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    PROCESS_EVERY_N_FRAMES,
    RECOGNITION_COOLDOWN_SECONDS,
    SIMILARITY_THRESHOLD,
    setup_logging,
)
from utils.db_utils import DatabaseManager
from utils.face_utils import FaceUtils

logger = setup_logging(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class RecognitionResult:
    """Encapsulates the outcome of recognising a single detected face."""
    name: Optional[str]             # None if unknown
    similarity: float               # cosine similarity score (0–1)
    face_type: str                   # 'known' | 'famous' | 'unknown'
    facial_area: Dict               # {'x', 'y', 'w', 'h'}
    timestamp: float = field(default_factory=time.time)

    @property
    def display_name(self) -> str:
        """Human-readable label for overlay display."""
        if self.face_type == "famous":
            return f"Famous: {self.name}"
        if self.face_type == "known":
            return self.name  # type: ignore[return-value]
        return "Unknown"

    @property
    def is_identified(self) -> bool:
        """True if the face was matched to a known or famous person."""
        return self.name is not None


# ---------------------------------------------------------------------------
# Recognizer
# ---------------------------------------------------------------------------

class Recognizer:
    """
    Stateful recognition engine suitable for both real-time video and
    single-image inference.

    Attributes:
        face_utils:   Handles embedding extraction and drawing.
        db_manager:   Provides the embedding similarity search.
        threshold:    Minimum cosine similarity to accept a match.
        _frame_count: Rolling frame counter used for skip-frame logic.
        _last_results: Cached recognition results from the last processed frame.
        _cooldown_map: Maps name → last-recognised timestamp to prevent log spam.
    """

    def __init__(
        self,
        face_utils: Optional[FaceUtils] = None,
        db_manager: Optional[DatabaseManager] = None,
        threshold: float = SIMILARITY_THRESHOLD,
        process_every_n: int = PROCESS_EVERY_N_FRAMES,
        cooldown_seconds: float = RECOGNITION_COOLDOWN_SECONDS,
    ) -> None:
        """
        Initialise the recognition engine.

        Args:
            face_utils:       Pre-constructed FaceUtils instance.
            db_manager:       Pre-constructed DatabaseManager instance.
            threshold:        Cosine similarity threshold (0–1).
            process_every_n:  Process 1 in every N frames (performance knob).
            cooldown_seconds: Seconds between repeated log entries for same person.
        """
        self.face_utils = face_utils or FaceUtils()
        self.db_manager = db_manager or DatabaseManager()
        self.threshold = threshold
        self.process_every_n = process_every_n
        self.cooldown_seconds = cooldown_seconds

        self._frame_count: int = 0
        self._last_results: List[RecognitionResult] = []
        self._cooldown_map: Dict[str, float] = {}  # name → last log timestamp

        logger.info(
            "Recognizer ready | threshold=%.2f | skip_frames=%d | cooldown=%.1fs",
            threshold,
            process_every_n,
            cooldown_seconds,
        )

    # ------------------------------------------------------------------
    # Core recognition
    # ------------------------------------------------------------------

    def recognize_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, List[RecognitionResult]]:
        """
        Process one BGR video frame:

        1. On every Nth frame, run InsightFace to detect faces and extract embeddings.
        2. Search the database for the best cosine-similarity match.
        3. Re-use cached results on skipped frames.
        4. Draw bounding boxes and labels on the frame.

        Args:
            frame: BGR frame from cv2.VideoCapture.

        Returns:
            Tuple of (annotated_frame, list_of_RecognitionResult).
        """
        self._frame_count += 1
        annotated = frame.copy()

        # -- Run recognition on every Nth frame, cache results otherwise --
        if self._frame_count % self.process_every_n == 0:
            self._last_results = self._run_recognition(frame)

        # -- Draw cached results on every frame (smooth UI) --
        if not self._last_results:
            self.face_utils.draw_status(annotated, "No face detected")
        else:
            for result in self._last_results:
                self.face_utils.draw_face_box(
                    annotated,
                    result.facial_area,
                    result.display_name,
                    result.similarity,
                    result.face_type,
                )

        return annotated, list(self._last_results)

    def recognize_image(
        self, frame: np.ndarray
    ) -> List[RecognitionResult]:
        """
        Run a single-shot recognition on a BGR image (no frame-skip logic).

        Suitable for the API endpoint where each request is a standalone image.

        Args:
            frame: BGR image as a NumPy array.

        Returns:
            List of RecognitionResult objects (one per detected face).
        """
        return self._run_recognition(frame)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_recognition(self, frame: np.ndarray) -> List[RecognitionResult]:
        """
        Detect all faces in *frame*, extract embeddings, and query the database.

        Args:
            frame: BGR image.

        Returns:
            List of RecognitionResult objects.
        """
        detections = self.face_utils.get_face_embeddings(frame)
        if not detections:
            return []

        results: List[RecognitionResult] = []

        for det in detections:
            embedding = det.get("embedding")
            facial_area = det.get("facial_area", {})

            if not embedding:
                continue

            name, score, face_type = self.db_manager.find_best_match(
                embedding, self.threshold
            )

            result = RecognitionResult(
                name=name,
                similarity=round(score, 4),
                face_type=face_type,
                facial_area=facial_area,
            )
            results.append(result)
            self._maybe_log(result)

        return results

    def _maybe_log(self, result: RecognitionResult) -> None:
        """
        Emit a recognition log entry respecting the cooldown window.

        This prevents flooding the log file when the same person is on camera
        continuously.

        Args:
            result: The RecognitionResult to potentially log.
        """
        now = time.time()
        key = result.name or "Unknown"
        last_logged = self._cooldown_map.get(key, 0.0)

        if now - last_logged >= self.cooldown_seconds:
            if result.is_identified:
                logger.info(
                    "MATCH | name='%s' | type=%s | similarity=%.4f",
                    result.name,
                    result.face_type,
                    result.similarity,
                )
            else:
                logger.debug(
                    "NO_MATCH | best_similarity=%.4f | threshold=%.2f",
                    result.similarity,
                    self.threshold,
                )
            self._cooldown_map[key] = now

    # ------------------------------------------------------------------
    # Threshold management
    # ------------------------------------------------------------------

    def set_threshold(self, new_threshold: float) -> None:
        """
        Update the similarity threshold at runtime without restarting.

        Args:
            new_threshold: New threshold value between 0.0 and 1.0.
        """
        if not 0.0 <= new_threshold <= 1.0:
            raise ValueError(f"Threshold must be in [0, 1], got {new_threshold}")
        old = self.threshold
        self.threshold = new_threshold
        logger.info("Threshold updated: %.2f → %.2f", old, new_threshold)

    def reset_cache(self) -> None:
        """Clear cached recognition results and cooldown map (e.g., on scene change)."""
        self._last_results = []
        self._cooldown_map = {}
        self._frame_count = 0
        logger.debug("Recognizer cache reset.")
