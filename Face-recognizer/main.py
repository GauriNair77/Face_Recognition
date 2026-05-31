"""
main.py - Real-time face recognition entry point.

Starts the webcam loop, runs the recognition pipeline on each frame,
and displays the annotated video feed.

Controls:
  q / ESC  – quit
  r        – reset recognition cache
  s        – print database statistics to console
  + / -    – increase / decrease similarity threshold by 0.05
  p        – pause / resume processing

Usage:
  python main.py
  python main.py --camera 1 --threshold 0.65 --skip 3
"""

from __future__ import annotations

import argparse
import sys
import time
import os
import threading
from pathlib import Path
from collections import deque
from typing import List, Optional

import cv2
import numpy as np

# Allow running directly from project root
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from config import (
    CAMERA_INDEX,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    PROCESS_EVERY_N_FRAMES,
    RECOGNITION_COOLDOWN_SECONDS,
    SIMILARITY_THRESHOLD,
    setup_logging,
)
from utils.db_utils import DatabaseManager
from utils.face_utils import FaceUtils
from recognize import Recognizer

logger = setup_logging("main")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
WINDOW_TITLE = "Face Recognition System  [q=quit | r=reset | s=stats | +/-=threshold | p=pause]"
FPS_BUFFER_SIZE = 60  # Rolling average over last N frames


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

class FaceRecognitionApp:
    """
    Orchestrates the full real-time face recognition pipeline:

    OpenCV VideoCapture → FaceUtils → Recognizer → annotated display
    """

    def __init__(
        self,
        camera_index: int = CAMERA_INDEX,
        threshold: float = SIMILARITY_THRESHOLD,
        process_every_n: int = PROCESS_EVERY_N_FRAMES,
    ) -> None:
        logger.info("Initialising Face Recognition Application…")
        self.camera_index = camera_index

        self.face_utils = FaceUtils()
        self.db_manager = DatabaseManager()
        self.recognizer = Recognizer(
            face_utils=self.face_utils,
            db_manager=self.db_manager,
            threshold=threshold,
            process_every_n=process_every_n,
        )

        # FPS tracking
        self._fps_buffer: deque = deque(maxlen=FPS_BUFFER_SIZE)
        self._paused: bool = False

        # Background recognition thread state
        self._recog_lock = threading.Lock()
        self._pending_frame: Optional[np.ndarray] = None   # latest frame to process
        self._latest_results: List = []                    # most recent detections
        self._stop_event = threading.Event()

    def run(self) -> None:
        """
        Start the main video-capture loop.

        Recognition runs in a background daemon thread so inference latency
        (~80-150 ms on CPU) never blocks the display loop.  The display loop
        always renders at the camera’s native FPS, reusing the most recently
        completed detection result until a new one arrives.

        Timeline per camera frame:
          Main thread  : read → resize → draw cached boxes → imshow  (~2 ms)
          Daemon thread: InsightFace inference → DB lookup → update results
        """
        try:
            cap = self.face_utils.open_camera(self.camera_index)
        except RuntimeError as exc:
            logger.critical("Fatal: %s", exc)
            print(f"\n[FATAL] {exc}")
            sys.exit(1)

        # Reduce camera buffer to 1 so we always read the freshest frame
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        logger.info("Camera opened. Starting recognition loop. Press 'q' or ESC to quit.")
        print(f"\n{WINDOW_TITLE}")
        print(f"  Registered users  : {self.db_manager.get_stats()['total_users']}")
        print(f"  Famous persons    : {self.db_manager.get_stats()['total_famous']}")
        print(f"  Threshold         : {self.recognizer.threshold:.2f}\n")

        self._warmup(cap)

        # Launch background recognition thread
        self._stop_event.clear()
        recog_thread = threading.Thread(
            target=self._recognition_worker, daemon=True, name="recog-worker"
        )
        recog_thread.start()

        try:
            while True:
                t_start = time.perf_counter()

                ret, frame = cap.read()
                if not ret:
                    logger.error("Camera read failed. Attempting to reconnect…")
                    cap.release()
                    time.sleep(1.0)
                    try:
                        cap = self.face_utils.open_camera(self.camera_index)
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except RuntimeError:
                        logger.critical("Camera reconnect failed. Exiting.")
                        break
                    continue

                frame = self.face_utils.resize_frame(frame, FRAME_WIDTH, FRAME_HEIGHT)

                if not self._paused:
                    # Give the latest frame to the background thread
                    with self._recog_lock:
                        self._pending_frame = frame.copy()

                    # Draw cached results from the last completed inference
                    annotated = frame.copy()
                    with self._recog_lock:
                        cached = list(self._latest_results)

                    if cached:
                        for result in cached:
                            self.face_utils.draw_face_box(
                                annotated,
                                result.facial_area,
                                result.display_name,
                                result.similarity,
                                result.face_type,
                            )
                    else:
                        self.face_utils.draw_status(annotated, "No face detected")
                else:
                    annotated = frame.copy()
                    self.face_utils.draw_status(annotated, "PAUSED", (10, FRAME_HEIGHT // 2))

                fps = self._compute_fps(t_start)
                self.face_utils.draw_fps(annotated, fps)
                self._draw_threshold_overlay(annotated)

                cv2.imshow(WINDOW_TITLE, annotated)

                key = cv2.waitKey(1) & 0xFF
                if self._handle_key(key):
                    break

        except KeyboardInterrupt:
            logger.info("Interrupted by user (Ctrl+C).")
        finally:
            self._stop_event.set()
            cap.release()
            cv2.destroyAllWindows()
            logger.info("Camera released. Application exited cleanly.")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _recognition_worker(self) -> None:
        """
        Background daemon thread: continuously grabs the latest pending frame,
        runs InsightFace + DB lookup, and stores results for the display loop.

        This decouples heavy inference (~80-150 ms) from the display loop so
        the UI always renders at the webcam’s native frame rate.
        """
        while not self._stop_event.is_set():
            # Grab the latest frame
            with self._recog_lock:
                frame = self._pending_frame
                self._pending_frame = None  # mark consumed

            if frame is None:
                # Nothing new to process; yield the CPU briefly
                time.sleep(0.001)
                continue

            try:
                results = self.recognizer.recognize_image(frame)
                with self._recog_lock:
                    self._latest_results = results
            except Exception as exc:  # pragma: no cover
                logger.error("Recognition worker error: %s", exc)

    def _warmup(self, cap: cv2.VideoCapture) -> None:
        """
        Extract one blank frame and run InsightFace on it to pre-load model weights.
        This prevents a noticeable stall on the first real face detection.
        """
        logger.info("Warming up InsightFace model (first run downloads ~500 MB)…")
        print("  [*] Loading InsightFace model (first run downloads ~500 MB to ~/.insightface/)…")
        ret, warm_frame = cap.read()
        if ret:
            warm_frame = self.face_utils.resize_frame(warm_frame)
            self.face_utils.get_face_embeddings(warm_frame)  # discard result
        logger.info("Model warm-up complete.")
        print("  [✓] Model loaded. Recognition active.\n")

    def _compute_fps(self, t_start: float) -> float:
        """Compute rolling-average FPS."""
        t_elapsed = time.perf_counter() - t_start
        self._fps_buffer.append(t_elapsed)
        avg_elapsed = sum(self._fps_buffer) / len(self._fps_buffer)
        return 1.0 / avg_elapsed if avg_elapsed > 0 else 0.0

    def _draw_threshold_overlay(self, frame: np.ndarray) -> None:
        """Draw the current threshold value in the bottom-right corner."""
        h, w = frame.shape[:2]
        text = f"Threshold: {self.recognizer.threshold:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(
            frame, text,
            (w - tw - 10, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA,
        )

    def _handle_key(self, key: int) -> bool:
        """
        Process a keypress.

        Returns:
            True if the app should exit, False to continue.
        """
        if key in (ord("q"), 27):  # q or ESC
            logger.info("Quit requested.")
            return True

        if key == ord("r"):
            self.recognizer.reset_cache()
            print("[*] Recognition cache reset.")

        elif key == ord("s"):
            stats = self.db_manager.get_stats()
            print(f"\n--- Database Statistics ---")
            print(f"  Users   : {stats['total_users']}  → {stats['user_names']}")
            print(f"  Famous  : {stats['total_famous']} → {stats['famous_names']}")
            print(f"  DB path : {stats['db_path']}\n")

        elif key == ord("+"):
            new_t = min(1.0, round(self.recognizer.threshold + 0.05, 2))
            self.recognizer.set_threshold(new_t)
            print(f"[*] Threshold → {new_t:.2f}")

        elif key == ord("-"):
            new_t = max(0.0, round(self.recognizer.threshold - 0.05, 2))
            self.recognizer.set_threshold(new_t)
            print(f"[*] Threshold → {new_t:.2f}")

        elif key == ord("p"):
            self._paused = not self._paused
            state = "PAUSED" if self._paused else "RESUMED"
            logger.info("Processing %s.", state)
            print(f"[*] {state}")

        return False


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-Time Face Recognition System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Controls (while running):
  q / ESC  – quit
  r        – reset cache
  s        – print DB statistics
  +        – increase threshold by 0.05
  -        – decrease threshold by 0.05
  p        – pause / resume
        """,
    )
    parser.add_argument(
        "--camera", type=int, default=CAMERA_INDEX,
        help=f"Camera device index (default: {CAMERA_INDEX})."
    )
    parser.add_argument(
        "--threshold", type=float, default=SIMILARITY_THRESHOLD,
        help=f"Cosine similarity threshold (default: {SIMILARITY_THRESHOLD})."
    )
    parser.add_argument(
        "--skip", type=int, default=PROCESS_EVERY_N_FRAMES,
        help=f"Process every Nth frame (default: {PROCESS_EVERY_N_FRAMES})."
    )
    return parser


def main() -> None:
    """Application entry point."""
    args = _build_parser().parse_args()
    app = FaceRecognitionApp(
        camera_index=args.camera,
        threshold=args.threshold,
        process_every_n=args.skip,
    )
    app.run()


if __name__ == "__main__":
    main()
