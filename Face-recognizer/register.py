"""
register.py - Interactive face registration module.

Allows a new person to be registered via:
  1. Webcam-based live capture (interactive mode)
  2. Batch import from an image folder (headless mode)
  3. Programmatic API (used by FastAPI endpoint)

Usage (CLI):
  # Interactive webcam registration
  python register.py --name "Alice"

  # Headless mode from image folder
  python register.py --name "Alice" --image-folder /path/to/images

  # Overwrite existing record
  python register.py --name "Alice" --overwrite

  # Register famous person from folder
  python register.py --name "Elon Musk" --famous --image-folder famous_database/elon_musk

PRIVACY NOTE:
  Only register individuals who have given explicit, informed consent.
"""

from __future__ import annotations

import argparse
import sys
import os
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

# Allow running this file directly from the project root
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from config import (
    CAMERA_INDEX,
    FAMOUS_IMAGES_DIR,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    REGISTRATION_CAPTURE_COUNT,
    setup_logging,
)
from utils.db_utils import DatabaseManager
from utils.face_utils import FaceUtils

logger = setup_logging(__name__)


class Registrar:
    """
    Handles all face registration workflows.

    Attributes:
        face_utils:  Shared FaceUtils instance.
        db_manager:  Shared DatabaseManager instance.
    """

    def __init__(
        self,
        face_utils: Optional[FaceUtils] = None,
        db_manager: Optional[DatabaseManager] = None,
    ) -> None:
        """
        Initialise the Registrar, creating utility objects if not provided.

        Args:
            face_utils:  Pre-constructed FaceUtils (for dependency injection).
            db_manager:  Pre-constructed DatabaseManager (for dependency injection).
        """
        self.face_utils = face_utils or FaceUtils()
        self.db_manager = db_manager or DatabaseManager()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register_from_webcam(
        self,
        name: str,
        capture_count: int = REGISTRATION_CAPTURE_COUNT,
        camera_index: int = CAMERA_INDEX,
        overwrite: bool = False,
        is_famous: bool = False,
        famous_category: str = "celebrity",
    ) -> bool:
        """
        Guide the user through a live webcam capture session, then store the
        averaged embedding.

        Press SPACE to capture a frame, 'q' to abort.

        Args:
            name:            Display name for the person.
            capture_count:   Number of frames to capture (minimum 5 recommended).
            camera_index:    OpenCV camera device index.
            overwrite:       Replace existing record if True.
            is_famous:       If True, register in famous database instead of users.
            famous_category: Category tag for famous persons.

        Returns:
            True on successful registration, False otherwise.
        """
        # Duplicate guard
        if not overwrite:
            if is_famous and self.db_manager.famous_exists(name):
                logger.warning("'%s' already in famous database. Use --overwrite.", name)
                return False
            if not is_famous and self.db_manager.user_exists(name):
                logger.warning("'%s' already registered. Use --overwrite.", name)
                return False

        logger.info(
            "Starting webcam registration for '%s' | target_captures=%d",
            name,
            capture_count,
        )

        try:
            cap = self.face_utils.open_camera(camera_index)
        except RuntimeError as exc:
            logger.error("Camera error: %s", exc)
            return False

        embeddings: List[List[float]] = []
        captured = 0

        print(f"\n[REGISTRATION] Registering: {name}")
        print(f"  Press SPACE to capture (need {capture_count} shots)")
        print("  Press 'q' to quit\n")

        try:
            while captured < capture_count:
                ret, frame = cap.read()
                if not ret:
                    logger.error("Failed to read frame from camera.")
                    break

                frame = self.face_utils.resize_frame(frame)
                display = frame.copy()

                # Live face detection overlay
                results = self.face_utils.get_face_embeddings(frame)
                for res in results:
                    fa = res.get("facial_area", {})
                    cv2.rectangle(
                        display,
                        (fa.get("x", 0), fa.get("y", 0)),
                        (fa.get("x", 0) + fa.get("w", 0), fa.get("y", 0) + fa.get("h", 0)),
                        (0, 255, 0),
                        2,
                    )

                # Status overlay
                progress_text = f"Captured: {captured}/{capture_count} | SPACE=capture Q=quit"
                cv2.putText(
                    display,
                    progress_text,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(f"Register: {name}", display)

                key = cv2.waitKey(1) & 0xFF

                if key == ord(" "):
                    if not results:
                        print("  [!] No face detected in this frame. Reposition and try again.")
                        continue

                    emb = results[0].get("embedding")
                    if emb:
                        embeddings.append(emb)
                        captured += 1
                        print(f"  [+] Captured {captured}/{capture_count}")
                    else:
                        print("  [!] Could not extract embedding. Try again.")

                elif key == ord("q"):
                    print("  [!] Registration aborted by user.")
                    return False

        finally:
            cap.release()
            cv2.destroyAllWindows()

        if len(embeddings) < 1:
            logger.error("No embeddings collected. Registration failed.")
            return False

        # Compute and store the average embedding
        avg_embedding = self.face_utils.average_embedding(embeddings)
        return self._save_embedding(
            name, avg_embedding, overwrite, is_famous, famous_category
        )

    def register_from_folder(
        self,
        name: str,
        folder_path: str,
        overwrite: bool = False,
        is_famous: bool = False,
        famous_category: str = "celebrity",
    ) -> bool:
        """
        Register a person from a folder of images (headless / batch mode).

        All JPEG/PNG images in *folder_path* are processed; their embeddings are
        averaged and stored.

        Args:
            name:            Display name for the person.
            folder_path:     Directory containing face images.
            overwrite:       Replace existing record if True.
            is_famous:       Register in famous database if True.
            famous_category: Category tag (for famous persons).

        Returns:
            True on success, False on failure.
        """
        folder = Path(folder_path)
        if not folder.is_dir():
            logger.error("Folder not found: %s", folder_path)
            return False

        image_files = sorted(
            p for p in folder.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )
        if not image_files:
            logger.error("No image files found in %s", folder_path)
            return False

        logger.info(
            "Batch-registering '%s' from %d images in %s",
            name,
            len(image_files),
            folder_path,
        )

        embeddings: List[List[float]] = []
        for img_path in image_files:
            emb = self.face_utils.get_embedding_from_image(str(img_path))
            if emb:
                embeddings.append(emb)
                logger.debug("  Embedded: %s", img_path.name)
            else:
                logger.warning("  Skipped (no face): %s", img_path.name)

        if not embeddings:
            logger.error("No valid faces found in any image. Registration failed.")
            return False

        logger.info("Using %d/%d images for average embedding.", len(embeddings), len(image_files))
        avg_embedding = self.face_utils.average_embedding(embeddings)
        return self._save_embedding(
            name, avg_embedding, overwrite, is_famous, famous_category
        )

    def register_from_embedding(
        self,
        name: str,
        embedding: List[float],
        overwrite: bool = False,
        is_famous: bool = False,
        famous_category: str = "celebrity",
    ) -> bool:
        """
        Directly store a pre-computed embedding (used by the API endpoint).

        Args:
            name:      Display name.
            embedding: Pre-computed L2-normalised embedding vector.
            overwrite: Replace existing record if True.
            is_famous: Target famous database if True.
            famous_category: Category tag for famous persons.

        Returns:
            True on success, False on failure.
        """
        return self._save_embedding(name, embedding, overwrite, is_famous, famous_category)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _save_embedding(
        self,
        name: str,
        embedding: List[float],
        overwrite: bool,
        is_famous: bool,
        famous_category: str,
    ) -> bool:
        """Persist the embedding to the appropriate database table."""
        if is_famous:
            success = self.db_manager.register_famous(
                name, embedding, category=famous_category, overwrite=overwrite
            )
        else:
            success = self.db_manager.register_user(name, embedding, overwrite=overwrite)

        if success:
            db_label = "famous" if is_famous else "user"
            logger.info("'%s' successfully registered in %s database.", name, db_label)
            print(f"\n[SUCCESS] '{name}' registered successfully in {db_label} database.")
        else:
            logger.warning("Registration of '%s' failed (already exists?).", name)
            print(f"\n[FAILED] Registration of '{name}' failed.")

        return success


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Face Registration Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Register via webcam
  python register.py --name "Alice"

  # Register from image folder
  python register.py --name "Alice" --image-folder /path/to/images

  # Register a famous person
  python register.py --name "Elon Musk" --famous --image-folder famous_database/elon_musk

  # Overwrite existing record
  python register.py --name "Alice" --overwrite
        """,
    )
    parser.add_argument("--name", required=True, help="Full name of the person to register.")
    parser.add_argument(
        "--image-folder", default=None,
        help="Path to folder of images for batch (headless) registration."
    )
    parser.add_argument(
        "--captures", type=int, default=REGISTRATION_CAPTURE_COUNT,
        help=f"Number of webcam captures (default: {REGISTRATION_CAPTURE_COUNT})."
    )
    parser.add_argument(
        "--camera", type=int, default=CAMERA_INDEX,
        help=f"Camera device index (default: {CAMERA_INDEX})."
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite existing registration for this name."
    )
    parser.add_argument(
        "--famous", action="store_true",
        help="Register in the famous-persons database."
    )
    parser.add_argument(
        "--category", default="celebrity",
        help="Category tag for famous persons (e.g. 'politician', 'tech_ceo')."
    )
    return parser


def main() -> None:
    """CLI entry-point for the registration tool."""
    args = _build_parser().parse_args()
    registrar = Registrar()

    if args.image_folder:
        success = registrar.register_from_folder(
            name=args.name,
            folder_path=args.image_folder,
            overwrite=args.overwrite,
            is_famous=args.famous,
            famous_category=args.category,
        )
    else:
        success = registrar.register_from_webcam(
            name=args.name,
            capture_count=args.captures,
            camera_index=args.camera,
            overwrite=args.overwrite,
            is_famous=args.famous,
            famous_category=args.category,
        )

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
