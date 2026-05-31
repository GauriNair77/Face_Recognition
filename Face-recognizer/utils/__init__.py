"""
utils package for Face Recognition System.

Exports the two core utility modules:
  - face_utils : face detection, embedding generation, similarity computation
  - db_utils   : SQLite persistence layer for user and famous embeddings
"""

from .face_utils import FaceUtils
from .db_utils import DatabaseManager

__all__ = ["FaceUtils", "DatabaseManager"]
