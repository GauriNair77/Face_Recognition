"""
utils/db_utils.py - SQLite persistence layer for face embeddings.

Responsibilities:
  - Create and manage the SQLite schema
  - Store / retrieve / delete user embeddings
  - Store / retrieve famous-person embeddings
  - In-memory embedding cache for fast real-time lookup
  - Duplicate-registration guard

PRIVACY NOTE:
  The 'embeddings' table stores biometric data (face embeddings).
  Access to the database file should be strictly controlled.
  Consider encrypting the database at rest for production deployments.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DB_PATH, SIMILARITY_THRESHOLD, setup_logging

logger = setup_logging(__name__)


# ---------------------------------------------------------------------------
# Schema DDL
# ---------------------------------------------------------------------------

_DDL_USERS = """
CREATE TABLE IF NOT EXISTS users (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL UNIQUE,
    embedding   TEXT    NOT NULL,   -- JSON-encoded List[float]
    registered_at REAL NOT NULL     -- Unix timestamp
);
"""

_DDL_FAMOUS = """
CREATE TABLE IF NOT EXISTS famous (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL UNIQUE,
    embedding   TEXT    NOT NULL,   -- JSON-encoded List[float]
    category    TEXT    DEFAULT 'celebrity',
    registered_at REAL NOT NULL
);
"""


# ---------------------------------------------------------------------------
# DatabaseManager
# ---------------------------------------------------------------------------

class DatabaseManager:
    """
    Thread-safe manager for the face-embedding SQLite database.

    Uses a per-thread connection pool (check_same_thread=False + explicit lock)
    so it is safe to share a single DatabaseManager instance across threads
    (e.g. video capture thread + FastAPI worker threads).

    Embedding cache
    ~~~~~~~~~~~~~~~
    Both user and famous embeddings are cached in RAM after the first load so
    that similarity searches during real-time recognition never hit the disk.
    Call :meth:`refresh_cache` after any write operation to keep the cache
    consistent, or rely on the automatic invalidation built into the write
    methods.
    """

    def __init__(self, db_path: Path = DB_PATH) -> None:
        """
        Initialise the database, create tables if they don't exist, and
        load the in-memory embedding cache.

        Args:
            db_path: Filesystem path to the SQLite database file.
        """
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._user_cache: Dict[str, List[float]] = {}    # name → embedding
        self._famous_cache: Dict[str, List[float]] = {}  # name → embedding

        self._init_db()
        self.refresh_cache()
        logger.info("DatabaseManager initialised | db=%s", self.db_path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @contextmanager
    def _get_connection(self):
        """Yield a SQLite connection, committing or rolling back on exit."""
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        """Create tables if they do not already exist."""
        with self._lock, self._get_connection() as conn:
            conn.execute(_DDL_USERS)
            conn.execute(_DDL_FAMOUS)
        logger.debug("Database schema verified.")

    # ------------------------------------------------------------------
    # Cache management
    # ------------------------------------------------------------------

    def refresh_cache(self) -> None:
        """
        Reload both user and famous embeddings from disk into RAM.
        Call this after any external modification to the database.
        """
        with self._lock, self._get_connection() as conn:
            self._user_cache = {
                row["name"]: json.loads(row["embedding"])
                for row in conn.execute("SELECT name, embedding FROM users")
            }
            self._famous_cache = {
                row["name"]: json.loads(row["embedding"])
                for row in conn.execute("SELECT name, embedding FROM famous")
            }
        logger.debug(
            "Cache refreshed | users=%d famous=%d",
            len(self._user_cache),
            len(self._famous_cache),
        )

    # ------------------------------------------------------------------
    # User operations
    # ------------------------------------------------------------------

    def register_user(
        self, name: str, embedding: List[float], overwrite: bool = False
    ) -> bool:
        """
        Store a new user's averaged embedding.

        Args:
            name:      Unique display name for the person.
            embedding: L2-normalised embedding vector.
            overwrite: If True, replace an existing record with the same name.

        Returns:
            True on success, False if the name already exists (and overwrite=False).
        """
        name = name.strip()
        if not name:
            raise ValueError("Name must be a non-empty string.")

        if not overwrite and name in self._user_cache:
            logger.warning("User '%s' already registered. Use overwrite=True to update.", name)
            return False

        embedding_json = json.dumps(embedding)
        now = time.time()

        with self._lock, self._get_connection() as conn:
            if overwrite:
                conn.execute(
                    "INSERT OR REPLACE INTO users (name, embedding, registered_at) VALUES (?, ?, ?)",
                    (name, embedding_json, now),
                )
            else:
                conn.execute(
                    "INSERT INTO users (name, embedding, registered_at) VALUES (?, ?, ?)",
                    (name, embedding_json, now),
                )

        # Update cache immediately
        self._user_cache[name] = embedding
        logger.info("User '%s' registered successfully.", name)
        return True

    def delete_user(self, name: str) -> bool:
        """
        Remove a user record from the database and cache.

        Args:
            name: Name of the user to delete.

        Returns:
            True if the user was deleted, False if not found.
        """
        if name not in self._user_cache:
            return False
        with self._lock, self._get_connection() as conn:
            conn.execute("DELETE FROM users WHERE name = ?", (name,))
        del self._user_cache[name]
        logger.info("User '%s' deleted.", name)
        return True

    def get_all_users(self) -> Dict[str, List[float]]:
        """
        Return a shallow copy of the in-memory user embedding cache.

        Returns:
            Dict of {name: embedding}.
        """
        return dict(self._user_cache)

    def user_exists(self, name: str) -> bool:
        """Return True if *name* is already in the user database."""
        return name in self._user_cache

    # ------------------------------------------------------------------
    # Famous-person operations
    # ------------------------------------------------------------------

    def register_famous(
        self,
        name: str,
        embedding: List[float],
        category: str = "celebrity",
        overwrite: bool = False,
    ) -> bool:
        """
        Store a famous person's embedding.

        Args:
            name:      Full name of the famous person.
            embedding: L2-normalised embedding vector.
            category:  Optional label (e.g. 'politician', 'tech_ceo').
            overwrite: Replace existing record if True.

        Returns:
            True on success, False if already registered without overwrite.
        """
        name = name.strip()
        if not overwrite and name in self._famous_cache:
            logger.warning("Famous person '%s' already in database.", name)
            return False

        embedding_json = json.dumps(embedding)
        now = time.time()

        with self._lock, self._get_connection() as conn:
            if overwrite:
                conn.execute(
                    "INSERT OR REPLACE INTO famous (name, embedding, category, registered_at) "
                    "VALUES (?, ?, ?, ?)",
                    (name, embedding_json, category, now),
                )
            else:
                conn.execute(
                    "INSERT INTO famous (name, embedding, category, registered_at) "
                    "VALUES (?, ?, ?, ?)",
                    (name, embedding_json, category, now),
                )

        self._famous_cache[name] = embedding
        logger.info("Famous person '%s' registered (category=%s).", name, category)
        return True

    def delete_famous(self, name: str) -> bool:
        """Remove a famous-person record."""
        if name not in self._famous_cache:
            return False
        with self._lock, self._get_connection() as conn:
            conn.execute("DELETE FROM famous WHERE name = ?", (name,))
        del self._famous_cache[name]
        logger.info("Famous person '%s' deleted.", name)
        return True

    def get_all_famous(self) -> Dict[str, List[float]]:
        """Return a shallow copy of the famous embedding cache."""
        return dict(self._famous_cache)

    def famous_exists(self, name: str) -> bool:
        """Return True if *name* is in the famous database."""
        return name in self._famous_cache

    # ------------------------------------------------------------------
    # Search (used by Recognizer)
    # ------------------------------------------------------------------

    def find_best_match(
        self,
        query_embedding: List[float],
        threshold: float = SIMILARITY_THRESHOLD,
    ) -> Tuple[Optional[str], float, str]:
        """
        Search both user and famous caches for the best cosine-similarity match.

        Search order:
          1. Custom user database  → face_type = 'known'
          2. Famous persons database → face_type = 'famous'

        Args:
            query_embedding: Embedding vector extracted from the live frame.
            threshold:       Minimum similarity required to declare a match.

        Returns:
            Tuple of (name, similarity_score, face_type).
            If no match is found, returns (None, best_score, 'unknown').
        """
        # Lazy import to avoid circular dependency
        from utils.face_utils import FaceUtils

        best_name: Optional[str] = None
        best_score: float = -1.0
        best_type: str = "unknown"

        # -- Search user database first --
        for name, embedding in self._user_cache.items():
            score = FaceUtils.cosine_similarity(query_embedding, embedding)
            if score > best_score:
                best_score = score
                if score >= threshold:
                    best_name = name
                    best_type = "known"

        if best_name:
            return best_name, best_score, best_type

        # -- Fallback: search famous database --
        for name, embedding in self._famous_cache.items():
            score = FaceUtils.cosine_similarity(query_embedding, embedding)
            if score > best_score:
                best_score = score
                if score >= threshold:
                    best_name = name
                    best_type = "famous"

        return best_name, best_score, best_type

    # ------------------------------------------------------------------
    # Statistics / introspection
    # ------------------------------------------------------------------

    def get_stats(self) -> Dict:
        """Return a summary dict of current database state."""
        return {
            "total_users": len(self._user_cache),
            "total_famous": len(self._famous_cache),
            "user_names": sorted(self._user_cache.keys()),
            "famous_names": sorted(self._famous_cache.keys()),
            "db_path": self.db_path,
        }
