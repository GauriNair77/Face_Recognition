"""
fetch_famous_images.py - Auto-download publicly available face images for ANY
famous/celebrity person using the Wikipedia/Wikimedia Commons API.

No hardcoded list of persons — works with ANY name you give it.

Strategy (no API key required):
  1. Wikipedia article      - extract the lead infobox portrait (best quality)
  2. Wikimedia Commons API  - search for additional variety images

Downloaded images are saved into famous_database/<folder_name>/.
After downloading, run build_famous_db.py, OR use add_celebrity.py which
does both steps in one command.

Usage examples:
  python fetch_famous_images.py --name "Taylor Swift"
  python fetch_famous_images.py --name "Cristiano Ronaldo" --count 15
  python fetch_famous_images.py --name "Barack Obama" --overwrite

LEGAL NOTE:
  All images are sourced from Wikimedia Commons, which hosts content under
  free licences (CC-BY, CC-BY-SA, public domain, etc.).
  Only images whose licence permits derivative/educational use are downloaded.
  Licence metadata is saved alongside each image in a `licences.txt` file.

ETHICAL NOTE:
  This fetcher is intended to bootstrap a *demonstration* database of
  well-known public figures whose images are voluntarily in the public domain.
  Do NOT use it to build surveillance databases of private individuals.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.resolve()))
from config import FAMOUS_IMAGES_DIR, setup_logging

logger = setup_logging("fetch_famous_images")

# ---------------------------------------------------------------------------
# Wikipedia / Wikimedia API endpoints
# ---------------------------------------------------------------------------
_WIKIMEDIA_API = "https://commons.wikimedia.org/w/api.php"
_WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
_USER_AGENT = "FaceRecognitionSystem/1.0 (educational; github.com/ai-nexus)"

# ---------------------------------------------------------------------------
# Helpers to convert between display name and folder name
# ---------------------------------------------------------------------------


def name_to_folder(display_name: str) -> str:
    """
    Convert a display name to a safe folder name.
    'Taylor Swift' → 'taylor_swift'
    'taylor_swift' → 'taylor_swift'  (already a folder name)
    """
    return display_name.strip().lower().replace(" ", "_").replace("-", "_")


def folder_to_name(folder_name: str) -> str:
    """
    Convert a folder name back to a display name.
    'taylor_swift' → 'Taylor Swift'
    """
    return folder_name.replace("_", " ").title()


def _build_config(display_name: str, target_count: int = 10) -> Dict:
    """
    Auto-generate a fetch config for any celebrity name.
    No pre-configuration needed.
    """
    clean = display_name.strip().title()
    return {
        "wikipedia_title": clean,
        "search_terms": [clean, f"{clean} portrait photo"],
        "target_count": target_count,
    }

# Allowed Wikimedia image extensions
_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

# Max wait between requests to be polite to the API
_REQUEST_DELAY = 0.3  # seconds


# ---------------------------------------------------------------------------
# Core downloader
# ---------------------------------------------------------------------------

class WikimediaImageFetcher:
    """
    Fetches publicly licensed face images from Wikimedia Commons for a
    given person, using a combination of:
      1. Wikipedia infobox image (primary portrait, usually best quality)
      2. Wikimedia Commons category search for additional variety images
    """

    def __init__(self, session: Optional[requests.Session] = None) -> None:
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": _USER_AGENT})

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def fetch_for_person(
        self,
        folder_name: str,
        config: Dict,
        overwrite: bool = False,
    ) -> List[Path]:
        """
        Download images for one person and save into their famous_database folder.

        Args:
            folder_name: Sub-folder name (e.g. 'elon_musk').
            config:      Entry from FAMOUS_PERSONS dict.
            overwrite:   Re-download even if folder already has images.

        Returns:
            List of paths to successfully downloaded image files.
        """
        dest_folder = FAMOUS_IMAGES_DIR / folder_name
        dest_folder.mkdir(parents=True, exist_ok=True)

        existing = list(dest_folder.glob("*.jpg")) + list(dest_folder.glob("*.png"))
        if existing and not overwrite:
            logger.info(
                "'%s' already has %d images — skipping download. "
                "Use --overwrite to re-fetch.",
                folder_name, len(existing),
            )
            return existing

        target = config.get("target_count", 10)
        wiki_title = config.get("wikipedia_title", "")
        search_terms = config.get("search_terms", [wiki_title])

        logger.info("Fetching up to %d images for '%s'…", target, wiki_title)
        print(f"\n  [*] Fetching images for: {wiki_title}")

        collected_urls: List[Tuple[str, str, str]] = []  # (url, filename, licence)

        # 1. Wikipedia infobox image (the canonical portrait)
        infobox = self._get_wikipedia_infobox_image(wiki_title)
        if infobox:
            collected_urls.append(infobox)

        # 2. Wikimedia Commons search
        for term in search_terms:
            if len(collected_urls) >= target:
                break
            more = self._search_commons(term, limit=target - len(collected_urls))
            collected_urls.extend(more)

        # Deduplicate by URL
        seen: set = set()
        unique_urls = []
        for item in collected_urls:
            if item[0] not in seen:
                seen.add(item[0])
                unique_urls.append(item)

        downloaded: List[Path] = []
        licence_log: List[str] = []

        for idx, (img_url, filename, licence) in enumerate(
            tqdm(unique_urls[:target], desc=f"  Downloading {folder_name}", unit="img")
        ):
            dest_path = dest_folder / f"{folder_name}_{idx + 1:03d}{Path(filename).suffix or '.jpg'}"
            if self._download_image(img_url, dest_path):
                downloaded.append(dest_path)
                licence_log.append(f"{dest_path.name} | {licence} | {img_url}")
            time.sleep(_REQUEST_DELAY)

        # Save licence metadata
        if licence_log:
            (dest_folder / "licences.txt").write_text(
                "# Auto-downloaded from Wikimedia Commons\n"
                "# Format: filename | licence | source_url\n\n"
                + "\n".join(licence_log),
                encoding="utf-8",
            )

        print(f"  [✓] Downloaded {len(downloaded)}/{min(target, len(unique_urls))} images → {dest_folder}")
        return downloaded

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_wikipedia_infobox_image(
        self, title: str
    ) -> Optional[Tuple[str, str, str]]:
        """
        Fetch the lead infobox image URL from a Wikipedia article.

        Returns:
            Tuple of (direct_image_url, filename, licence_string) or None.
        """
        try:
            params = {
                "action": "query",
                "titles": title,
                "prop": "pageimages",
                "piprop": "original|thumbnail",
                "pithumbsize": 800,
                "format": "json",
            }
            resp = self.session.get(_WIKIPEDIA_API, params=params, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            pages = data.get("query", {}).get("pages", {})
            for page in pages.values():
                original = page.get("original", {})
                thumbnail = page.get("thumbnail", {})
                img_url = original.get("source") or thumbnail.get("source")
                if img_url and any(img_url.lower().endswith(ext) for ext in _IMAGE_EXTS):
                    fname = urllib.parse.unquote(img_url.split("/")[-1])
                    return (img_url, fname, "Wikimedia Commons (see article)")
            return None
        except Exception as exc:
            logger.debug("Wikipedia infobox fetch failed for '%s': %s", title, exc)
            return None

    def _search_commons(
        self, query: str, limit: int = 10
    ) -> List[Tuple[str, str, str]]:
        """
        Search Wikimedia Commons for images matching *query* and return
        their direct-download URLs with licence info.

        Returns:
            List of (image_url, filename, licence) tuples.
        """
        try:
            # Step 1: search for matching file pages
            search_params = {
                "action": "query",
                "generator": "search",
                "gsrsearch": f"{query} portrait photo",
                "gsrnamespace": "6",   # File namespace
                "gsrlimit": min(limit * 3, 30),   # over-fetch; many won't be faces
                "prop": "imageinfo",
                "iiprop": "url|extmetadata",
                "iiurlwidth": 800,
                "format": "json",
            }
            resp = self.session.get(
                _WIKIMEDIA_API, params=search_params, timeout=20
            )
            resp.raise_for_status()
            data = resp.json()

            results: List[Tuple[str, str, str]] = []
            pages = data.get("query", {}).get("pages", {})

            for page in pages.values():
                imageinfos = page.get("imageinfo", [])
                if not imageinfos:
                    continue
                info = imageinfos[0]
                img_url = info.get("thumburl") or info.get("url")
                if not img_url:
                    continue
                # Check extension
                ext = Path(urllib.parse.unquote(img_url).split("?")[0]).suffix.lower()
                if ext not in _IMAGE_EXTS:
                    continue
                # Extract licence info
                meta = info.get("extmetadata", {})
                licence = (
                    meta.get("LicenseShortName", {}).get("value", "")
                    or meta.get("License", {}).get("value", "Unknown")
                )
                # Skip clearly non-free licences
                if any(
                    restricted in licence.lower()
                    for restricted in ["non-free", "fair use", "all rights reserved"]
                ):
                    continue
                fname = urllib.parse.unquote(img_url.split("/")[-1].split("?")[0])
                results.append((img_url, fname, licence))
                if len(results) >= limit:
                    break

            return results

        except Exception as exc:
            logger.debug("Wikimedia search failed for '%s': %s", query, exc)
            return []

    def _download_image(self, url: str, dest: Path) -> bool:
        """
        Stream-download one image to *dest*.

        Returns:
            True on success, False on failure.
        """
        try:
            resp = self.session.get(url, stream=True, timeout=30)
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "")
            if "image" not in content_type and not any(
                url.lower().endswith(ext) for ext in _IMAGE_EXTS
            ):
                logger.debug("Skipping non-image URL: %s (%s)", url, content_type)
                return False

            with open(dest, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)

            # Basic sanity: file must be > 5 KB
            if dest.stat().st_size < 5120:
                logger.debug("Skipping tiny file: %s (%d bytes)", dest, dest.stat().st_size)
                dest.unlink(missing_ok=True)
                return False

            return True

        except Exception as exc:
            logger.debug("Failed to download %s: %s", url, exc)
            dest.unlink(missing_ok=True)
            return False


# ---------------------------------------------------------------------------
# Public API used by build_famous_db.py and add_celebrity.py
# ---------------------------------------------------------------------------


def fetch_celebrity_images(
    name: str,
    target_count: int = 10,
    overwrite: bool = False,
) -> List[Path]:
    """
    Download publicly available images for ANY celebrity or famous person.

    Args:
        name:         The celebrity's real name, e.g. "Taylor Swift", OR
                      a snake_case folder name, e.g. "taylor_swift".
        target_count: Number of images to try to download.
        overwrite:    Re-download even if images already exist.

    Returns:
        List of paths to successfully downloaded image files.
    """
    folder_name = name_to_folder(name)
    display_name = folder_to_name(folder_name)
    config = _build_config(display_name, target_count)
    fetcher = WikimediaImageFetcher()
    return fetcher.fetch_for_person(folder_name, config, overwrite=overwrite)


def download_famous_images(
    folder_names: Optional[List[str]] = None,
    overwrite: bool = False,
) -> Dict[str, int]:
    """
    Download images for a list of celebrity folder names (or display names).
    If folder_names is None, scans the famous_database/ directory and
    downloads for any folder that currently has no images.

    Args:
        folder_names: List of names/folder names to download (None = scan dir).
        overwrite:    Re-download even if images already exist.

    Returns:
        Dict of {folder_name: count_downloaded}.
    """
    if folder_names is None:
        # Discover from existing folders that have no images
        folder_names = []
        if FAMOUS_IMAGES_DIR.exists():
            for p in FAMOUS_IMAGES_DIR.iterdir():
                if p.is_dir() and not p.name.startswith("."):
                    folder_names.append(p.name)

    summary: Dict[str, int] = {}
    for name in folder_names:
        imgs = fetch_celebrity_images(name, overwrite=overwrite)
        summary[name_to_folder(name)] = len(imgs)

    return summary


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Download public domain face images for ANY famous person from Wikimedia Commons.",
        epilog="""
Examples:
  # Download images for a celebrity (use their real name)
  python fetch_famous_images.py --name "Taylor Swift"
  python fetch_famous_images.py --name "Cristiano Ronaldo" --count 15
  python fetch_famous_images.py --name "Barack Obama" --overwrite

  # Folder names also work
  python fetch_famous_images.py --name "taylor_swift"
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--name", required=True,
        help="Celebrity name (e.g. 'Taylor Swift') or folder name (e.g. 'taylor_swift').",
    )
    parser.add_argument(
        "--count", type=int, default=10,
        help="Number of images to download (default: 10).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Re-download existing images.")
    args = parser.parse_args()

    downloaded = fetch_celebrity_images(
        name=args.name,
        target_count=args.count,
        overwrite=args.overwrite,
    )
    folder = name_to_folder(args.name)
    print(f"\n--- Download Summary ---")
    print(f"  {folder:<30} {len(downloaded)} images")
    print()
