"""
build_famous_db.py - Utility script to populate the famous-persons database.

No hardcoded list of persons — the system discovers whoever is in the
famous_database/ folder and registers them.

This script:
  1. (Optional) Auto-downloads publicly available Wikimedia images for each
     person if their image folder is empty.
  2. Scans the `famous_database/` folder for sub-directories.
  3. Each sub-directory name is treated as a person's name, and all images
     inside it are batch-registered in the famous database.

To add a new celebrity:
  # Recommended: use add_celebrity.py (does everything in one command)
  python add_celebrity.py "Taylor Swift"

  # Manual: create the folder then run this script
  mkdir famous_database/taylor_swift
  python build_famous_db.py --name taylor_swift

Folder naming convention  →  Display name
  taylor_swift              →  Taylor Swift
  cristiano_ronaldo         →  Cristiano Ronaldo
  (any_name_here)           →  Any Name Here

Usage:
  # Download images (auto) + register all persons in famous_database/
  python build_famous_db.py

  # Register a single person (downloads images if missing)
  python build_famous_db.py --name "Taylor Swift"

  # Re-download images and overwrite existing records
  python build_famous_db.py --overwrite

  # Register only (skip download, use existing images)
  python build_famous_db.py --no-download

ETHICAL NOTE:
  Only include public figures whose images are freely licensed on Wikimedia.
  Always respect applicable image copyright and privacy laws.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from config import FAMOUS_IMAGES_DIR, setup_logging
from fetch_famous_images import (
    download_famous_images,
    fetch_celebrity_images,
    folder_to_name,
    name_to_folder,
)
from register import Registrar

logger = setup_logging("build_famous_db")


def _folder_name_to_display(folder_name: str) -> str:
    """
    Convert a snake_case folder name to a Title Case display name.
    Example: 'taylor_swift' → 'Taylor Swift'
    """
    return folder_to_name(folder_name)


def register_all_famous(overwrite: bool = False, auto_download: bool = True) -> dict:
    """
    For each person folder in famous_database/:
      1. Auto-download images from Wikimedia if folder is empty (unless disabled).
      2. Register the person's averaged embedding in the database.

    Args:
        overwrite:      Replace existing database records if True.
        auto_download:  Download public images from Wikimedia if folder is empty.

    Returns:
        Dict summarising results: {'success': [...], 'failed': [...], 'skipped': [...]}.
    """
    registrar = Registrar()
    results = {"success": [], "failed": [], "skipped": []}

    # Collect all folder names from the famous_database/ directory
    known_folder_names: set = set()
    if FAMOUS_IMAGES_DIR.exists():
        for p in FAMOUS_IMAGES_DIR.iterdir():
            if p.is_dir() and not p.name.startswith("."):
                known_folder_names.add(p.name)

    if not known_folder_names:
        print(f"\n[!] No person folders found in: {FAMOUS_IMAGES_DIR}")
        print(f"[!] Add celebrities first: python add_celebrity.py \"Taylor Swift\"")
        return results

    print(f"\n[*] Processing {len(known_folder_names)} famous person(s)…\n")

    for folder_name in tqdm(sorted(known_folder_names), desc="Building famous DB", unit="person"):
        person_dir = FAMOUS_IMAGES_DIR / folder_name
        person_dir.mkdir(parents=True, exist_ok=True)

        # Check if we have images
        img_files = (
            list(person_dir.glob("*.jpg")) +
            list(person_dir.glob("*.jpeg")) +
            list(person_dir.glob("*.png"))
        )

        # Auto-download if no images exist
        if not img_files and auto_download:
            tqdm.write(f"  [*] No images found for '{folder_name}' — auto-downloading from Wikimedia…")
            try:
                dl_result = download_famous_images(folder_names=[folder_name], overwrite=False)
                img_files = (
                    list(person_dir.glob("*.jpg")) +
                    list(person_dir.glob("*.jpeg")) +
                    list(person_dir.glob("*.png"))
                )
                tqdm.write(f"  [→] Downloaded {dl_result.get(folder_name, 0)} images.")
            except Exception as exc:
                tqdm.write(f"  [!] Auto-download failed for '{folder_name}': {exc}")

        if not img_files:
            tqdm.write(f"  [SKIP] '{folder_name}' — no images available.")
            results["skipped"].append(folder_name)
            continue

        # All display names are auto-derived from folder name (no hardcoded config)
        display_name = _folder_name_to_display(folder_name)
        category = "celebrity"

        tqdm.write(f"  [*] Registering '{display_name}' ({len(img_files)} images)…")

        success = registrar.register_from_folder(
            name=display_name,
            folder_path=str(person_dir),
            overwrite=overwrite,
            is_famous=True,
            famous_category=category,
        )

        if success:
            results["success"].append(display_name)
        else:
            results["failed"].append(display_name)

    # Print summary
    print(f"\n{'='*50}")
    print(f"  Registration Summary")
    print(f"{'='*50}")
    print(f"  Successful : {len(results['success'])}  → {results['success']}")
    print(f"  Failed     : {len(results['failed'])}  → {results['failed']}")
    print(f"  Skipped    : {len(results['skipped'])}  → {results['skipped']}")
    print(f"{'='*50}\n")

    return results


def register_single_famous(
    name: str,
    overwrite: bool = False,
    auto_download: bool = True,
) -> bool:
    """
    Register a single famous person by name or folder name.
    Auto-downloads images from Wikimedia if the folder is empty.

    Args:
        name:          Celebrity name (e.g. 'Taylor Swift') OR folder name
                       (e.g. 'taylor_swift') — both are accepted.
        overwrite:     Replace existing record if True.
        auto_download: Download public images if folder is empty.

    Returns:
        True on success.
    """
    registrar = Registrar()
    folder_name = name_to_folder(name)
    display_name = _folder_name_to_display(folder_name)
    person_dir = FAMOUS_IMAGES_DIR / folder_name
    person_dir.mkdir(parents=True, exist_ok=True)

    img_files = (
        list(person_dir.glob("*.jpg")) +
        list(person_dir.glob("*.jpeg")) +
        list(person_dir.glob("*.png"))
    )

    if not img_files and auto_download:
        print(f"\n[*] No images found for '{display_name}' — downloading from Wikimedia…")
        try:
            downloaded = fetch_celebrity_images(name, overwrite=False)
            img_files = (
                list(person_dir.glob("*.jpg")) +
                list(person_dir.glob("*.jpeg")) +
                list(person_dir.glob("*.png"))
            )
            print(f"[→] Downloaded {len(downloaded)} images.")
        except Exception as exc:
            print(f"[!] Auto-download failed: {exc}")

    if not img_files:
        print(f"[ERROR] No images available for '{display_name}'. Registration aborted.")
        return False

    print(f"\n[*] Registering '{display_name}' from {person_dir} ({len(img_files)} images)…")
    return registrar.register_from_folder(
        name=display_name,
        folder_path=str(person_dir),
        overwrite=overwrite,
        is_famous=True,
        famous_category="celebrity",
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build / update the famous-persons face database.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Add a brand-new celebrity (download images + register) — recommended
  python add_celebrity.py "Taylor Swift"

  # Register all persons already in famous_database/ (auto-downloads if needed)
  python build_famous_db.py

  # Register one person by name or folder name
  python build_famous_db.py --name "Taylor Swift"
  python build_famous_db.py --name taylor_swift

  # Re-download images and overwrite existing DB records
  python build_famous_db.py --overwrite

  # Register only using existing images (skip download)
  python build_famous_db.py --no-download

  # List available folders without registering
  python build_famous_db.py --list
        """,
    )
    parser.add_argument(
        "--name", default=None,
        help="Celebrity name (e.g. 'Taylor Swift') or folder name (e.g. 'taylor_swift')."
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Overwrite existing database records and re-download images."
    )
    parser.add_argument(
        "--no-download", action="store_true",
        help="Skip auto-download; use only images already present locally."
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List available person folders without registering."
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    auto_dl = not args.no_download

    if args.list:
        print(f"\nCelebrities in {FAMOUS_IMAGES_DIR}:")
        if FAMOUS_IMAGES_DIR.exists():
            folders = sorted(
                p for p in FAMOUS_IMAGES_DIR.iterdir()
                if p.is_dir() and not p.name.startswith(".")
            )
            if folders:
                for p in folders:
                    imgs = len(list(p.glob("*.jpg"))) + len(list(p.glob("*.png")))
                    print(f"  {p.name:<30} → '{_folder_name_to_display(p.name)}'  ({imgs} images)")
            else:
                print("  (none yet — use: python add_celebrity.py \"Taylor Swift\")")
        sys.exit(0)

    if args.name:
        success = register_single_famous(args.name, overwrite=args.overwrite, auto_download=auto_dl)
        sys.exit(0 if success else 1)
    else:
        register_all_famous(overwrite=args.overwrite, auto_download=auto_dl)


if __name__ == "__main__":
    main()
