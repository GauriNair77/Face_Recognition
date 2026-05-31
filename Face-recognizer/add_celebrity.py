"""
add_celebrity.py - One-command tool to add ANY celebrity to the recognition database.

This is the recommended way to add famous persons.  It handles everything:
  1. Downloads publicly licensed images from Wikimedia Commons for the person.
  2. Generates ArcFace embeddings from each image via InsightFace.
  3. Stores the averaged embedding in the SQLite famous-persons database.

The system works with ANY well-known public figure that has a Wikipedia article
with a freely licensed photo — actors, athletes, politicians, musicians, CEOs,
scientists, etc.

Usage:
  python add_celebrity.py "Taylor Swift"
  python add_celebrity.py "Cristiano Ronaldo"
  python add_celebrity.py "Barack Obama"
  python add_celebrity.py "Elon Musk"
  python add_celebrity.py "Scarlett Johansson"
  python add_celebrity.py "Lionel Messi" --count 15
  python add_celebrity.py "Jeff Bezos" --overwrite
  python add_celebrity.py --list              # list all celebrities in DB
  python add_celebrity.py --remove "Elon Musk"

How it works:
  - Queries the Wikipedia API for the person's infobox portrait.
  - Queries Wikimedia Commons for additional freely licensed photos.
  - Only downloads images with free/open licences (CC-BY, CC-BY-SA, PD, etc.).
  - Saves images + licence info to famous_database/<folder_name>/.
  - Registers the person in the face recognition database.

Notes:
  - Requires internet access for image download (first time only).
  - Needs up to ~500 MB of InsightFace model weights on first run.
  - Recognition accuracy depends on image quality and quantity; more images
    with clear, front-facing photos yield better results.
  - If a person is not recognised well, try: --overwrite --count 15

ETHICAL NOTE:
  Only use this for public figures with freely licensed Wikimedia images.
  See the ethics notice in README.md before deploying this system.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.resolve()))

from config import FAMOUS_IMAGES_DIR, setup_logging
from build_famous_db import register_single_famous, _folder_name_to_display
from fetch_famous_images import name_to_folder, folder_to_name
from utils.db_utils import DatabaseManager

logger = setup_logging("add_celebrity")


def add_celebrity(
    name: str,
    count: int = 10,
    overwrite: bool = False,
) -> bool:
    """
    Download images and register ANY celebrity in the face recognition database.

    Args:
        name:      Real name of the celebrity, e.g. 'Taylor Swift'.
                   Snake-case folder names also accepted, e.g. 'taylor_swift'.
        count:     Number of images to download (more = better accuracy).
        overwrite: Re-download images and overwrite existing DB record.

    Returns:
        True on success.
    """
    folder = name_to_folder(name)
    display = folder_to_name(folder)

    print(f"\n{'='*55}")
    print(f"  Adding celebrity: {display}")
    print(f"  Folder:  famous_database/{folder}/")
    print(f"  Images:  {count} (from Wikimedia Commons)")
    print(f"{'='*55}\n")

    # Pass target_count through by temporarily patching config for this run
    # (register_single_famous auto-downloads with default 10; for custom
    # count we call fetch_celebrity_images directly then register)
    from fetch_famous_images import fetch_celebrity_images

    person_dir = FAMOUS_IMAGES_DIR / folder
    person_dir.mkdir(parents=True, exist_ok=True)

    existing = (
        list(person_dir.glob("*.jpg")) +
        list(person_dir.glob("*.jpeg")) +
        list(person_dir.glob("*.png"))
    )

    if existing and not overwrite:
        print(f"[i] {len(existing)} images already in {person_dir}. Skipping download.")
        print(f"    Use --overwrite to re-fetch images.\n")
        img_files = existing
    else:
        print(f"[*] Downloading up to {count} images for '{display}'…\n")
        img_files = fetch_celebrity_images(name, target_count=count, overwrite=overwrite)

    if not img_files:
        print(f"\n[!] No images downloaded for '{display}'.")
        print(f"    Possible reasons:")
        print(f"      - No Wikipedia page found for this name.")
        print(f"      - No freely licensed images on Wikimedia Commons.")
        print(f"      - Network error.")
        print(f"\n    Tip: Try a different spelling, e.g. the full legal name.")
        return False

    print(f"\n[✓] {len(img_files)} images ready.")
    print(f"[*] Generating embeddings and registering '{display}'…\n")

    from register import Registrar
    registrar = Registrar()
    success = registrar.register_from_folder(
        name=display,
        folder_path=str(person_dir),
        overwrite=overwrite,
        is_famous=True,
        famous_category="celebrity",
    )

    if success:
        print(f"\n[✓] '{display}' successfully added to the famous-persons database!")
        print(f"    They will now be recognised in real-time by main.py.\n")
    else:
        print(f"\n[!] Registration failed for '{display}'.")
        print(f"    Check logs/face_recognition.log for details.\n")

    return success


def list_celebrities() -> None:
    """Print all celebrities currently in the famous-persons database."""
    db = DatabaseManager()
    stats = db.get_stats()
    famous_names = stats.get("famous_names", [])

    print(f"\n{'='*55}")
    print(f"  Celebrities in the recognition database  ({len(famous_names)} total)")
    print(f"{'='*55}")

    if not famous_names:
        print("  (none yet — add one with:  python add_celebrity.py \"Taylor Swift\")")
    else:
        for idx, name in enumerate(sorted(famous_names), 1):
            folder = name_to_folder(name)
            person_dir = FAMOUS_IMAGES_DIR / folder
            img_count = (
                len(list(person_dir.glob("*.jpg"))) +
                len(list(person_dir.glob("*.jpeg"))) +
                len(list(person_dir.glob("*.png")))
            ) if person_dir.exists() else 0
            print(f"  {idx:>3}. {name:<35} ({img_count} images)")

    print()


def remove_celebrity(name: str) -> bool:
    """Remove a celebrity from the database."""
    from fetch_famous_images import folder_to_name, name_to_folder
    folder = name_to_folder(name)
    display = folder_to_name(folder)

    db = DatabaseManager()
    success = db.delete_famous(display)
    if success:
        print(f"[✓] '{display}' removed from the database.")
        print(f"    Images in famous_database/{folder}/ were NOT deleted.")
        print(f"    Delete them manually if you want to free disk space.")
    else:
        # Try exact name as given
        success = db.delete_famous(name.strip())
        if success:
            print(f"[✓] '{name.strip()}' removed from the database.")
        else:
            print(f"[!] '{display}' not found in the database.")
            print(f"    Use --list to see all registered celebrities.")
    return success


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Add ANY celebrity to the face recognition database in one command.\n"
            "Downloads Wikimedia images automatically — no manual image sourcing needed."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Add any celebrity (just use their real name)
  python add_celebrity.py "Taylor Swift"
  python add_celebrity.py "Cristiano Ronaldo"
  python add_celebrity.py "Barack Obama"
  python add_celebrity.py "Scarlett Johansson"
  python add_celebrity.py "Sundar Pichai"

  # Download more images for better accuracy
  python add_celebrity.py "Lionel Messi" --count 20

  # Re-download and overwrite an existing entry
  python add_celebrity.py "Elon Musk" --overwrite

  # List all celebrities currently in the database
  python add_celebrity.py --list

  # Remove a celebrity from the database
  python add_celebrity.py --remove "Taylor Swift"
        """,
    )
    parser.add_argument(
        "name", nargs="?", default=None,
        help="Celebrity name, e.g. 'Taylor Swift'.",
    )
    parser.add_argument(
        "--count", type=int, default=10,
        help="Number of images to download (default: 10; more = better accuracy).",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Re-download images and overwrite existing database entry.",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List all celebrities currently in the database.",
    )
    parser.add_argument(
        "--remove", metavar="NAME",
        help="Remove a celebrity from the database (e.g. --remove 'Taylor Swift').",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.list:
        list_celebrities()
        sys.exit(0)

    if args.remove:
        success = remove_celebrity(args.remove)
        sys.exit(0 if success else 1)

    if not args.name:
        parser.print_help()
        print("\n[ERROR] Please provide a celebrity name.")
        print("  Example:  python add_celebrity.py \"Taylor Swift\"\n")
        sys.exit(1)

    success = add_celebrity(
        name=args.name,
        count=args.count,
        overwrite=args.overwrite,
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
