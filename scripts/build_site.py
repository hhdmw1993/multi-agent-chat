"""Assemble a standalone GitHub Pages site in a new directory."""

from pathlib import Path
from shutil import copyfile
import argparse

ROOT = Path(__file__).resolve().parents[1]

# Share the app artwork and README media without publishing the repository tree.
FILES = {
    "index.html": "site/index.html",
    "try.html": "site/try.html",
    "try.css": "site/try.css",
    "try.js": "site/try.js",
    "example.js": "frontend/example.js",
    "mark.svg": "site/mark.svg",
    "style.css": "site/style.css",
    "site.js": "site/site.js",
    "demo-poster.jpg": "site/demo-poster.jpg",
    "art.js": "frontend/art.js",
    "media/multi-chat.mp4": "docs/media/multi-chat.mp4",
    "media/multi-chat-cover.jpg": "docs/media/multi-chat-cover.jpg",
}


def build(destination):
    destination.mkdir(parents=True, exist_ok=False)
    for name, source in FILES.items():
        path = ROOT / source
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Expected a regular file at {source}")
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(path, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New, empty output directory")
    build(parser.parse_args().destination)
