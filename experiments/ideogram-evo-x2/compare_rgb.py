"""Compare decoded RGB bytes from two locally generated image panels."""
import argparse
import json
from pathlib import Path

from PIL import Image


def rgb(path):
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != (1024, 1024):
            raise ValueError(f"Unexpected image format or dimensions in {path}")
        return image.tobytes()


def compare(stock, candidate):
    panel = Path(__file__).parent / "traces/reference-rgb.json"
    names = json.loads(panel.read_text())
    expected = {f"{case}{i}.png" for case, hashes in names.items() for i in range(len(hashes))}
    if len(expected) != 11:
        raise ValueError("Expected eleven reference image names")
    for folder in (stock, candidate):
        if {p.name for p in folder.glob("*.png")} != expected:
            raise ValueError(f"Incomplete or unexpected image panel in {folder}")
    for name in sorted(expected):
        if rgb(stock / name) != rgb(candidate / name):
            raise ValueError(f"Different RGB bytes for {name}")
    print(f"{candidate.name} matched stock for all 11 images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    compare(args.stock, args.candidate)
