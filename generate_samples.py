"""
generate_samples.py
-------------------
Creates synthetic floor images for end-to-end testing without requiring
real photos.

Images produced
---------------
  data/floors/floor_3_request.jpg  — empty hallway (ghost call)
  data/floors/floor_5_request.jpg  — hallway with a standing person silhouette

Run:
    python generate_samples.py
"""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FLOORS_DIR = Path(__file__).resolve().parent / "data" / "floors"
FLOORS_DIR.mkdir(parents=True, exist_ok=True)

W, H = 640, 480


def _draw_hallway(draw: ImageDraw.ImageDraw) -> None:
    """Draw a simple corridor perspective."""
    # Floor gradient — mid grey
    for y in range(H):
        shade = int(60 + 80 * (y / H))
        draw.line([(0, y), (W, y)], fill=(shade, shade - 5, shade - 10))

    # Ceiling strip
    draw.rectangle([0, 0, W, 80], fill=(50, 50, 60))

    # Left & right walls (trapezoid)
    draw.polygon([(0, 80), (200, 160), (200, H - 80), (0, H)], fill=(80, 80, 95))
    draw.polygon([(W, 80), (440, 160), (440, H - 80), (W, H)], fill=(80, 80, 95))

    # Back wall
    draw.rectangle([200, 160, 440, H - 80], fill=(110, 110, 125))

    # Elevator door outline
    draw.rectangle([270, 165, 370, H - 82], outline=(160, 140, 100), width=3)
    draw.line([(320, 165), (320, H - 82)], fill=(160, 140, 100), width=2)

    # Floor line
    draw.rectangle([0, H - 80, W, H], fill=(45, 42, 38))


def _draw_person(draw: ImageDraw.ImageDraw, cx: int, cy_base: int, scale: float = 1.0) -> None:
    """Draw a stylised human silhouette centred at (cx, cy_base)."""
    bh = int(130 * scale)   # body height
    bw = int(32 * scale)

    # Body
    draw.rectangle(
        [cx - bw // 2, cy_base - bh, cx + bw // 2, cy_base],
        fill=(40, 40, 50),
    )
    # Head
    r = int(22 * scale)
    draw.ellipse(
        [cx - r, cy_base - bh - 2 * r, cx + r, cy_base - bh],
        fill=(40, 40, 50),
    )
    # Arms
    aw = int(10 * scale)
    draw.rectangle(
        [cx - bw // 2 - aw, cy_base - bh + int(20 * scale),
         cx - bw // 2, cy_base - int(50 * scale)],
        fill=(40, 40, 50),
    )
    draw.rectangle(
        [cx + bw // 2, cy_base - bh + int(20 * scale),
         cx + bw // 2 + aw, cy_base - int(50 * scale)],
        fill=(40, 40, 50),
    )


def make_empty_hallway(path: Path) -> None:
    """Floor 3 — no people (ghost call)."""
    img = Image.new("RGB", (W, H), (100, 100, 110))
    draw = ImageDraw.Draw(img)
    _draw_hallway(draw)

    # Label
    draw.rectangle([0, H - 26, W, H], fill=(30, 30, 40))
    draw.text((8, H - 22), "Floor 3 — Empty Hallway (Ghost Call)", fill=(200, 200, 200))

    img.save(str(path), quality=95)
    print(f"  [GEN] Saved → {path}")


def make_person_hallway(path: Path) -> None:
    """Floor 5 — one person in ROI waiting (valid call)."""
    img = Image.new("RGB", (W, H), (100, 100, 110))
    draw = ImageDraw.Draw(img)
    _draw_hallway(draw)

    # Person standing in the waiting zone (ROI)
    _draw_person(draw, cx=310, cy_base=H - 82, scale=1.0)

    # Label
    draw.rectangle([0, H - 26, W, H], fill=(20, 50, 20))
    draw.text((8, H - 22), "Floor 5 — Person Waiting (Valid Call)", fill=(180, 230, 180))

    img.save(str(path), quality=95)
    print(f"  [GEN] Saved → {path}")


def generate_all() -> None:
    """Generate all synthetic floor sample images. Safe to call from other modules."""
    print("Generating synthetic floor images …")
    make_empty_hallway(FLOORS_DIR / "floor_3_request.jpg")
    make_person_hallway(FLOORS_DIR / "floor_5_request.jpg")
    print("Done — 2 images written to data/floors/")


if __name__ == "__main__":
    generate_all()
