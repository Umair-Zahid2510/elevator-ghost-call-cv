"""
dataset_loader.py
-----------------
Ingests floor images from data/floors/ and maps them to floor numbers.

Naming convention: floor_<N>_request.<ext>  (e.g. floor_3_request.jpg)

Usage:
    from src.dataset_loader import FloorDataset
    ds = FloorDataset()
    img = ds.load_image(3)          # returns BGR np.ndarray
    ds.register_image(7, "path/to/floor7.jpg")  # manual mapping
"""

import re
import cv2
import numpy as np
from pathlib import Path


FLOORS_DIR = Path(__file__).resolve().parent.parent / "data" / "floors"
_FLOOR_PATTERN = re.compile(r"floor_(\d+)_request\.(jpg|jpeg|png|bmp|webp)$", re.IGNORECASE)


class FloorDataset:
    """Manages the mapping of floor numbers to image file paths."""

    def __init__(self, floors_dir: str | Path = FLOORS_DIR):
        self.floors_dir = Path(floors_dir)
        self._floor_map: dict[int, Path] = {}
        self._scan()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register_image(self, floor: int, path: str | Path) -> None:
        """Manually map an arbitrary image path to a floor number."""
        self._floor_map[floor] = Path(path)

    def load_image(self, floor: int) -> np.ndarray:
        """Return the BGR image array for the requested floor."""
        path = self.get_path(floor)
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Could not read image for floor {floor}: {path}")
        return img

    def get_path(self, floor: int) -> Path:
        """Return the Path object for the requested floor."""
        if floor not in self._floor_map:
            raise KeyError(
                f"Floor {floor} not found. Available floors: {sorted(self._floor_map)}"
            )
        return self._floor_map[floor]

    def available_floors(self) -> list[int]:
        """Return sorted list of registered floor numbers."""
        return sorted(self._floor_map.keys())

    def summary(self) -> None:
        """Print a summary table of registered floors and their image paths."""
        print(f"\n{'Floor':<8}{'Path'}")
        print("-" * 60)
        for floor in self.available_floors():
            print(f"{floor:<8}{self._floor_map[floor]}")
        print()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _scan(self) -> None:
        """Auto-discover images following the naming convention."""
        if not self.floors_dir.exists():
            return
        for file in self.floors_dir.iterdir():
            m = _FLOOR_PATTERN.match(file.name)
            if m:
                floor_num = int(m.group(1))
                self._floor_map[floor_num] = file
