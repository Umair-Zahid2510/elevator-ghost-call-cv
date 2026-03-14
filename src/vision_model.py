"""
vision_model.py
---------------
YOLOv8-nano wrapper with configurable polygon ROI masking.

Usage:
    from src.vision_model import VisionModel
    vm = VisionModel()
    vm.set_roi([(100, 200), (400, 200), (400, 500), (100, 500)])
    occupied = vm.detect("data/floors/floor_5_request.jpg")
    vm.annotate("data/floors/floor_5_request.jpg", "output/floor_5_stop.png", stopped=True)
"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO


PERSON_CLASS_ID = 0          # COCO class 0 = person
DEFAULT_CONFIDENCE = 0.30    # minimum detection confidence


class VisionModel:
    """
    Lightweight YOLOv8-nano object detector with polygon ROI gate.

    Parameters
    ----------
    weights : str
        Path to a YOLO .pt weights file.  Defaults to 'yolov8n.pt' which
        ultralytics downloads automatically on first use (~6 MB).
    confidence : float
        Minimum detection confidence threshold (0–1).
    """

    def __init__(self, weights: str = "yolov8n.pt", confidence: float = DEFAULT_CONFIDENCE):
        self.model = YOLO(weights)
        self.confidence = confidence
        self._roi: np.ndarray | None = None   # shape (N, 1, 2), dtype int32

    # ------------------------------------------------------------------
    # ROI Management
    # ------------------------------------------------------------------

    def set_roi(self, polygon: list[tuple[int, int]]) -> None:
        """
        Define the waiting-zone polygon as pixel coordinates.

        Parameters
        ----------
        polygon : list of (x, y) tuples
            At least 3 points defining a closed polygon in pixel space.
        """
        pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
        self._roi = pts

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def detect(self, image_path: str | Path) -> bool:
        """
        Run inference on an image and return True if any person's centroid
        falls inside the configured ROI polygon.

        Parameters
        ----------
        image_path : str | Path
            Path to the floor image.

        Returns
        -------
        bool
            True  → person detected inside ROI  (elevator should STOP)
            False → no person in ROI             (ghost call → BYPASS)
        """
        image_path = Path(image_path)
        results = self.model(
            str(image_path),
            conf=self.confidence,
            verbose=False,
        )[0]

        boxes = results.boxes
        if boxes is None or len(boxes) == 0:
            return False

        # Filter to person class
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        xyxy    = boxes.xyxy.cpu().numpy()

        for cls_id, box in zip(cls_ids, xyxy):
            if cls_id != PERSON_CLASS_ID:
                continue
            cx = int((box[0] + box[2]) / 2)
            cy = int((box[1] + box[3]) / 2)

            if self._roi is None:
                # No ROI set — any person triggers a stop
                return True

            inside = cv2.pointPolygonTest(self._roi, (cx, cy), measureDist=False)
            if inside >= 0:   # 0 = on boundary, >0 = inside
                return True

        return False

    # ------------------------------------------------------------------
    # Annotation
    # ------------------------------------------------------------------

    def annotate(
        self,
        image_path: str | Path,
        output_path: str | Path,
        stopped: bool,
    ) -> Path:
        """
        Save an annotated copy of the image with:
          • ROI polygon — GREEN if elevator stopped, RED if bypassed
          • YOLO bounding boxes with class + confidence labels

        Parameters
        ----------
        image_path  : source image path
        output_path : destination to save the annotated image
        stopped     : True → green ROI, False → red ROI

        Returns
        -------
        Path to the saved annotated image.
        """
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")

        roi_color   = (0, 200, 0) if stopped else (0, 0, 220)   # BGR
        label_bg    = (0, 180, 0) if stopped else (0, 0, 200)
        decision    = "STOP" if stopped else "BYPASS"

        # Draw ROI polygon
        if self._roi is not None:
            overlay = img.copy()
            cv2.fillPoly(overlay, [self._roi], roi_color)
            cv2.addWeighted(overlay, 0.25, img, 0.75, 0, img)
            cv2.polylines(img, [self._roi], isClosed=True, color=roi_color, thickness=3)

        # Run inference again for annotation
        results = self.model(str(image_path), conf=self.confidence, verbose=False)[0]
        boxes = results.boxes
        if boxes is not None and len(boxes):
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            confs   = boxes.conf.cpu().numpy()
            xyxy    = boxes.xyxy.cpu().numpy().astype(int)
            names   = results.names

            for cls_id, conf, box in zip(cls_ids, confs, xyxy):
                x1, y1, x2, y2 = box
                color = (50, 200, 50) if cls_id == PERSON_CLASS_ID else (200, 200, 50)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                label = f"{names[cls_id]} {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
                cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
                cv2.putText(img, label, (x1 + 2, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

                # Draw centroid dot
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                cv2.circle(img, (cx, cy), 5, (255, 255, 0), -1)

        # Decision banner
        h, w = img.shape[:2]
        banner_h = 42
        cv2.rectangle(img, (0, h - banner_h), (w, h), label_bg, -1)
        cv2.putText(
            img,
            f"Decision: {decision}",
            (12, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
        )

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), img)
        return output_path
