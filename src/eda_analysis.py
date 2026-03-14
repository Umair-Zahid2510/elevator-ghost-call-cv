"""
eda_analysis.py
---------------
Runs YOLOv8-nano over all registered floor images and generates descriptive
statistics + seaborn/matplotlib visualisation plots saved to output/.

Run directly:
    python src/eda_analysis.py
"""

import sys
from pathlib import Path

# Allow running as a script from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless backend
import matplotlib.pyplot as plt
import seaborn as sns
from ultralytics import YOLO

from src.dataset_loader import FloorDataset

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# seaborn theme
sns.set_theme(style="darkgrid", palette="muted")
PERSON_CLASS_ID = 0   # COCO class 0 = person


def run_eda(floors_dir: str | Path | None = None) -> pd.DataFrame:
    """Run YOLOv8-nano over all floor images and return a stats DataFrame."""
    ds = FloorDataset(**({"floors_dir": floors_dir} if floors_dir else {}))
    if not ds.available_floors():
        print("[EDA] No floor images found. Run generate_samples() first.")
        return pd.DataFrame()

    model = YOLO("yolov8n.pt")
    records = []

    for floor in ds.available_floors():
        img_path = ds.get_path(floor)
        img = ds.load_image(floor)
        h, w = img.shape[:2]

        results = model(str(img_path), verbose=False)[0]
        boxes = results.boxes

        # Filter to person class only
        person_mask = boxes.cls.cpu().numpy() == PERSON_CLASS_ID
        person_boxes = boxes.xyxy.cpu().numpy()[person_mask]
        person_conf  = boxes.conf.cpu().numpy()[person_mask]

        person_count = len(person_boxes)

        for i, (box, conf) in enumerate(zip(person_boxes, person_conf)):
            x1, y1, x2, y2 = box
            cx = (x1 + x2) / 2.0 / w   # normalised centroid X
            cy = (y1 + y2) / 2.0 / h   # normalised centroid Y
            area = (x2 - x1) * (y2 - y1) / (w * h)  # normalised area
            records.append({
                "floor": floor,
                "person_index": i,
                "confidence": float(conf),
                "centroid_x_norm": cx,
                "centroid_y_norm": cy,
                "bbox_area_norm": area,
                "person_count": person_count,
            })

        # If no people, still add a row so the floor appears in charts
        if person_count == 0:
            records.append({
                "floor": floor,
                "person_index": None,
                "confidence": None,
                "centroid_x_norm": None,
                "centroid_y_norm": None,
                "bbox_area_norm": None,
                "person_count": 0,
            })

        print(f"  Floor {floor:>2}: {person_count} person(s) detected")

    df = pd.DataFrame(records)
    print(f"\n[EDA] Full stats:\n{df.to_string(index=False)}\n")
    return df


def plot_person_count(df: pd.DataFrame) -> Path:
    """Bar chart -- person count per floor."""
    summary = df.groupby("floor")["person_count"].first().reset_index()

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(
        summary["floor"].astype(str),
        summary["person_count"],
        color=sns.color_palette("muted"),
        edgecolor="white",
        linewidth=0.8,
    )
    for bar, val in zip(bars, summary["person_count"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.05,
            str(val),
            ha="center", va="bottom", fontsize=10, fontweight="bold",
        )
    ax.set_xlabel("Floor", fontsize=12)
    ax.set_ylabel("Person Count", fontsize=12)
    ax.set_title("Detected Person Count per Floor", fontsize=14, fontweight="bold")
    ax.set_ylim(0, summary["person_count"].max() + 1)
    plt.tight_layout()
    out = OUTPUT_DIR / "eda_person_count.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[EDA] Saved -> {out}")
    return out


def plot_confidence(df: pd.DataFrame) -> Path:
    """Box plot -- confidence score distribution per floor (persons only)."""
    person_df = df.dropna(subset=["confidence"])
    if person_df.empty:
        print("[EDA] No person detections to plot confidence for.")
        return None

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(
        data=person_df, x="floor", y="confidence",
        palette="muted", linewidth=1.2, ax=ax,
    )
    ax.set_xlabel("Floor", fontsize=12)
    ax.set_ylabel("Confidence Score", fontsize=12)
    ax.set_title("Person Detection Confidence per Floor", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    out = OUTPUT_DIR / "eda_confidence.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[EDA] Saved -> {out}")
    return out


def plot_centroids(df: pd.DataFrame) -> Path:
    """Scatter plot -- normalised centroid positions across all floors."""
    person_df = df.dropna(subset=["centroid_x_norm"])
    if person_df.empty:
        print("[EDA] No person detections to plot centroids for.")
        return None

    fig, ax = plt.subplots(figsize=(6, 5))
    scatter = ax.scatter(
        person_df["centroid_x_norm"],
        person_df["centroid_y_norm"],
        c=person_df["floor"].astype("category").cat.codes,
        cmap="tab10",
        s=person_df["confidence"].fillna(0.5) * 200,
        alpha=0.8,
        edgecolors="white",
        linewidth=0.6,
    )
    # Legend by floor
    floors = person_df["floor"].unique()
    cmap = plt.cm.get_cmap("tab10", len(floors))
    handles = [
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=cmap(i), markersize=8, label=f"Floor {f}")
        for i, f in enumerate(sorted(floors))
    ]
    ax.legend(handles=handles, title="Floor", loc="upper right", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.invert_yaxis()
    ax.set_xlabel("Normalised X", fontsize=11)
    ax.set_ylabel("Normalised Y", fontsize=11)
    ax.set_title("Person Centroid Positions (normalised image space)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = OUTPUT_DIR / "eda_centroids.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[EDA] Saved -> {out}")
    return out


if __name__ == "__main__":
    print("=" * 55)
    print("  Elevator Ghost Call -- EDA Analysis")
    print("=" * 55)
    df = run_eda()
    if not df.empty:
        plot_person_count(df)
        plot_confidence(df)
        plot_centroids(df)
        print("\n[EDA] All plots saved to output/")
    else:
        print("[EDA] No data to plot. Generate sample images first.")
