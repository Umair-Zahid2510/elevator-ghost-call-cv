"""
run_simulation.py
-----------------
Top-level execution script.  Runs a full mock scenario and produces:
  • Step-by-step console output
  • Annotated output images in output/
  • output/simulation_log.json

Usage:
    python run_simulation.py             # run simulation
    python run_simulation.py --eda       # also run EDA analysis after simulation
"""

from __future__ import annotations
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.simulator import Simulator, ScenarioConfig
from src.dataset_loader import FloorDataset

OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# MOCK SCENARIO CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
#
# Elevator starts at Floor 1, moving UP.
# Call queue: [3, 5]
#   Floor 3 → floor_3_request.jpg (empty corridor  → ghost call → BYPASS)
#   Floor 5 → floor_5_request.jpg (person in ROI   → valid call → STOP)
#
# ROI polygon (pixel coords on a 640×480 image):
#   A rectangle representing the "waiting zone" in front of the elevator doors.
#   Adjust these values if you use different-resolution images.
#
ROI_POLYGON = [
    (200, 220),   # top-left
    (440, 220),   # top-right
    (440, 400),   # bottom-right
    (200, 400),   # bottom-left
]

SCENARIO = ScenarioConfig(
    start_floor=1,
    direction="up",
    call_queue=[3, 5],
    roi_polygon=ROI_POLYGON,
    floor_images={
        3: str(ROOT / "data" / "floors" / "floor_3_request.jpg"),
        5: str(ROOT / "data" / "floors" / "floor_5_request.jpg"),
    },
    model_weights="yolov8n.pt",
)


def _banner(text: str, char: str = "═", width: int = 58) -> None:
    print("\n" + char * width)
    print(f"  {text}")
    print(char * width)


def run() -> None:
    _banner("Elevator Ghost Call Prevention — Simulation")
    print(f"\n  Start floor  : {SCENARIO.start_floor}")
    print(f"  Direction    : {SCENARIO.direction.upper()}")
    print(f"  Call queue   : {SCENARIO.call_queue}")
    print(f"  ROI vertices : {SCENARIO.roi_polygon}")

    _banner("Running simulation …", char="─")
    t0 = time.perf_counter()

    sim = Simulator(SCENARIO)
    events = sim.run()

    elapsed = time.perf_counter() - t0

    sim.print_summary()

    # Save JSON log
    log_path = sim.save_log(OUTPUT_DIR / "simulation_log.json")
    print(f"\n  [LOG] Saved -> {log_path}")

    # Save plain-text console log
    txt_log = OUTPUT_DIR / "simulation_log.txt"
    lines = [
        "Elevator Ghost Call Prevention — Simulation Log",
        "=" * 55,
        f"Start floor : {SCENARIO.start_floor}",
        f"Direction   : {SCENARIO.direction.upper()}",
        f"Call queue  : {SCENARIO.call_queue}",
        "",
        "Results",
        "-" * 55,
    ]
    for ev in events:
        icon = "STOP  " if ev.decision == "STOP" else "BYPASS"
        lines.append(f"Floor {ev.floor:>2}: {icon} | {ev.reason}")
        if ev.output_image:
            lines.append(f"         Image -> {ev.output_image}")
    lines += [
        "",
        f"Elapsed time: {elapsed:.2f}s",
    ]
    txt_log.write_text("\n".join(lines), encoding="utf-8")
    print(f"  [LOG] Text log -> {txt_log}")
    print(f"\n  Completed in {elapsed:.2f}s\n")

    # Optional EDA pass
    if "--eda" in sys.argv:
        _banner("Running EDA Analysis …", char="─")
        from src.eda_analysis import run_eda, plot_person_count, plot_confidence, plot_centroids
        df = run_eda()
        if not df.empty:
            plot_person_count(df)
            plot_confidence(df)
            plot_centroids(df)
            print("\n  EDA plots saved to output/")


if __name__ == "__main__":
    # Ensure sample images exist before running
    floor3 = ROOT / "data" / "floors" / "floor_3_request.jpg"
    floor5 = ROOT / "data" / "floors" / "floor_5_request.jpg"
    if not floor3.exists() or not floor5.exists():
        print("[INFO] Sample images not found — generating them now …")
        from generate_samples import generate_all
        generate_all()

    run()
