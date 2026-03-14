# Elevator Ghost Call Prevention Prototype

A computer vision pipeline + elevator state machine that processes static floor images to distinguish real passenger calls from "ghost calls" (elevator summoned but no one is waiting).

---

## Quick Start

```powershell
# 1. Create and activate virtual environment
cd elevator_phantom_calls
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the simulation (generates sample images automatically if missing)
python run_simulation.py

# 4. Also run EDA analysis
python run_simulation.py --eda
```

Output files appear in `output/`:
| File | Description |
|------|-------------|
| `floor_3_bypass.png` | Annotated image — red ROI (ghost call) |
| `floor_5_stop.png` | Annotated image — green ROI (valid call) |
| `simulation_log.json` | Full machine-readable event log |
| `simulation_log.txt` | Human-readable console log |
| `eda_person_count.png` | Bar chart of persons per floor |
| `eda_confidence.png` | Confidence distribution box plot |
| `eda_centroids.png` | Centroid scatter plot |

---

## Project Structure

```
elevator_phantom_calls/
├── data/floors/             # Input floor images
├── src/
│   ├── dataset_loader.py    # Image ingestion & floor mapping
│   ├── eda_analysis.py      # YOLOv8 EDA + plots
│   ├── vision_model.py      # YOLOv8-nano wrapper + ROI masking
│   ├── elevator.py          # Elevator state machine
│   └── simulator.py         # Orchestration layer
├── output/                  # Annotated results
├── notebooks/               # Jupyter notebooks (optional)
├── generate_samples.py      # Synthetic image generator
├── run_simulation.py        # Main entry point
├── requirements.txt
└── README.md
```

---

## How to Add More Floor Images

### Automatic Discovery (recommended)

Place your image in `data/floors/` following this naming convention:

```
floor_<N>_request.<ext>
```

Examples:
```
data/floors/floor_2_request.jpg
data/floors/floor_7_request.png
```

`FloorDataset` auto-discovers them on startup. No code changes required.

### Manual Registration (arbitrary paths)

```python
from src.dataset_loader import FloorDataset

ds = FloorDataset()
ds.register_image(floor=9, path="C:/my_photos/lobby_cam.jpg")
```

---

## How to Configure the ROI Polygon

The ROI (Region of Interest) defines the "waiting zone" in front of the elevator doors. It is specified as a list of pixel `(x, y)` coordinates in `run_simulation.py`:

```python
ROI_POLYGON = [
    (200, 220),   # top-left
    (440, 220),   # top-right
    (440, 400),   # bottom-right
    (200, 400),   # bottom-left
]
```

**How to find the right coordinates for your images:**
1. Open your floor image in an image viewer and hover over the corners of the waiting zone.
2. Note the pixel coordinates.
3. Replace the values in `ROI_POLYGON`.

You can use a different ROI per floor by passing `roi_polygon` into `ScenarioConfig` or calling `vm.set_roi(...)` between floors in a custom `Simulator` subclass.

---

## How to Swap in Custom YOLO Weights

Train your own detector (e.g., fine-tuned on your building's camera footage) and export it as a `.pt` file. Then update **one line** in `run_simulation.py`:

```python
SCENARIO = ScenarioConfig(
    ...
    model_weights="path/to/your_custom_model.pt",   # ← change this
)
```

Or pass it directly to `VisionModel`:

```python
from src.vision_model import VisionModel
vm = VisionModel(weights="models/my_building_detector.pt", confidence=0.40)
```

The `weights` argument accepts:
- A filename (`"yolov8n.pt"`) — ultralytics downloads it automatically
- A relative path (`"models/fine_tuned.pt"`)
- An absolute path (`"C:/ml_models/elevator_v2.pt"`)

Available pre-trained YOLOv8 sizes (larger = more accurate, slower):

| Weights | Speed | mAP |
|---------|-------|-----|
| `yolov8n.pt` | Fastest | Lowest |
| `yolov8s.pt` | Fast | Medium |
| `yolov8m.pt` | Medium | Good |
| `yolov8l.pt` | Slow | Better |
| `yolov8x.pt` | Slowest | Best |

---

## How the State Machine Works

```
Elevator starts at Floor 1, direction=UP, queue=[3, 5]
    │
    ▼
Move to Floor 3 → pass floor_3_request.jpg to VisionModel
    │
    ├─ person centroid inside ROI? → YES → STOP, open doors, remove from queue
    └─ No person (or outside ROI)? → BYPASS (ghost call), remove from queue
    │
    ▼
Move to Floor 5 → pass floor_5_request.jpg to VisionModel
    └── (same logic)
    │
    ▼
Queue empty → direction = "idle"
```

---

## Extending the Scenario

Edit the `SCENARIO` block in `run_simulation.py`:

```python
SCENARIO = ScenarioConfig(
    start_floor=1,
    direction="up",
    call_queue=[2, 4, 6, 8],           # more floors
    roi_polygon=ROI_POLYGON,
    floor_images={
        2: "data/floors/floor_2_request.jpg",
        4: "data/floors/floor_4_request.jpg",
        6: "data/floors/floor_6_request.jpg",
        8: "data/floors/floor_8_request.jpg",
    },
    model_weights="yolov8n.pt",
)
```
