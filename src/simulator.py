"""
simulator.py
------------
Wires FloorDataset + VisionModel + Elevator together into a single
runnable scenario.

Usage (normally called from run_simulation.py, not directly):
    from src.simulator import Simulator, ScenarioConfig
"""

from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path

from src.dataset_loader import FloorDataset
from src.vision_model import VisionModel
from src.elevator import Elevator, SimulationEvent

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"


@dataclass
class ScenarioConfig:
    """
    Describes a complete simulation scenario.

    Fields
    ------
    start_floor   : int           -- where the elevator begins
    direction     : str           -- initial direction ("up" | "down" | "idle")
    call_queue    : list[int]     -- ordered list of floor calls
    roi_polygon   : list[tuple]   -- waiting-zone polygon in pixel coords
    floor_images  : dict[int,str] -- optional {floor: image_path} overrides
    model_weights : str           -- YOLO weights file path
    """
    start_floor: int = 1
    direction: str = "up"
    call_queue: list[int] = field(default_factory=list)
    roi_polygon: list[tuple[int, int]] = field(default_factory=list)
    floor_images: dict[int, str] = field(default_factory=dict)
    model_weights: str = "yolov8n.pt"


class Simulator:
    """
    Orchestrates a single simulation scenario end-to-end.

    Parameters
    ----------
    config : ScenarioConfig
    """

    def __init__(self, config: ScenarioConfig):
        self.config = config
        self._events: list[SimulationEvent] = []

    def run(self) -> list[SimulationEvent]:
        """
        Execute the full simulation:
          1. Load floor images.
          2. Configure VisionModel with ROI.
          3. Run Elevator state machine.
          4. Annotate and save output images.
          5. Return list of SimulationEvents.
        """
        cfg = self.config
        OUTPUT_DIR.mkdir(exist_ok=True)

        # 1. Dataset
        dataset = FloorDataset()
        for floor, img_path in cfg.floor_images.items():
            dataset.register_image(floor, img_path)

        # 2. Vision model
        vm = VisionModel(weights=cfg.model_weights)
        if cfg.roi_polygon:
            vm.set_roi(cfg.roi_polygon)

        # 3. Elevator
        elevator = Elevator(
            current_floor=cfg.start_floor,
            direction=cfg.direction,
            call_queue=list(cfg.call_queue),
        )

        # 4. Process queue with annotation
        while elevator.call_queue:
            event = elevator.step(vm, dataset)
            if event is None:
                break

            # Annotate output image
            try:
                img_path = dataset.get_path(event.floor)
                suffix = "stop" if event.decision == "STOP" else "bypass"
                out_img = OUTPUT_DIR / f"floor_{event.floor}_{suffix}.png"
                vm.annotate(img_path, out_img, stopped=(event.decision == "STOP"))
                event.output_image = str(out_img)
                print(f"         | [IMG] Annotated -> {out_img.name}")
            except (KeyError, FileNotFoundError) as exc:
                print(f"         | [WARN] Could not annotate floor {event.floor}: {exc}")

            self._events.append(event)

        elevator.direction = "idle"
        return self._events

    def print_summary(self) -> None:
        """Print a formatted summary table of all simulation events."""
        if not self._events:
            print("  (no events recorded)")
            return
        stops    = sum(1 for e in self._events if e.decision == "STOP")
        bypasses = sum(1 for e in self._events if e.decision == "BYPASS")
        print("\n" + "=" * 58)
        print(f"  {'Floor':<8}{'Decision':<10}Reason")
        print("=" * 58)
        for ev in self._events:
            icon = "[STOP]  " if ev.decision == "STOP" else "[BYPASS]"
            print(f"  {ev.floor:<8}{icon}  {ev.reason}")
        print("=" * 58)
        print(f"  Floors evaluated : {len(self._events)}")
        print(f"  Stops            : {stops}")
        print(f"  Bypasses (ghost) : {bypasses}")
        print("=" * 58)

    def save_log(self, path: Path | None = None) -> Path:
        """Save the simulation events as a JSON log file."""
        log_path = path or (OUTPUT_DIR / "simulation_log.json")
        payload = [
            {
                "floor": ev.floor,
                "decision": ev.decision,
                "reason": ev.reason,
                "output_image": ev.output_image,
            }
            for ev in self._events
        ]
        log_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return log_path
