"""
elevator.py
-----------
Elevator state machine.

Usage:
    from src.elevator import Elevator, SimulationEvent
    elev = Elevator(current_floor=1, direction="up", call_queue=[3, 5])
    events = elev.run(vision_model, dataset)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.vision_model import VisionModel
    from src.dataset_loader import FloorDataset


@dataclass
class SimulationEvent:
    """Recorded outcome for a single floor evaluation."""
    floor: int
    decision: str          # "STOP" or "BYPASS"
    reason: str            # human-readable explanation
    output_image: str = "" # path to annotated image (filled by simulator)

    def log_line(self) -> str:
        icon = "[STOP]  " if self.decision == "STOP" else "[BYPASS]"
        return f"  Floor {self.floor:>2} | {icon} | {self.reason}"


class Elevator:
    """
    Simple elevator state machine.

    State variables
    ---------------
    current_floor : int      -- physical floor the elevator is currently on
    direction     : str      -- "up" | "down" | "idle"
    call_queue    : list[int]-- floor numbers that have registered a call
    """

    def __init__(
        self,
        current_floor: int = 1,
        direction: str = "up",
        call_queue: list[int] | None = None,
    ):
        self.current_floor = current_floor
        self.direction = direction
        self.call_queue: list[int] = list(call_queue or [])
        self._events: list[SimulationEvent] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_call(self, floor: int) -> None:
        """Register a new floor call (does not duplicate)."""
        if floor not in self.call_queue:
            self.call_queue.append(floor)

    def step(self, vision_model: VisionModel, dataset: FloorDataset) -> SimulationEvent | None:
        """
        Process the next floor stop in direction order.

        Returns a SimulationEvent, or None if the queue is empty.
        Mutates self.current_floor, self.direction, self.call_queue.
        """
        if not self.call_queue:
            self.direction = "idle"
            return None

        # Pick the closest floor in the current direction (or reverse)
        target = self._next_target()
        self.call_queue.remove(target)

        print(f"\n  [>>] Moving | Floor {self.current_floor} -> Floor {target} ({self.direction})")
        self.current_floor = target

        # Ask vision model
        try:
            img_path = dataset.get_path(target)
            occupied = vision_model.detect(img_path)
        except KeyError:
            # No image registered for this floor -- treat as ghost call
            occupied = False
            reason = f"No image registered for floor {target} -> treated as ghost call"
            event = SimulationEvent(floor=target, decision="BYPASS", reason=reason)
            self._events.append(event)
            return event

        if occupied:
            decision = "STOP"
            reason = "Person detected inside ROI -> doors opening"
            print(f"         | [STOP] Doors OPEN at floor {target}")
        else:
            decision = "BYPASS"
            reason = "No person in ROI -> ghost call, bypassing"
            print(f"         | [SKIP] Ghost call at floor {target} -- bypassing")

        event = SimulationEvent(floor=target, decision=decision, reason=reason)
        self._events.append(event)

        # Update direction after queue changes
        self._update_direction()
        return event

    def run(self, vision_model: VisionModel, dataset: FloorDataset) -> list[SimulationEvent]:
        """
        Process all floors in the call queue until empty.
        Returns the full list of SimulationEvents.
        """
        while self.call_queue:
            self.step(vision_model, dataset)
        self.direction = "idle"
        return self._events

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _next_target(self) -> int:
        """Return the next floor to visit respecting current direction."""
        if self.direction == "up":
            above = [f for f in self.call_queue if f >= self.current_floor]
            if above:
                return min(above)
            # Nothing above -- reverse
            self.direction = "down"
            return max(self.call_queue)
        elif self.direction == "down":
            below = [f for f in self.call_queue if f <= self.current_floor]
            if below:
                return max(below)
            # Nothing below -- reverse
            self.direction = "up"
            return min(self.call_queue)
        else:
            # idle -- just pick nearest
            return min(self.call_queue, key=lambda f: abs(f - self.current_floor))

    def _update_direction(self) -> None:
        if not self.call_queue:
            self.direction = "idle"
        elif all(f > self.current_floor for f in self.call_queue):
            self.direction = "up"
        elif all(f < self.current_floor for f in self.call_queue):
            self.direction = "down"
        # else: mixed queue, keep current direction
