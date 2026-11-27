import unittest

from src.elevator import Elevator


class _StubVision:
    def __init__(self, occupied_floors: set[str]):
        self.occupied_floors = occupied_floors

    def detect(self, img_path: str) -> bool:
        return img_path in self.occupied_floors


class _StubDataset:
    def __init__(self, paths: dict[int, str]):
        self.paths = paths

    def get_path(self, floor: int) -> str:
        return self.paths[floor]


class TestElevatorStateMachine(unittest.TestCase):
    def test_direction_order_stop_bypass_and_missing_floor(self):
        elev = Elevator(current_floor=4, direction="up", call_queue=[2, 5, 7])
        dataset = _StubDataset({5: "f5", 2: "f2"})  # floor 7 missing -> KeyError -> BYPASS
        vision = _StubVision({"f5"})

        events = elev.run(vision, dataset)

        self.assertEqual([(e.floor, e.decision) for e in events], [
            (5, "STOP"),
            (7, "BYPASS"),
            (2, "BYPASS"),
        ])
        self.assertEqual(elev.direction, "idle")
        self.assertEqual(elev.call_queue, [])


if __name__ == "__main__":
    unittest.main()
