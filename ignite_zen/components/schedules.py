from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from ignite.engine import Engine


@dataclass
class EventFilter:
    should_trigger: Callable[[int], bool]

    def __call__(self, engine: Engine, step: int) -> bool:
        return self.should_trigger(step)


class LogScaleScheduler:
    """Triggers at steps 10, 100, 1000, ..."""

    def __init__(self, base: float = 10.0, start_power: int = 1) -> None:
        self._base = base
        self._start_power = start_power
        self._current_power = start_power
        self._triggered: set[int] = set()

    def __call__(self, step: int) -> bool:
        if step <= 0:
            return False

        next_trigger = int(self._base ** self._current_power)
        if step >= next_trigger and step not in self._triggered:
            self._triggered.add(step)
            while int(self._base ** self._current_power) <= step:
                self._current_power += 1
            return True
        return False