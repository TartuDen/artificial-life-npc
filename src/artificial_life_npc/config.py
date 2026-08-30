"""Configuration for the deterministic simulation core."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class WorldConfig:
    """Parameters used to construct a single world.

    All distance and energy values are expressed in simulation units. Movement
    cost is the energy charged for a full-strength action during one step.
    """

    width: float = 100.0
    height: float = 100.0
    food_count: int = 8
    food_radius: float = 1.0
    organism_radius: float = 2.0
    movement_speed: float = 2.0
    max_energy: float = 100.0
    initial_energy: float = 50.0
    base_energy_decay: float = 0.1
    movement_energy_cost: float = 0.05
    food_energy_gain: float = 15.0
    seed: int = 12345
    spawn_attempts: int = 1_000

    def __post_init__(self) -> None:
        positive_values = {
            "width": self.width,
            "height": self.height,
            "food_radius": self.food_radius,
            "organism_radius": self.organism_radius,
            "movement_speed": self.movement_speed,
            "max_energy": self.max_energy,
            "initial_energy": self.initial_energy,
            "food_energy_gain": self.food_energy_gain,
        }
        for name, value in positive_values.items():
            self._require_finite(name, value)
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero")

        non_negative_values = {
            "base_energy_decay": self.base_energy_decay,
            "movement_energy_cost": self.movement_energy_cost,
        }
        for name, value in non_negative_values.items():
            self._require_finite(name, value)
            if value < 0:
                raise ValueError(f"{name} must not be negative")

        if isinstance(self.food_count, bool) or not isinstance(self.food_count, int):
            raise TypeError("food_count must be an integer")
        if self.food_count < 0:
            raise ValueError("food_count must not be negative")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer")
        if isinstance(self.spawn_attempts, bool) or not isinstance(self.spawn_attempts, int):
            raise TypeError("spawn_attempts must be an integer")
        if self.spawn_attempts <= 0:
            raise ValueError("spawn_attempts must be greater than zero")
        if self.initial_energy > self.max_energy:
            raise ValueError("initial_energy must not exceed max_energy")
        if self.width < 2 * self.organism_radius:
            raise ValueError("width must fit the organism diameter")
        if self.height < 2 * self.organism_radius:
            raise ValueError("height must fit the organism diameter")
        if self.food_count > 0 and self.width < 2 * self.food_radius:
            raise ValueError("width must fit the food diameter")
        if self.food_count > 0 and self.height < 2 * self.food_radius:
            raise ValueError("height must fit the food diameter")

    @staticmethod
    def _require_finite(name: str, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a number")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")

