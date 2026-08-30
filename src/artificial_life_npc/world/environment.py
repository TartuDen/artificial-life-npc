"""Deterministic, renderer-independent artificial-life world."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from collections.abc import Sequence

from artificial_life_npc.config import WorldConfig
from artificial_life_npc.world.geometry import Vec2


@dataclass(frozen=True, slots=True)
class WorldSnapshot:
    """Immutable public state returned for inspection and rendering."""

    organism_position: Vec2
    organism_energy: float
    organism_alive: bool
    food_positions: tuple[Vec2, ...]
    step_count: int
    food_eaten: int


@dataclass(frozen=True, slots=True)
class StepResult:
    """The result of advancing the simulation by one decision step."""

    snapshot: WorldSnapshot
    food_consumed: int
    energy_spent: float
    terminated: bool


class World:
    """A single organism, food dots, and rectangular world boundaries.

    The class deliberately has no rendering or learning dependencies. A full
    action has a Euclidean magnitude of one. Larger vectors are normalized, so
    diagonal movement cannot be faster than movement along one axis.
    """

    def __init__(self, config: WorldConfig | None = None) -> None:
        self.config = config or WorldConfig()
        self._random = random.Random(self.config.seed)
        self._organism_position = Vec2(0.0, 0.0)
        self._organism_energy = self.config.initial_energy
        self._organism_alive = True
        self._food_positions: list[Vec2] = []
        self._step_count = 0
        self._food_eaten = 0
        self.reset()

    def reset(self, *, seed: int | None = None) -> WorldSnapshot:
        """Start a new episode and return its initial state.

        Supplying a seed reproduces the same episode exactly. Omitting it keeps
        advancing the world's seeded random sequence, which gives reproducible
        but distinct episodes across equivalent World instances.
        """

        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise TypeError("seed must be an integer")
            self._random.seed(seed)

        self._organism_position = self._random_position(self.config.organism_radius)
        self._organism_energy = self.config.initial_energy
        self._organism_alive = True
        self._food_positions = []
        self._step_count = 0
        self._food_eaten = 0

        for _ in range(self.config.food_count):
            self._food_positions.append(self._spawn_food_position())

        return self.snapshot()

    def step(self, action: Sequence[float]) -> StepResult:
        """Advance the world with a continuous ``(x, y)`` movement action."""

        if not self._organism_alive:
            raise RuntimeError("cannot step a terminated world; call reset() first")

        move_x, move_y, effort = self._normalize_action(action)
        current = self._organism_position
        candidate = Vec2(
            current.x + move_x * self.config.movement_speed,
            current.y + move_y * self.config.movement_speed,
        )
        self._organism_position = self._clamp_organism(candidate)

        energy_spent = (
            self.config.base_energy_decay
            + self.config.movement_energy_cost * effort
        )
        self._organism_energy = max(0.0, self._organism_energy - energy_spent)
        self._step_count += 1

        if self._organism_energy <= 0.0:
            self._organism_alive = False
            return StepResult(
                snapshot=self.snapshot(),
                food_consumed=0,
                energy_spent=energy_spent,
                terminated=True,
            )

        consumed_indices = [
            index
            for index, food_position in enumerate(self._food_positions)
            if self._touches_food(food_position)
        ]
        consumed = len(consumed_indices)
        if consumed:
            self._organism_energy = min(
                self.config.max_energy,
                self._organism_energy + consumed * self.config.food_energy_gain,
            )
            self._food_eaten += consumed
            for index in consumed_indices:
                self._food_positions[index] = self._spawn_food_position(
                    ignored_food_index=index
                )

        return StepResult(
            snapshot=self.snapshot(),
            food_consumed=consumed,
            energy_spent=energy_spent,
            terminated=False,
        )

    def snapshot(self) -> WorldSnapshot:
        return WorldSnapshot(
            organism_position=self._organism_position,
            organism_energy=self._organism_energy,
            organism_alive=self._organism_alive,
            food_positions=tuple(self._food_positions),
            step_count=self._step_count,
            food_eaten=self._food_eaten,
        )

    def _random_position(self, radius: float) -> Vec2:
        return Vec2(
            self._random.uniform(radius, self.config.width - radius),
            self._random.uniform(radius, self.config.height - radius),
        )

    def _spawn_food_position(self, ignored_food_index: int | None = None) -> Vec2:
        clearance_from_organism = self.config.organism_radius + self.config.food_radius
        clearance_from_food = 2 * self.config.food_radius

        for _ in range(self.config.spawn_attempts):
            candidate = self._random_position(self.config.food_radius)
            if candidate.distance_to(self._organism_position) <= clearance_from_organism:
                continue
            if any(
                index != ignored_food_index
                and candidate.distance_to(existing) <= clearance_from_food
                for index, existing in enumerate(self._food_positions)
            ):
                continue
            return candidate

        raise RuntimeError(
            "unable to place food without overlap; enlarge the world, reduce "
            "food_count/radii, or increase spawn_attempts"
        )

    def _clamp_organism(self, position: Vec2) -> Vec2:
        radius = self.config.organism_radius
        return Vec2(
            min(max(position.x, radius), self.config.width - radius),
            min(max(position.y, radius), self.config.height - radius),
        )

    def _touches_food(self, food_position: Vec2) -> bool:
        collision_distance = self.config.organism_radius + self.config.food_radius
        return self._organism_position.distance_to(food_position) <= collision_distance

    @staticmethod
    def _normalize_action(action: Sequence[float]) -> tuple[float, float, float]:
        if isinstance(action, (str, bytes)):
            raise TypeError("action must be a sequence of two numbers")
        try:
            action_length = len(action)
        except TypeError as error:
            raise TypeError("action must be a sequence of two numbers") from error
        if action_length != 2:
            raise ValueError("action must contain exactly two values")

        try:
            move_x = float(action[0])
            move_y = float(action[1])
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("action values must be finite numbers") from error

        if not math.isfinite(move_x) or not math.isfinite(move_y):
            raise ValueError("action values must be finite numbers")

        magnitude = math.hypot(move_x, move_y)
        if magnitude > 1.0:
            move_x /= magnitude
            move_y /= magnitude
            magnitude = 1.0
        return move_x, move_y, magnitude
