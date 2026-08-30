"""Core package for the artificial-life NPC proof of concept."""

from artificial_life_npc.config import WorldConfig
from artificial_life_npc.world import StepResult, Vec2, World, WorldSnapshot

__all__ = ["StepResult", "Vec2", "World", "WorldConfig", "WorldSnapshot"]

