"""Tests for simulation configuration validation."""

import unittest

from artificial_life_npc import WorldConfig


class WorldConfigTests(unittest.TestCase):
    def test_default_configuration_is_valid(self) -> None:
        config = WorldConfig()

        self.assertEqual(config.seed, 12345)
        self.assertEqual(config.food_count, 8)

    def test_initial_energy_cannot_exceed_maximum(self) -> None:
        with self.assertRaisesRegex(ValueError, "initial_energy"):
            WorldConfig(initial_energy=101.0, max_energy=100.0)

    def test_world_must_fit_organism(self) -> None:
        with self.assertRaisesRegex(ValueError, "organism diameter"):
            WorldConfig(width=3.0, organism_radius=2.0)

    def test_negative_energy_cost_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "movement_energy_cost"):
            WorldConfig(movement_energy_cost=-0.01)


if __name__ == "__main__":
    unittest.main()

