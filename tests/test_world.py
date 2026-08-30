"""Tests for the renderer-independent Milestone 1 world."""

import math
import unittest

from artificial_life_npc import World, WorldConfig


def world_config(**overrides: object) -> WorldConfig:
    values: dict[str, object] = {
        "width": 100.0,
        "height": 100.0,
        "food_count": 0,
        "organism_radius": 1.0,
        "movement_speed": 2.0,
        "max_energy": 100.0,
        "initial_energy": 50.0,
        "base_energy_decay": 0.0,
        "movement_energy_cost": 0.0,
        "seed": 7,
    }
    values.update(overrides)
    return WorldConfig(**values)  # type: ignore[arg-type]


class WorldTests(unittest.TestCase):
    def test_equal_seeds_create_equal_worlds(self) -> None:
        config = world_config(food_count=4)

        self.assertEqual(World(config).snapshot(), World(config).snapshot())

    def test_reset_with_seed_reproduces_episode(self) -> None:
        world = World(world_config(food_count=3))
        expected = world.reset(seed=99)
        world.step((1.0, 0.0))

        actual = world.reset(seed=99)

        self.assertEqual(actual, expected)

    def test_diagonal_action_is_normalized(self) -> None:
        world = World(world_config(movement_speed=3.0))
        before = world.snapshot().organism_position

        result = world.step((1.0, 1.0))
        after = result.snapshot.organism_position

        self.assertAlmostEqual(before.distance_to(after), 3.0)
        self.assertAlmostEqual(after.x - before.x, 3.0 / math.sqrt(2))
        self.assertAlmostEqual(after.y - before.y, 3.0 / math.sqrt(2))

    def test_boundaries_keep_entire_organism_inside_world(self) -> None:
        world = World(
            world_config(width=10.0, height=10.0, movement_speed=100.0)
        )

        right = world.step((1.0, 0.0)).snapshot.organism_position
        bottom_right = world.step((0.0, 1.0)).snapshot.organism_position

        self.assertEqual(right.x, 9.0)
        self.assertEqual(bottom_right.x, 9.0)
        self.assertEqual(bottom_right.y, 9.0)

    def test_energy_cost_combines_decay_and_action_effort(self) -> None:
        world = World(
            world_config(
                initial_energy=10.0,
                base_energy_decay=1.0,
                movement_energy_cost=2.0,
            )
        )

        result = world.step((0.3, 0.4))

        self.assertAlmostEqual(result.energy_spent, 2.0)
        self.assertAlmostEqual(result.snapshot.organism_energy, 8.0)

    def test_food_is_consumed_and_respawned(self) -> None:
        world = World(
            world_config(
                food_count=1,
                movement_speed=200.0,
                initial_energy=10.0,
                food_energy_gain=25.0,
            )
        )
        before = world.snapshot()
        target = before.food_positions[0]
        displacement_x = target.x - before.organism_position.x
        displacement_y = target.y - before.organism_position.y

        result = world.step((displacement_x / 200.0, displacement_y / 200.0))

        self.assertEqual(result.food_consumed, 1)
        self.assertEqual(result.snapshot.food_eaten, 1)
        self.assertEqual(result.snapshot.organism_energy, 35.0)
        self.assertNotEqual(result.snapshot.food_positions[0], target)
        self.assertGreater(
            result.snapshot.food_positions[0].distance_to(
                result.snapshot.organism_position
            ),
            2.0,
        )

    def test_energy_is_capped_after_eating(self) -> None:
        world = World(
            world_config(
                food_count=1,
                movement_speed=200.0,
                initial_energy=95.0,
                food_energy_gain=25.0,
            )
        )
        before = world.snapshot()
        target = before.food_positions[0]

        result = world.step(
            (
                (target.x - before.organism_position.x) / 200.0,
                (target.y - before.organism_position.y) / 200.0,
            )
        )

        self.assertEqual(result.snapshot.organism_energy, 100.0)

    def test_zero_energy_terminates_episode(self) -> None:
        world = World(
            world_config(initial_energy=1.0, base_energy_decay=1.0)
        )

        result = world.step((0.0, 0.0))

        self.assertTrue(result.terminated)
        self.assertFalse(result.snapshot.organism_alive)
        self.assertEqual(result.snapshot.organism_energy, 0.0)
        with self.assertRaisesRegex(RuntimeError, "call reset"):
            world.step((0.0, 0.0))

    def test_reset_revives_organism_and_clears_counters(self) -> None:
        world = World(world_config(initial_energy=1.0, base_energy_decay=1.0))
        world.step((0.0, 0.0))

        snapshot = world.reset()

        self.assertTrue(snapshot.organism_alive)
        self.assertEqual(snapshot.organism_energy, 1.0)
        self.assertEqual(snapshot.step_count, 0)
        self.assertEqual(snapshot.food_eaten, 0)

    def test_invalid_action_is_rejected(self) -> None:
        world = World(world_config())

        with self.assertRaisesRegex(ValueError, "exactly two"):
            world.step((1.0,))
        with self.assertRaisesRegex(ValueError, "finite"):
            world.step((math.nan, 0.0))


if __name__ == "__main__":
    unittest.main()

