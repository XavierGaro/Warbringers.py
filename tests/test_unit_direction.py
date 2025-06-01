import unittest

import numpy as np

from warbringers.core.board import Board
from warbringers.combat.combat_manager import CombatManager
from warbringers.combat.dice_roller import DiceRoller
from warbringers.core.game_manager import GameManager
from warbringers.core.models import AttackDirection, UnitType, Movement
from warbringers.core.player import Player
from warbringers.rules.stat_block import StatBlock, StatBlockConfig, RangedConfig, StatBlockTemplate
from warbringers.core.unit import Unit


class TestUnitDirection(unittest.TestCase):
    def setUp(self):
        # Configure the DiceRoller for tests
        self.dice_roller = DiceRoller.get_instance()
        self.dice_roller.set_deterministic(False)  # Start in random mode
        
        # Create stat configurations for different unit sizes
        regiment_config = StatBlockConfig(
            unit_size=2,  # REGIMENT
            unit_strength=2,
            attacks=10,
            nerve_wave=10,
            nerve_rout=12,
            points=100
        )

        # Create a ranged weapon configuration
        ranged_config = RangedConfig(
            name="Test Bow",
            ranged=4,
            attacks=10,
            range_=24,
            special_rules=[]
        )
        
        # Create UnitStatBlock for unit A
        self.unit_a_stat_block = StatBlockTemplate(
            name="Unit A",
            speed=5,
            melee=4,
            ranged=4,
            defense=4,
            height=2,
            stat_block_configs=[regiment_config],
            unit_size=2,  # REGIMENT
            unit_type=UnitType.INFANTRY,
            marker="A",
            ranged_config=ranged_config
        )
        
        # Create StatBlock for unit A
        self.unit_a_stat = StatBlock(
            stat_block_template=self.unit_a_stat_block,
            unit_size=2  # REGIMENT
        )
        
        # Create unit A
        self.unit_a = Unit(self.unit_a_stat)
        self.unit_a.position = (5, 5)
        self.unit_a.team = 0
        
        # Create UnitStatBlock for unit B
        self.unit_b_stat_block = StatBlockTemplate(
            name="Unit B",
            speed=5,
            melee=4,
            ranged=4,
            defense=4,
            height=2,
            stat_block_configs=[regiment_config],
            unit_size=2,  # REGIMENT
            unit_type=UnitType.INFANTRY,
            marker="B"
        )
        
        # Create StatBlock for unit B
        self.unit_b_stat = StatBlock(
            stat_block_template=self.unit_b_stat_block,
            unit_size=2  # REGIMENT
        )
        
        # Create unit B
        self.unit_b = Unit(self.unit_b_stat)
        self.unit_b.position = (8, 5)
        self.unit_b.team = 0
        
        # Create UnitStatBlock for unit C
        self.unit_c_stat_block = StatBlockTemplate(
            name="Unit C",
            speed=5,
            melee=4,
            ranged=4,
            defense=4,
            height=2,
            stat_block_configs=[regiment_config],
            unit_size=2,  # REGIMENT
            unit_type=UnitType.INFANTRY,
            marker="C"
        )
        
        # Create StatBlock for unit C
        self.unit_c_stat = StatBlock(
            stat_block_template=self.unit_c_stat_block,
            unit_size=2  # REGIMENT
        )
        
        # Create unit C
        self.unit_c = Unit(self.unit_c_stat)
        self.unit_c.position = (7, 7)
        self.unit_c.team = 1
        
        # Create the board
        self.board = Board(width=30, height=30)

        # Create players
        self.player1 = Player({"units": []}, team=0)
        self.player2 = Player({"units": []}, team=1)

        # Create the GameManager
        self.game_manager = GameManager([self.player1, self.player2], self.board)


    def tearDown(self):
        # Restore the DiceRoller to its original state
        self.dice_roller.set_deterministic(False)
        self.dice_roller.clear_preset_rolls()
        
        # Reset units
        self.unit_a.reset()
        self.unit_b.reset()
        self.unit_c.reset()

    def test_forward_after_move(self):
        """Verify that the forward is correctly updated after a movement."""
        # Initial position
        self.unit_a.position = (5, 5)
        self.unit_a.forward = (0, 0)
        
        # Move the unit
        self.game_manager.move(self.unit_a, (7,8), Movement.MOVE)

        # Calculate expected forward
        expected_direction = np.array([2, 3])  # (7-5, 8-5)
        expected_forward = expected_direction / np.linalg.norm(expected_direction)
        
        # Verify that the forward has been correctly updated
        self.assertAlmostEqual(self.unit_a.forward[0], expected_forward[0], places=5)
        self.assertAlmostEqual(self.unit_a.forward[1], expected_forward[1], places=5)
        
        # Verify that has_moved has been set to True
        self.assertTrue(self.unit_a.has_moved)

    def test_forward_after_charge(self):
        """Verify that the forward is correctly updated after a charge."""
        # Initial position
        self.unit_a.position = (5, 5)
        self.unit_a.forward = (0, 0)
        self.unit_c.position = (7, 7)
        
        # Charge against unit C
        self.game_manager.charge(self.unit_a, self.unit_c)

        # Calculate expected forward
        expected_direction = np.array([2, 2])  # (7-5, 7-5)
        expected_forward = expected_direction / np.linalg.norm(expected_direction)
        
        # Verify that the forward has been correctly updated
        self.assertAlmostEqual(self.unit_a.forward[0], expected_forward[0], places=5)
        self.assertAlmostEqual(self.unit_a.forward[1], expected_forward[1], places=5)
        

        # Verify that unit A is 0.1 units away from unit C
        distance = np.linalg.norm(np.array(self.unit_a.position) - np.array(self.unit_c.position))
        self.assertAlmostEqual(distance, 0.1, places=5)

    def test_attack_direction_calculation(self):
        """Verify that attack direction is calculated correctly."""
        # Position units so A attacks frontally and B attacks from the flank
        self.unit_a.position = (5, 5)
        self.unit_a.forward = (1, 0)  # Looking to the right
        
        self.unit_b.position = (6, 4)
        self.unit_b.forward = (0, 1)  # Looking upward
        
        self.unit_c.position = (6, 5)
        self.unit_c.forward = (-1, 0)  # Looking to the left
        
        # Verify the attack direction from A to C
        from warbringers.combat.combat_manager import CombatManager
        direction_a_to_c = CombatManager.calculate_attack_direction(self.unit_a, self.unit_c)
        self.assertEqual(direction_a_to_c, AttackDirection.FRONT)
        
        # Verify the attack direction from B to C
        direction_b_to_c = CombatManager.calculate_attack_direction(self.unit_b, self.unit_c)
        self.assertEqual(direction_b_to_c, AttackDirection.FLANK)
        
        # Now C attacks B
        self.unit_c.forward = (0, -1)  # C looks downward (towards B)
        
        # Verify the attack direction from C to B
        direction_c_to_b = CombatManager.calculate_attack_direction(self.unit_c, self.unit_b)
        self.assertEqual(direction_c_to_b, AttackDirection.FRONT)
        
        # Verify that now the attack direction from A to C is from the flank
        direction_a_to_c = CombatManager.calculate_attack_direction(self.unit_a, self.unit_c)
        self.assertEqual(direction_a_to_c, AttackDirection.FLANK)
        
        # Verify that the attack direction from B to C is still frontal
        direction_b_to_c = CombatManager.calculate_attack_direction(self.unit_b, self.unit_c)
        self.assertEqual(direction_b_to_c, AttackDirection.FRONT)

    def test_complex_engagement_scenario(self):
        """Verify that attack direction is calculated correctly."""
        # Position units so A attacks frontally and B attacks from the flank
        self.unit_a.position = (5, 5)
        self.unit_b.position = (6, 4)

        self.unit_c.position = (6, 5)
        self.unit_c.forward = (-1, 0)  # Looking to the left
        
        # A and B charge against C
        self.game_manager.charge(self.unit_a, self.unit_c)
        self.game_manager.charge(self.unit_b, self.unit_c)

        # Verify that forwards have been correctly updated
        # A should look to the right
        self.assertAlmostEqual(self.unit_a.forward[0], 1, places=5)
        self.assertAlmostEqual(self.unit_a.forward[1], 0, places=5)
        
        # B should look to the left
        self.assertAlmostEqual(self.unit_b.forward[0], 0, places=5)
        self.assertAlmostEqual(self.unit_b.forward[1], 1, places=5)
        
        # Verify attack directions
        from warbringers.combat.combat_manager import CombatManager
        
        # A attacks C from the front
        direction_a_to_c = CombatManager.calculate_attack_direction(self.unit_a, self.unit_c)
        self.assertEqual(direction_a_to_c, AttackDirection.FRONT)
        
        # B attacks C from a flank
        direction_b_to_c = CombatManager.calculate_attack_direction(self.unit_b, self.unit_c)
        self.assertEqual(direction_b_to_c, AttackDirection.FLANK)
        
        # C counterattacks B
        #self.unit_c.charge(self.unit_b)
        combat_manager = CombatManager()
        CombatManager.melee_attack(combat_manager, self.unit_c, self.unit_b)
        #self.unit_c.forward = (0, -1)  # C looks towards B
        
        # Verify the new attack directions
        # A now attacks C from the rear
        self.unit_a.position = (6, 6)
        CombatManager.melee_attack(combat_manager, self.unit_a, self.unit_c)
        direction_a_to_c = CombatManager.calculate_attack_direction(self.unit_a, self.unit_c)
        self.assertEqual(direction_a_to_c, AttackDirection.REAR)
        
        # B now attacks C from the front
        direction_b_to_c = CombatManager.calculate_attack_direction(self.unit_b, self.unit_c)
        self.assertEqual(direction_b_to_c, AttackDirection.FRONT)
        
        # C attacks B from the front
        direction_c_to_b = CombatManager.calculate_attack_direction(self.unit_c, self.unit_b)
        self.assertEqual(direction_c_to_b, AttackDirection.FRONT)

    def test_forward_after_shoot(self):
        """Verify that the forward is correctly updated after a ranged attack."""

        # Initial position
        self.unit_a.position = (5, 5)
        self.unit_a.forward = (0, 0)
        self.unit_c.position = (10, 8)
        
        # Create a CombatManager and shoot at unit C
        combat_manager = CombatManager()
        combat_manager.ranged_attack(self.unit_a, self.unit_c, self.board)
        
        # Calculate expected forward
        expected_direction = np.array([5, 3])  # (10-5, 8-5)
        expected_forward = expected_direction / np.linalg.norm(expected_direction)
        
        # Verify that the forward has been correctly updated
        self.assertAlmostEqual(self.unit_a.forward[0], expected_forward[0], places=5)
        self.assertAlmostEqual(self.unit_a.forward[1], expected_forward[1], places=5)

    def test_forward_after_melee_attack(self):
        """Verify that the forward is correctly updated after a melee attack."""
        # Initial position
        self.unit_a.position = (5, 5)
        self.unit_a.forward = (0, 0)
        self.unit_c.position = (7, 7)
        
        # Simulate that units are in combat
        self.unit_a.engage(self.unit_c)
        
        # Attack unit C
        combat_manager = CombatManager()
        CombatManager.melee_attack(combat_manager, self.unit_a, self.unit_c)
        
        # Calculate expected forward
        expected_direction = np.array([2, 2])  # (7-5, 7-5)
        expected_forward = expected_direction / np.linalg.norm(expected_direction)
        
        # Verify that the forward has been correctly updated
        self.assertAlmostEqual(self.unit_a.forward[0], expected_forward[0], places=5)
        self.assertAlmostEqual(self.unit_a.forward[1], expected_forward[1], places=5)


if __name__ == '__main__':
    unittest.main() 