import unittest
from unittest.mock import Mock, patch

import numpy as np

from warbringers.core.board import Board
from warbringers.combat.combat_manager import CombatManager
from warbringers.core.game_manager import GameManager
from warbringers.core.models import UnitType, SpecialRuleType, Movement
from warbringers.core.player import Player
from warbringers.rules.special_rules import SpecialRule
from warbringers.rules.stat_block import StatBlock, StatBlockConfig, StatBlockTemplate
from warbringers.core.unit import Unit


class TestGameManagerMovement(unittest.TestCase):
    def setUp(self):
        """Initial setup for the tests."""
        # Create statistics configuration for units
        regiment_config = StatBlockConfig(
            unit_size=2,  # REGIMENT
            unit_strength=2,
            attacks=10,
            nerve_wave=10,
            nerve_rout=12,
            points=100
        )
        
        # Create UnitStatBlock for unit 1
        self.unit1_stat_block = StatBlockTemplate(
            name="Test Unit 1",
            speed=5,
            melee=4,
            ranged=4,
            defense=4,
            height=2,
            stat_block_configs=[regiment_config],
            unit_size=2,  # REGIMENT
            unit_type=UnitType.INFANTRY,
            marker="1"
        )
        
        # Create StatBlock for unit 1
        self.unit1_stat = StatBlock(
            stat_block_template=self.unit1_stat_block,
            unit_size=2
        )
        
        # Create unit 1
        self.unit1 = Unit(self.unit1_stat)
        self.unit1.position = (5, 5)
        self.unit1.team = 0
        
        # Save original methods to restore them after tests
        self.original_look_at = self.unit1.look_at
        self.original_hinder = self.unit1.hinder
        self.original_set_cover = self.unit1.set_cover
        self.original_set_marched = self.unit1.set_marched
        self.original_can_move = self.unit1.can_move
        self.original_can_run = self.unit1.can_run
        
        # Create mocks for methods we need to verify
        self.unit1.look_at = Mock(wraps=self.unit1.look_at)
        self.unit1.hinder = Mock(wraps=self.unit1.hinder)
        self.unit1.set_cover = Mock(wraps=self.unit1.set_cover)
        self.unit1.set_marched = Mock(wraps=self.unit1.set_marched)
        
        # Create UnitStatBlock for unit 2
        self.unit2_stat_block = StatBlockTemplate(
            name="Test Unit 2",
            speed=5,
            melee=4,
            ranged=4,
            defense=4,
            height=2,
            stat_block_configs=[regiment_config],
            unit_size=2,  # REGIMENT
            unit_type=UnitType.INFANTRY,
            marker="2"
        )
        
        # Create StatBlock for unit 2
        self.unit2_stat = StatBlock(
            stat_block_template=self.unit2_stat_block,
            unit_size=2
        )


        self.pathfinder_rule = SpecialRule(
            name="Pathfinder",
            description="Ignores difficult terrain",
            rule_type=SpecialRuleType.PATHFINDER
        )

        self.strider_rule = SpecialRule(
            name="Strider",
            description="Ignores hindering when charging",
            rule_type=SpecialRuleType.STRIDER
        )

        self.fly_rule = SpecialRule(
            name="Fly",
            description="Ignores terrain when moving",
            rule_type=SpecialRuleType.FLY
        )

        # Create unit 2
        self.unit2 = Unit(self.unit2_stat)
        self.unit2.position = (15, 5)
        self.unit2.team = 1
        
        # Create the board
        self.board = Board(width=30, height=30)
        
        # Create players
        self.player1 = Player({"units": [self.unit1]}, team=0)
        self.player2 = Player({"units": [self.unit2]}, team=1)
        
        # Create the GameManager
        self.game_manager = GameManager([self.player1, self.player2], self.board)
        
        # Deploy units on the board
        self.board.place_unit(self.unit1)
        self.board.place_unit(self.unit2)
        
    def tearDown(self):
        """Restore the original methods after each test."""
        self.unit1.look_at = self.original_look_at
        self.unit1.hinder = self.original_hinder
        self.unit1.set_cover = self.original_set_cover
        self.unit1.set_marched = self.original_set_marched
        
    def test_move_valid(self):
        """Test that a unit can move to a valid position."""
        # Valid position inside the board
        new_position = (10, 5)
        
        # Move the unit
        success = self.game_manager.move(self.unit1, new_position, Movement.MOVE)

        # Verify that the movement was successful
        self.assertTrue(success)
        self.assertEqual(self.unit1.position, new_position)
        self.assertTrue(self.unit1.has_moved)
            
    def test_move_engaged_unit(self):
        """Test that an engaged unit cannot move."""
        # Valid position inside the board
        new_position = (10, 5)
        
        # Simulate that the unit is engaged
        self.unit1.engage(self.unit2)
        
        # Move the unit
        success = self.game_manager.move(self.unit1, new_position, Movement.MOVE)

        # Verify that the movement failed
        self.assertFalse(success)
        self.assertNotEqual(self.unit1.position, new_position)

    def test_charge_valid(self):
        """Test that a unit can charge another unit."""
        # Mock the has_line_of_sight method to return True
        with patch.object(CombatManager, 'has_line_of_sight', return_value=(True, 10.0)):
            
            # Charge against unit 2
            success = self.game_manager.charge(self.unit1, self.unit2)
            
            # Verify that the charge was successful
            self.assertTrue(success)
            self.assertTrue(self.unit1.is_engaged)
            self.assertTrue(self.unit2.is_engaged)
            self.assertIn(self.unit2.id, self.unit1.get_engaged_units())
            self.assertIn(self.unit1.id, self.unit2.get_engaged_units())
            
    def test_charge_out_of_range(self):
        """Test that a unit cannot charge another unit out of range."""
        # Place unit 2 out of charge range
        self.unit2.position = (50, 50)
        
        # Charge against unit 2
        success = self.game_manager.charge(self.unit1, self.unit2)
        
        # Verify that the charge failed
        self.assertFalse(success)
        self.assertFalse(self.unit1.is_engaged)
        self.assertFalse(self.unit2.is_engaged)
        
    def test_charge_no_line_of_sight(self):
        """Test that a unit cannot charge another unit without line of sight."""
        # Mock the has_line_of_sight method to return False
        with patch.object(CombatManager, 'has_line_of_sight', return_value=(False, 10.0)):
            
            # Charge against unit 2
            success = self.game_manager.charge(self.unit1, self.unit2)
            
            # Verify that the charge failed
            self.assertFalse(success)
            self.assertFalse(self.unit1.is_engaged)
            self.assertFalse(self.unit2.is_engaged)
            
    def test_charge_engaged_unit(self):
        """Test that an engaged unit cannot charge."""
        # Simulate that unit 1 is engaged with another unit
        self.unit1.engage(self.unit2)
        
        # Create a third unit to try to charge
        unit3_stat = StatBlock(stat_block_template=self.unit2_stat_block, unit_size=2)
        unit3 = Unit(unit3_stat)
        unit3.position = (20, 5)
        
        # Charge against unit 3
        success = self.game_manager.charge(self.unit1, unit3)
        
        # Verify that the charge failed
        self.assertFalse(success)
        
    def test_charge_wavering_unit(self):
        """Test that a wavering unit cannot charge."""
        # Simulate that unit 1 is wavering
        self.unit1.set_wavering(True)
        
        # Charge against unit 2
        success = self.game_manager.charge(self.unit1, self.unit2)
        
        # Verify that the charge failed
        self.assertFalse(success)
        self.assertFalse(self.unit1.is_engaged)
        self.assertFalse(self.unit2.is_engaged)

    def test_move_halt_same_position(self):
        """Test that a HALT movement with the same position is valid."""
        self.unit1.position = (5, 5)
        result = self.game_manager.move(self.unit1, (5, 5), Movement.HALT)
        self.assertTrue(result)
        self.assertEqual(self.unit1.position, (5, 5))
        self.unit1.set_marched.assert_not_called()

    def test_move_halt_different_position(self):
        """Test that a HALT movement with different position is not valid."""
        self.unit1.position = (5, 5)
        result = self.game_manager.move(self.unit1, (6, 5), Movement.HALT)
        self.assertFalse(result)
        self.assertEqual(self.unit1.position, (5, 5))

    def test_move_normal_within_range(self):
        """Test a normal movement within the allowed range."""
        # Distance of 2.83 (diagonal of 2,2)
        result = self.game_manager.move(self.unit1, (7, 7), Movement.MOVE)
        self.assertTrue(result)
        self.assertEqual(self.unit1.position, (7, 7))
        self.assertTrue(self.unit1.look_at.called)
        self.unit1.set_marched.assert_not_called()

    def test_move_normal_beyond_range(self):
        """Test a normal movement outside the allowed range."""
        # Distance of 8.49 (diagonal of 6,6)
        result = self.game_manager.move(self.unit1, (12, 12), Movement.MOVE)
        self.assertFalse(result)
        self.assertEqual(self.unit1.position, (5, 5))

    def test_move_march_within_range(self):
        """Test a march movement within the allowed range."""
        # Distance of 8.49 (diagonal of 6,6) - within march range (5*2=10)
        result = self.game_manager.move(self.unit1, (10, 10), Movement.MARCH)
        self.assertTrue(result)
        self.assertEqual(self.unit1.position, (10, 10))
        self.unit1.set_marched.assert_called_once_with(True)

    def test_move_march_beyond_range(self):
        """Test a march movement outside the allowed range."""
        # Distance of 14.14 (diagonal of 10,10) - outside march range (5*2=10)
        self.unit1.position = (5, 5)
        result = self.game_manager.move(self.unit1, (15, 15), Movement.MARCH)
        self.assertFalse(result)
        self.assertEqual(self.unit1.position, (5, 5))

    def test_move_charge_within_range(self):
        """Test a charge movement within the allowed range."""
        # Distance of 8.49 (diagonal of 6,6) - within charge range (5*2=10)
        self.unit2.position = (10, 10)
        with patch.object(CombatManager, 'has_line_of_sight', return_value=(True, 7.07)):
            result = self.game_manager.charge(self.unit1, self.unit2)
            self.assertTrue(result)
            # The position will be close but not exactly equal due to charge position calculation
            self.assertTrue(np.linalg.norm(np.array(self.unit1.position) - np.array((10, 10))) < 0.2)
            self.assertFalse(self.unit1.has_marched)
            self.assertTrue(self.unit1.has_moved)

    def test_move_unit_cannot_move(self):
        """Test that a unit that cannot move does not move."""
        # Save the original method
        original_can_move = self.unit1.can_move
        
        # Replace with a mock
        self.unit1.can_move = Mock(return_value=False)
        
        result = self.game_manager.move(self.unit1, (7, 7), Movement.MOVE)
        self.assertFalse(result)
        self.assertEqual(self.unit1.position, (5, 5))
        
        # Restore the original method
        self.unit1.can_move = original_can_move

    def test_move_unit_cannot_run(self):
        """Test that a unit that cannot run cannot march."""
        # Save the original method
        original_can_run = self.unit1.can_run
        
        # Replace with a mock
        self.unit1.can_run = Mock(return_value=False)
        
        result = self.game_manager.move(self.unit1, (10, 10), Movement.MARCH)
        self.assertFalse(result)
        self.assertEqual(self.unit1.position, (5, 5))
        
        # Restore the original method
        self.unit1.can_run = original_can_run

    def test_move_with_obstacles_no_fly(self):
        """Test that a unit without flying cannot move through obstacles."""
        # Save the original method
        original_has_blocking_terrain = self.board.contains_blocking_terrain
        
        # Replace with a mock
        self.board.contains_blocking_terrain = Mock(return_value=True)
        
        result = self.game_manager.move(self.unit1, (7, 7), Movement.MOVE)
        self.assertFalse(result)
        self.assertEqual(self.unit1.position, (5, 5))
        
        # Restore the original method
        self.board.contains_blocking_terrain = original_has_blocking_terrain

    def test_move_with_obstacles_with_fly(self):
        """Test that a unit with flying can move through obstacles."""
        # Save the original method
        original_has_blocking_terrain = self.board.contains_blocking_terrain
        
        # Replace with a mock
        self.board.contains_blocking_terrain = Mock(return_value=True)
        
        # Add the FLY special rule
        self.unit1.add_special_rule(self.fly_rule)
        
        result = self.game_manager.move(self.unit1, (7, 7), Movement.MOVE)
        self.assertTrue(result)
        self.assertEqual(self.unit1.position, (7, 7))
        
        # Restore the original method
        self.board.contains_blocking_terrain = original_has_blocking_terrain
        self.unit1.remove_special_rule(self.fly_rule)

    def test_move_with_difficult_terrain_march_no_pathfinder(self):
        """Test that a unit without pathfinder cannot march through difficult terrain."""
        # Save the original method
        original_has_difficult_terrain = self.board.contains_difficult_terrain
        
        # Replace with a mock
        self.board.contains_difficult_terrain = Mock(return_value=True)
        
        result = self.game_manager.move(self.unit1, (10, 10), Movement.MARCH)
        self.assertFalse(result)
        self.assertEqual(self.unit1.position, (5, 5))
        
        # Restore the original method
        self.board.contains_difficult_terrain = original_has_difficult_terrain

    def test_move_with_difficult_terrain_march_with_pathfinder(self):
        """Test that a unit with pathfinder can march through difficult terrain."""
        # Save the original method
        original_has_difficult_terrain = self.board.contains_difficult_terrain
        
        # Replace with a mock
        self.board.contains_difficult_terrain = Mock(return_value=True)
        
        # Add the PATHFINDER special rule


        self.unit1.add_special_rule(self.pathfinder_rule)
        
        result = self.game_manager.move(self.unit1, (10, 10), Movement.MARCH)
        self.assertTrue(result)
        self.assertEqual(self.unit1.position, (10, 10))
        
        # Restore the original method
        self.board.contains_difficult_terrain = original_has_difficult_terrain
        self.unit1.remove_special_rule(self.pathfinder_rule.rule_type)

    def test_move_with_difficult_terrain_gets_hindered(self):
        """Test that a unit without strider or pathfinder gets hindered when moving through difficult terrain."""
        # Save the original method
        original_has_difficult_terrain = self.board.contains_difficult_terrain
        
        # Replace with a mock
        self.board.contains_difficult_terrain = Mock(return_value=True)
        
        result = self.game_manager.move(self.unit1, (7, 7), Movement.MOVE)
        self.assertTrue(result)
        self.assertEqual(self.unit1.position, (7, 7))
        self.assertTrue(self.unit1.hinder.called)
        
        # Restore the original method
        self.board.contains_difficult_terrain = original_has_difficult_terrain

    def test_move_with_difficult_terrain_with_strider_not_hindered(self):
        """Test that a unit with strider is not hindered when moving through difficult terrain."""
        # Save the original method
        original_has_difficult_terrain = self.board.contains_difficult_terrain
        
        # Replace with a mock
        self.board.contains_difficult_terrain = Mock(return_value=True)
        
        # Add the STRIDER special rule
        self.unit1.add_special_rule(self.strider_rule)
        
        result = self.game_manager.move(self.unit1, (7, 7), Movement.MOVE)
        self.assertTrue(result)
        self.assertEqual(self.unit1.position, (7, 7))
        self.assertFalse(self.unit1.hinder.called)
        
        # Restore the original method
        self.board.contains_difficult_terrain = original_has_difficult_terrain
        self.unit1.remove_special_rule(self.strider_rule.rule_type)

    def test_move_to_cover_terrain(self):
        """Test that a unit gets cover when moving to terrain that provides cover."""
        # Save the original method
        original_get_terrain_at = self.board.get_terrain_at
        
        # Create terrain with cover
        terrain_with_cover = Mock()
        terrain_with_cover.provides_cover = True
        
        # Replace with a mock
        self.board.get_terrain_at = Mock(return_value=Board.DIFFICULT_TERRAIN)
        
        result = self.game_manager.move(self.unit1, (7, 7), Movement.MOVE)
        self.assertTrue(result)
        self.assertEqual(self.unit1.position, (7, 7))
        self.assertTrue(self.unit1.has_cover)
        
        # Restore the original method
        self.board.get_terrain_at = original_get_terrain_at

    def test_move_to_non_cover_terrain(self):
        """Test that a unit does not get cover when moving to terrain that does not provide cover."""
        # Save the original method
        original_get_terrain_at = self.board.get_terrain_at
        
        # Create terrain without cover
        terrain_without_cover = Mock()
        terrain_without_cover.provides_cover = False
        
        # Replace with a mock
        self.board.get_terrain_at = Mock(return_value=terrain_without_cover)
        
        result = self.game_manager.move(self.unit1, (7, 7), Movement.MOVE)
        self.assertTrue(result)
        self.assertEqual(self.unit1.position, (7, 7))
        self.unit1.set_cover.assert_called_once_with(False)
        
        # Restore the original method
        self.board.get_terrain_at = original_get_terrain_at

    def test_move_to_invalid_position(self):
        """Test that a unit cannot move to an invalid position."""

        result = self.game_manager.move(self.unit1, (-1, -1), Movement.MOVE)
        self.assertFalse(result)
        self.assertEqual(self.unit1.position, (5, 5))

        result = self.game_manager.move(self.unit1, (self.board.width*2, self.board.height*2), Movement.MOVE)
        self.assertFalse(result)
        self.assertEqual(self.unit1.position, (5, 5))



if __name__ == '__main__':
    unittest.main() 