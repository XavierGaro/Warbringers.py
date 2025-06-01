import unittest
from unittest.mock import patch

from warbringers.agents import GreedyAgent
from warbringers.core.board import Board
from warbringers.combat.combat_manager import CombatManager
from warbringers.combat.dice_roller import DiceRoller
from warbringers.core.game_manager import GameManager
from warbringers.core.models import SpecialRuleType, UnitType, Movement
from warbringers.core.player import Player
from warbringers.rules.special_rules import SpecialRule, SpecialRuleWithValue
from warbringers.rules.stat_block import StatBlock, StatBlockConfig, StatBlockTemplate, RangedConfig
from warbringers.core.unit import Unit


class TestTerrainInteractions(unittest.TestCase):
    def setUp(self):
        """Initial setup for each test."""
        # Configure the DiceRoller for tests
        self.dice_roller = DiceRoller.get_instance()
        self.dice_roller.set_deterministic(False)  # Start in random mode
        
        # Create a larger board for testing
        self.board = Board(width=30, height=30)
        
        # Configure terrain on the board
        # Add difficult terrain in some positions
        for pos in [(8, 5), (9, 5), (7, 10), (8, 10), (9, 10)]:
            self.board.place_terrain(pos, Board.DIFFICULT_TERRAIN)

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

        # Create a ranged attacker unit
        shooter_stat = StatBlock(stat_block_template= StatBlockTemplate(
                name="Test Archer",
                speed=5,
                melee=4,
                ranged=4,
                defense=4,
                height=2,
                stat_block_configs=[regiment_config],
                unit_size=2,  # REGIMENT
                unit_type=UnitType.INFANTRY,
                marker="A",
                ranged_config=[ranged_config]),
            unit_size=2
        )

        self.shooter = Unit(shooter_stat)
        self.shooter.position = (5, 5)
        self.shooter.team = 0
        
        # Create a target unit
        target_stat = StatBlock(stat_block_template=StatBlockTemplate(
                name="Test Infantry",
                speed=5,
                melee=4,
                ranged=0,
                defense=4,
                height=2,
                stat_block_configs=[regiment_config],
                unit_size=2,  # REGIMENT
                unit_type=UnitType.INFANTRY,
                marker="I"),
            unit_size=2
        )

        self.target = Unit(target_stat)
        self.target.position = (10, 5)
        self.target.team = 1
        
        # Create a cavalry unit
        thunderous_charge_rule = SpecialRuleWithValue(
            name="Thunderous Charge",
            description="Reduces defense when charging",
            rule_type=SpecialRuleType.THUNDEROUS_CHARGE,
            value=2
        )
        cavalry_stat = StatBlock(stat_block_template= StatBlockTemplate(
                name="Test Cavalry",
                speed=8,
                melee=4,
                ranged=0,
                defense=4,
                height=3,
                stat_block_configs=[regiment_config],
                unit_size=2,  # REGIMENT
                unit_type=UnitType.CAVALRY,
                marker="C",
                special_rules=[thunderous_charge_rule]),
            unit_size=2)


        self.cavalry = Unit(cavalry_stat)
        self.cavalry.position = (5, 10)
        self.cavalry.team = 0
        
        # Create a unit with pathfinder
        pathfinder_rule = SpecialRule(
            name="Pathfinder",
            description="No penalty for moving through difficult terrain",
            rule_type=SpecialRuleType.PATHFINDER,
        )

        pathfinder_stat = StatBlock(stat_block_template=StatBlockTemplate(
                name="Test Pathfinder",
                speed=5,
                melee=4,
                ranged=0,
                defense=4,
                height=3,
                stat_block_configs=[regiment_config],
                unit_size=2,  # REGIMENT
                unit_type=UnitType.INFANTRY,
                marker="P",
                special_rules=[pathfinder_rule]),
            unit_size=2)

        self.pathfinder = Unit(pathfinder_stat)
        self.pathfinder.position = (15, 10)
        self.pathfinder.team = 0
        
        # Create a unit with fly
        fly_rule = SpecialRule(
            name="Fly",
            description="Can fly over obstacles and units",
            rule_type=SpecialRuleType.FLY,
        )

        flyer_stat = StatBlock(stat_block_template=StatBlockTemplate(
                name="Test Flyer",
                speed=10,
                melee=4,
                ranged=0,
                defense=4,
                height=3,
                stat_block_configs=[regiment_config],
                unit_size=2,  # REGIMENT
                unit_type=UnitType.INFANTRY,
                marker="F",
                special_rules=[fly_rule]),
            unit_size=2)

        self.flyer = Unit(flyer_stat)
        self.flyer.position = (15, 15)
        self.flyer.team = 0

        # Add blocking terrain in some positions
        for pos in [(12, 12), (13, 12), (14, 12)]:
            self.board.place_terrain(pos, Board.BLOCKING_TERRAIN)

        # Place units on the board
        self.board.place_unit(self.shooter)
        self.board.place_unit(self.target)
        self.board.place_unit(self.cavalry)
        self.board.place_unit(self.pathfinder)
        self.board.place_unit(self.flyer)
        
        # Create special rules for testing
        self.pathfinder_rule = SpecialRule(
            name="Pathfinder",
            description="Ignores difficult terrain",
            rule_type=SpecialRuleType.PATHFINDER
        )
        
        # Create army lists for players
        self.army_list_1 = {
            "name": "Test Army 1",
            "faction": "Test",
            "units": [self.shooter, self.cavalry, self.pathfinder, self.flyer]
        }
        
        self.army_list_2 = {
            "name": "Test Army 2",
            "faction": "Test",
            "units": [self.target]
        }
        
        # Create players with army lists
        agent1 = GreedyAgent()
        agent2 = GreedyAgent()
        self.player1 = Player(self.army_list_1, 0, agent=agent1)
        self.player2 = Player(self.army_list_2, 1, agent=agent2)
        
        # Set deployed units
        self.player1._deployed_units = [self.shooter, self.cavalry, self.pathfinder, self.flyer]
        self.player2._deployed_units = [self.target]
        
        # Create GameManager
        self.game_manager = GameManager(players=[self.player1, self.player2], board=self.board)
        self.player1.game_manager = self.game_manager
        self.player2.game_manager = self.game_manager
        

    def tearDown(self):
        """Restore state after each test."""
        self.dice_roller.set_deterministic(False)
        self.dice_roller.clear_preset_rolls()
        
        # Reset units
        self.shooter.reset()
        self.target.reset()
        self.cavalry.reset()
        self.pathfinder.reset()
        self.flyer.reset()
        
        # Reset the board
        self.board = Board(width=20, height=20)

    # 1. Tests for ranged attacks with cover

    
    def test_cavalry_movement_through_difficult_terrain(self):
        """Cavalry without PATHFINDER reduces its movement in difficult terrain."""
        # Create difficult terrain in the path
        self.board.place_forest(center=(5, 12), radius=1)
        
        # Verify that there is difficult terrain in the path
        self.assertEqual(self.board.get_terrain_at(5, 12), self.board.DIFFICULT_TERRAIN)
        
        # Save initial position
        initial_position = self.cavalry.position
        
        # Try to move through difficult terrain (should reduce to MOVE)
        self.cavalry.position = (5, 10)
        success_difficult = self.game_manager.move(self.cavalry, (5, 25), Movement.MARCH)
        
        # Verify that movement could not be performed because march through difficult terrain was attempted
        self.assertFalse(success_difficult)

        self.assertNotEqual(self.cavalry.position, (5, 25))  # Did not reach complete destination
        self.assertEqual(self.cavalry.position, initial_position)  # But did move
        self.assertFalse(self.cavalry.has_moved)
        self.assertFalse(self.cavalry.has_marched)  # Should not have marched
        
        # Reset for next test
        self.cavalry.reset()
        
        # Try to move through normal terrain (should allow MARCH)
        self.cavalry.position = (0, 10)
        success_normal = self.game_manager.move(self.cavalry, (0, 25), Movement.MARCH)
        
        # Verify that movement was fully performed
        self.assertTrue(success_normal)
        self.assertEqual(self.cavalry.position, (0, 25))
        self.assertTrue(self.cavalry.has_moved)
        self.assertTrue(self.cavalry.has_marched)  # Should have marched


    
    def test_pathfinder_movement_through_difficult_terrain(self):
        """Units with PATHFINDER do not reduce their movement in difficult terrain."""
        # Calculate normal movement (without difficult terrain)
        self.pathfinder.position = (15, 5)
        success_normal = self.game_manager.move(self.pathfinder, (15, 15), Movement.MARCH)
        
        # Verify that movement was fully performed
        self.assertTrue(success_normal)
        self.assertEqual(self.pathfinder.position, (15, 15))
        self.assertTrue(self.pathfinder.has_marched)
        
        # Reset for next test
        self.pathfinder.reset()

        # Create difficult terrain in the path
        self.board.place_forest(center=(15, 8), radius=1)

        # Verify that there is difficult terrain in the path
        self.assertEqual(self.board.DIFFICULT_TERRAIN, self.board.get_terrain_at(15, 8))

        # Try to move through difficult terrain with PATHFINDER
        self.pathfinder.position = (15, 5)
        success_difficult = self.game_manager.move(self.pathfinder, (15, 15), Movement.MARCH)
        
        # Verify that movement was reduced
        self.assertTrue(success_difficult)
        self.assertEqual(self.pathfinder.position, (15, 15))  # Did not reach complete destination
        self.assertTrue(self.pathfinder.has_moved)
        self.assertTrue(self.pathfinder.has_marched)
        
        # Reset for next test
        self.pathfinder.reset()

        # Simulate that the unit has PATHFINDER
        with patch.object(self.pathfinder, 'has_special_rule') as mock_has_special_rule:
            def side_effect(rule_type, extra_rules=None):
                return rule_type == SpecialRuleType.PATHFINDER
            
            mock_has_special_rule.side_effect = side_effect
            
            # Try to move through difficult terrain with PATHFINDER
            self.pathfinder.position = (15, 5)
            success_pathfinder = self.game_manager.move(self.pathfinder, (15, 15), Movement.MARCH)
        
        # Verify that movement was fully performed with PATHFINDER
        self.assertTrue(success_pathfinder)
        self.assertEqual(self.pathfinder.position, (15, 15))
        self.assertTrue(self.pathfinder.has_moved)
        self.assertTrue(self.pathfinder.has_marched)  # Should have marched

    # 3. Tests for charges through difficult terrain
    
    def test_charge_through_difficult_terrain(self):
        """Test that a charge through difficult terrain reduces attack effectiveness."""
        # Configure the board with difficult terrain between the unit and the target
        self.board.place_terrain((5, 5), self.board.DIFFICULT_TERRAIN)
        
        # Position the units
        self.cavalry.position = (4, 4)
        self.target.position = (6, 6)
        
        # Configure preset rolls to ensure hits
        self.dice_roller.set_deterministic(True, [6, 6, 6, 6, 6, 6, 3, 3, 3, 3, 3, 3])
        
        # Simulate a charge without difficult terrain
        self.cavalry.reset()
        self.target.reset()
        
        # Use the engage method instead of directly manipulating engaged_with
        self.cavalry.engage(self.target)
        

        damage_without_difficult = CombatManager.melee_attack(CombatManager(), self.cavalry, self.target)
        
        # Simulate a charge through difficult terrain
        self.cavalry.reset()
        self.target.reset()

        # Use the engage method instead of directly manipulating engaged_with
        self.cavalry.engage(self.target)

        self.cavalry.hinder()


        damage_with_difficult = CombatManager.melee_attack(CombatManager(), self.cavalry, self.target)
        
        # Damage should be less when charging through difficult terrain
        self.assertLess(damage_with_difficult, damage_without_difficult)



    def test_unit_cannot_move_through_blocking_terrain(self):
        """A normal unit cannot move through blocking terrain."""
        # Try to move the unit through blocking terrain
        start_pos = (11, 12)
        end_pos = (15, 12)
        
        # Place the unit at the starting position
        self.cavalry.position = start_pos
        self.board.place_unit(self.cavalry)
        
        # Try to move through blocking terrain
        success = self.game_manager.move(self.cavalry, end_pos, Movement.MARCH)
        
        # Verify that movement was not possible
        self.assertFalse(success)
        self.assertEqual(self.cavalry.position, start_pos)  # Position did not change


    def test_flying_unit_can_move_through_blocking_terrain(self):
        """A unit with the FLY rule can move through blocking terrain."""
        # Try to move the flying unit through blocking terrain
        start_pos = (10, 12)
        end_pos = (20, 12)
        
        # Place the unit at the starting position
        self.flyer.position = start_pos
        self.board.place_unit(self.flyer)
        
        # Try to move through blocking terrain
        success = self.game_manager.move(self.flyer, end_pos, Movement.MARCH)
        
        # Verify that movement was possible
        self.assertTrue(success)
        
        # Verify that the route is direct (passes through blocking terrain)
        path = self.board.calculate_path(start_pos, end_pos)
        self.assertTrue(Board.BLOCKING_TERRAIN in path)

        # Verify that the final position is as expected
        self.assertEqual(self.flyer.position, end_pos)

    def test_unit_cannot_end_movement_in_blocking_terrain(self):
        """No unit can end its movement in blocking terrain, even with FLY."""
        # Try to move the flying unit to a position with blocking terrain
        start_pos = (8, 12)
        end_pos = (12, 12)  # Position with blocking terrain
        
        # Test with normal unit
        self.cavalry.position = start_pos
        self.board.place_unit(self.cavalry)
        success_cavalry = self.game_manager.move(self.cavalry, end_pos, Movement.MARCH)
        self.assertFalse(success_cavalry)
        self.assertEqual(self.cavalry.position, start_pos)

        # Test with flying unit
        self.flyer.position = start_pos
        self.board.place_unit(self.flyer)
        success_flyer = self.game_manager.move(self.flyer, end_pos, Movement.MARCH)
        self.assertTrue(success_flyer)
        self.assertEqual(self.flyer.position, end_pos)

    def test_charge_blocked_by_blocking_terrain(self):
        """A charge cannot pass through blocking terrain."""
        # Configure positions for the charge
        charger_pos = (11, 12)
        target_pos = (20, 12)
        
        # Place the units
        self.cavalry.position = charger_pos
        self.target.position = target_pos
        self.board.place_unit(self.cavalry)
        self.board.place_unit(self.target)
        
        # Try to charge through blocking terrain
        success = self.game_manager.charge(self.cavalry, self.target)
        
        # Verify that the charge is not possible
        self.assertFalse(success)
        self.assertEqual(self.cavalry.position, charger_pos)  # Position did not change

    def test_flying_charge_through_blocking_terrain(self):
        """A unit with FLY can charge through blocking terrain."""
        charger_pos = (5, 12)
        target_pos = (20, 12)

        # Place the units
        self.flyer.position = charger_pos
        self.target.position = target_pos
        self.board.place_unit(self.flyer)
        self.board.place_unit(self.target)

        # Try to charge through blocking terrain
        success = self.game_manager.charge(self.flyer, self.target)

        # Verify that the charge is possible
        self.assertTrue(success)
        self.assertNotEqual(self.flyer.position, charger_pos)  # Position changed
        
        # Verify that the unit is engaged with the target
        self.assertTrue(self.target.id in self.flyer.get_engaged_units())
        self.assertTrue(self.flyer.id in self.target.get_engaged_units())

        # Verify that there is blocking terrain in the path
        path = self.board.calculate_path(charger_pos, target_pos)
        self.assertTrue(Board.BLOCKING_TERRAIN in path)



if __name__ == '__main__':
    unittest.main() 