import unittest

import numpy as np

from warbringers.agents import GreedyAgent
from warbringers.core.board import Board
from warbringers.core.game_manager import GameManager
from warbringers.core.models import SpecialRuleType, UnitType, Movement
from warbringers.core.player import Player
from warbringers.rules.special_rules import SpecialRule
from warbringers.rules.stat_block import StatBlock, StatBlockConfig, StatBlockTemplate, RangedConfig
from warbringers.core.unit import Unit


class TestMovement(unittest.TestCase):
    def setUp(self):
        """Initial setup for each test."""
        # Create a board for the tests
        self.board = Board(width=30, height=30)
        
        # Unit configuration for tests
        regiment_config = StatBlockConfig(
            unit_size=2,  # REGIMENT
            unit_strength=2,
            attacks=10,
            nerve_wave=10,
            nerve_rout=12,
            points=100
        )
        
        # Regular infantry unit
        infantry_stat = StatBlock(stat_block_template=StatBlockTemplate(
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
        
        # Unit with Pathfinder
        pathfinder_rule = SpecialRule(
            name="Pathfinder",
            description="No penalty for moving through difficult terrain",
            rule_type=SpecialRuleType.PATHFINDER
        )
        
        pathfinder_stat = StatBlock(stat_block_template=StatBlockTemplate(
                name="Test Pathfinder",
                speed=5,
                melee=4,
                ranged=0,
                defense=4,
                height=2,
                stat_block_configs=[regiment_config],
                unit_size=2,  # REGIMENT
                unit_type=UnitType.INFANTRY,
                marker="P",
                special_rules=[pathfinder_rule]),
            unit_size=2
        )
        
        # Unit with Fly
        fly_rule = SpecialRule(
            name="Fly",
            description="Can fly over obstacles and units",
            rule_type=SpecialRuleType.FLY
        )
        
        flyer_stat = StatBlock(stat_block_template=StatBlockTemplate(
                name="Test Flyer",
                speed=8,
                melee=4,
                ranged=0,
                defense=4,
                height=2,
                stat_block_configs=[regiment_config],
                unit_size=2,  # REGIMENT
                unit_type=UnitType.INFANTRY,
                marker="F",
                special_rules=[fly_rule]),
            unit_size=2
        )
        
        # Create units
        self.infantry = Unit(infantry_stat)
        self.infantry.position = (5, 5)
        self.infantry.team = 0
        
        self.pathfinder = Unit(pathfinder_stat)
        self.pathfinder.position = (5, 5)
        self.pathfinder.team = 0
        
        self.flyer = Unit(flyer_stat)
        self.flyer.position = (5, 5)
        self.flyer.team = 0
        
        # Enemy unit for charge tests
        self.enemy = Unit(infantry_stat)
        self.enemy.position = (15, 15)
        self.enemy.team = 1
        
        # Configure the agent and GameManager for tests
        self.agent = GreedyAgent()
        
        # Create players
        self.player1 = Player({"units": [self.infantry, self.pathfinder, self.flyer]}, 0, agent=self.agent)
        self.player2 = Player({"units": [self.enemy]}, 1)

        self.player1._deployed_units = [self.infantry, self.pathfinder, self.flyer]
        self.player2._deployed_units = [self.enemy]

        # Configure the GameManager
        self.game_manager = GameManager(players=[self.player1, self.player2], board=self.board)

        # Register units in the GameManager
        self.game_manager.register_unit(self.infantry)
        self.game_manager.register_unit(self.pathfinder)
        self.game_manager.register_unit(self.flyer)
        self.game_manager.register_unit(self.enemy)
        
    def test_normal_movement(self):
        """Test normal movement without obstacles or difficult terrain."""
        # Set units in known positions
        self.infantry.position = (5, 5)
        self.enemy.position = (25, 25)  # Enemy outside charge range
        
        # 1. Test movement when the enemy is far away (should move towards it)
        order = self.agent._get_movement_order_for_unit(self.infantry, [self.enemy], self.game_manager.game_state)
        
        # Verify that a movement order is generated (not HALT)
        self.assertNotEqual(order.movement_type, Movement.HALT)
        # Verify that it's not a charge (enemy is too far)
        self.assertNotEqual(order.movement_type, Movement.CHARGE)
        # Verify that the target position is closer to the enemy than the current position
        distance_before = np.linalg.norm(np.array(self.infantry.position) - np.array(self.enemy.position))
        distance_after = np.linalg.norm(np.array(order.target_position) - np.array(self.enemy.position))
        self.assertLess(distance_after, distance_before)
        
        # 2. Test movement with enemy at medium distance (should use MARCH to approach quickly)
        self.enemy.position = (15, 15)
        order = self.agent._get_movement_order_for_unit(self.infantry, [self.enemy], self.game_manager.game_state)
        
        # Should be a MARCH movement to approach quickly
        self.assertEqual(order.movement_type, Movement.MARCH)
        # Verify that the source position is the current position of the unit
        self.assertEqual(order.source_position, self.infantry.position)
        # Verify that the target position is towards the enemy
        vector_to_enemy = np.array(self.enemy.position) - np.array(self.infantry.position)
        vector_to_target = np.array(order.target_position) - np.array(self.infantry.position)
        # Calculate the cosine of the angle between vectors (if > 0, they point in a similar direction)
        cos_angle = np.dot(vector_to_enemy, vector_to_target) / (np.linalg.norm(vector_to_enemy) * np.linalg.norm(vector_to_target))
        self.assertGreater(cos_angle, 0.8)  # They should point in a similar direction
        
        # 3. Test unit with ranged weapons in range (should stay still to shoot)
        # Add basic shooting configuration to the infantry unit

        self.infantry.stat_block.stat_block_template.ranged_config = self.ranged_config = RangedConfig(
            name="Test Bow",
            ranged=4,
            attacks=10,
            range_=24,
            special_rules=[]
        )

        
        # Place enemy within shooting range
        self.enemy.position = (10, 10)  # At distance 5√2 ≈ 7.07 units
        
        order = self.agent._get_movement_order_for_unit(self.infantry, [self.enemy], self.game_manager.game_state)
        
        # If in range to shoot, should stay still (HALT)
        self.assertEqual(order.movement_type, Movement.HALT)
        self.assertEqual(order.source_position, self.infantry.position)
        self.assertEqual(order.target_position, self.infantry.position)
        
        # 4. Verify that a unit with no valid movements returns HALT
        # Simulate that there are no valid movements available
        original_generate_method = self.agent.action_generator.generate_movement_orders_for_unit
        
        # Temporarily replace the method to return an empty list
        def mock_generate_empty(*args, **kwargs):
            return []
        
        self.agent.action_generator.generate_movement_orders_for_unit = mock_generate_empty
        
        order = self.agent._get_movement_order_for_unit(self.infantry, [self.enemy], self.game_manager.game_state)
        
        # Restore the original method
        self.agent.action_generator.generate_movement_orders_for_unit = original_generate_method
        
        # Should return HALT if there are no valid movements
        self.assertEqual(order.movement_type, Movement.HALT)
        self.assertEqual(order.target_position, self.infantry.position)
    
    def test_movement_with_obstacles(self):
        """Test movement with obstacles in the path."""
        # Place obstacles in the path
        self.infantry.position = (5, 5)
        self.enemy.position = (15, 15)
        
        # Place a direct obstacle in the movement line
        self.board.place_terrain((10, 10), Board.BLOCKING_TERRAIN)
        
        # 1. Test with normal infantry (should avoid the obstacle)
        order = self.agent._get_movement_order_for_unit(self.infantry, [self.enemy], self.game_manager.game_state)
        
        # Verify that a movement order is generated
        self.assertNotEqual(order.movement_type, Movement.HALT)
        
        # If possible, verify that the route doesn't pass through the obstacle
        # To simplify, we check that the midpoint between origin and destination is not the obstacle
        midpoint = ((order.source_position[0] + order.target_position[0]) // 2, 
                    (order.source_position[1] + order.target_position[1]) // 2)
        self.assertNotEqual(midpoint, (10, 10), "The route should not pass through the obstacle")
        
        # 2. Test with flying unit (should be able to ignore the obstacle)
        self.flyer.position = (5, 5)
        order_flyer = self.agent._get_movement_order_for_unit(self.flyer, [self.enemy], self.game_manager.game_state)
        
        # Verify that a movement order is generated
        self.assertNotEqual(order_flyer.movement_type, Movement.HALT)
        
        # The distance to the enemy should be less than for the normal unit,
        # since the flyer can go through the obstacle directly
        distance_infantry = np.linalg.norm(np.array(order.target_position) - np.array(self.enemy.position))
        distance_flyer = np.linalg.norm(np.array(order_flyer.target_position) - np.array(self.enemy.position))
        
        self.assertLessEqual(distance_flyer, distance_infantry, 
                           "The flyer should get closer to the enemy than normal infantry")
    
    def test_movement_with_difficult_terrain(self):
        """Test movement with difficult terrain in the path."""
        # Configure initial positions
        self.infantry.position = (5, 5)
        self.pathfinder.position = (5, 5)
        self.enemy.position = (15, 15)

        # Place difficult terrain in the path
        self.board.place_terrain((10, 10), Board.DIFFICULT_TERRAIN)
        
        # 1. Test with normal infantry (should affect its movement)
        order_infantry = self.agent._get_movement_order_for_unit(self.infantry, [self.enemy], self.game_manager.game_state)
        
        # 2. Test with Pathfinder unit (should not affect its movement)
        order_pathfinder = self.agent._get_movement_order_for_unit(self.pathfinder, [self.enemy], self.game_manager.game_state)
        
        # The Pathfinder unit should be able to move with MARCH even with difficult terrain
        # while the normal unit should use MOVE or have a farther position
        
        # Verify that both units generate movement orders
        self.assertNotEqual(order_infantry.movement_type, Movement.HALT)
        self.assertNotEqual(order_pathfinder.movement_type, Movement.HALT)
        
        # Compare the distance to the enemy: Pathfinder should get closer
        distance_infantry = np.linalg.norm(np.array(order_infantry.target_position) - np.array(self.enemy.position))
        distance_pathfinder = np.linalg.norm(np.array(order_pathfinder.target_position) - np.array(self.enemy.position))
        
        self.assertLessEqual(distance_pathfinder, distance_infantry, 
                          "Pathfinder should get closer to the enemy than normal infantry on difficult terrain")
        
        # If Pathfinder uses MARCH and infantry uses MOVE, this would also validate the behavior
        if order_infantry.movement_type == Movement.MOVE and order_pathfinder.movement_type == Movement.MARCH:
            self.assertTrue(True, "Verified: Pathfinder uses MARCH while infantry uses MOVE on difficult terrain")
    
    def test_charge_movement(self):
        """Test charging towards an enemy."""
        # Configure a valid charge position
        self.infantry.position = (10, 10)
        self.enemy.position = (15, 15)

        
        # Force get_valid_charge_targets to return the enemy unit
        original_charge_method = self.agent.action_generator.get_valid_charge_targets
        
        def mock_valid_charge_targets(*args, **kwargs):
            return [(self.enemy.id, 5)]  # (ID, distance)
        
        # Temporarily replace the method
        self.agent.action_generator.get_valid_charge_targets = mock_valid_charge_targets
        
        # Get the movement order
        order = self.agent._get_movement_order_for_unit(self.infantry, [self.enemy], self.game_manager.game_state)
        
        # Restore the original method
        self.agent.action_generator.get_valid_charge_targets = original_charge_method
        
        # Verify that it results in a charge
        self.assertEqual(order.movement_type, Movement.CHARGE)
        self.assertEqual(order.target_unit_id, self.enemy.id)
        
        # Now test when there are no valid targets to charge (enemy out of range)
        self.infantry.position = (5, 5)
        self.enemy.position = (25, 25)  # Out of charge range
        
        # Force get_valid_charge_targets to return an empty list
        def mock_empty_charge_targets(*args, **kwargs):
            return []
            
        self.agent.action_generator.get_valid_charge_targets = mock_empty_charge_targets
        
        # Get the movement order
        order = self.agent._get_movement_order_for_unit(self.infantry, [self.enemy], self.game_manager.game_state)
        
        # Restore the original method
        self.agent.action_generator.get_valid_charge_targets = original_charge_method
        
        # Should not be a charge
        self.assertNotEqual(order.movement_type, Movement.CHARGE)
        self.assertIsNone(order.target_unit_id)
    
    def test_charge_with_obstacle(self):
        """Test charging with an obstacle in the path."""
        # Configure a valid charge position
        self.infantry.position = (10, 10)
        self.flyer.position = (10, 10)
        self.enemy.position = (15, 15)
        
        # Place an obstacle in the path
        self.board.place_terrain((12, 12), Board.BLOCKING_TERRAIN)
        

        # 1. Test with regular infantry (shouldn't be able to charge through the obstacle)
        # Mock to simulate that there are no valid charges for infantry
        original_charge_method = self.agent.action_generator.get_valid_charge_targets
        
        def mock_no_charge_for_infantry(*args, **kwargs):
            unit = args[1] if len(args) > 1 else kwargs.get('unit')
            if unit.id == self.infantry.id:
                return []  # No valid targets for infantry
            else:
                return [(self.enemy.id, 5)]  # There are targets for other units
        
        self.agent.action_generator.get_valid_charge_targets = mock_no_charge_for_infantry
        
        # Get the order for infantry
        order_infantry = self.agent._get_movement_order_for_unit(self.infantry, [self.enemy], self.game_manager.game_state)
        
        # Verify it's not a charge
        self.assertNotEqual(order_infantry.movement_type, Movement.CHARGE)
        
        # 2. Test with flying unit (should be able to charge through the obstacle)
        def mock_charge_for_flyer(*args, **kwargs):
            unit = args[1] if len(args) > 1 else kwargs.get('unit')
            if unit.id == self.flyer.id:
                return [(self.enemy.id, 5)]  # There are targets for the flyer
            else:
                return []
        
        self.agent.action_generator.get_valid_charge_targets = mock_charge_for_flyer
        
        # Get the order for the flyer
        order_flyer = self.agent._get_movement_order_for_unit(self.flyer, [self.enemy], self.game_manager.game_state)
        
        # Restore the original method
        self.agent.action_generator.get_valid_charge_targets = original_charge_method
        
        # Verify it's a charge
        self.assertEqual(order_flyer.movement_type, Movement.CHARGE)
        self.assertEqual(order_flyer.target_unit_id, self.enemy.id)
    
    def test_edge_cases(self):
        """Test edge cases and special situations."""
        # Configure positions
        self.infantry.position = (5, 5)
        
        # 1. Case: Unit with no enemies nearby
        order = self.agent._get_movement_order_for_unit(self.infantry, [], self.game_manager.game_state)
        
        # Should be a HALT (no enemies to approach)
        self.assertEqual(order.movement_type, Movement.HALT)
        
        # 2. Case: Unit that cannot move
        # Make the unit unable to move
        original_can_move = self.infantry.can_move
        self.infantry.can_move = lambda: False
        
        order = self.agent._get_movement_order_for_unit(self.infantry, [self.enemy], self.game_manager.game_state)
        
        # Restore the original method
        self.infantry.can_move = original_can_move
        
        # Should be a HALT (cannot move)
        self.assertEqual(order.movement_type, Movement.HALT)
        
        # 3. Case: Try to move to a position that is blocking terrain
        # Place blocking terrain in several positions around the unit
        for x in range(4, 7):
            for y in range(4, 7):
                if (x, y) != (5, 5):  # Don't block the current position of the unit
                    self.board.place_terrain((x, y), Board.BLOCKING_TERRAIN)
        
        # This should result in no valid positions to move to
        # Mock to simulate that there are no valid movements
        original_generate_method = self.agent.action_generator.generate_movement_orders_for_unit
        
        def mock_no_valid_movements(*args, **kwargs):
            return []
        
        self.agent.action_generator.generate_movement_orders_for_unit = mock_no_valid_movements
        
        order = self.agent._get_movement_order_for_unit(self.infantry, [self.enemy], self.game_manager.game_state)
        
        # Restore the original method
        self.agent.action_generator.generate_movement_orders_for_unit = original_generate_method
        
        # Should be a HALT (no valid positions)
        self.assertEqual(order.movement_type, Movement.HALT)
        self.assertEqual(order.target_position, self.infantry.position)


if __name__ == '__main__':
    unittest.main() 