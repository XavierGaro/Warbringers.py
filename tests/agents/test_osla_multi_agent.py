import unittest
from unittest.mock import patch

from warbringers.agents.agent import MovementOrder
from warbringers.agents.osla_multi_agent import OSLAMultiAgent
from warbringers.core.board import Board
from warbringers.combat.deterministic_combat_manager import DeterministicCombatManager
from warbringers.core.game_state import GameState
from warbringers.core.models import UnitType, Movement
from warbringers.core.player import Player
from warbringers.rules.stat_block import StatBlock, StatBlockConfig, StatBlockTemplate, RangedConfig
from warbringers.core.unit import Unit


class TestOSLAMultiAgent(unittest.TestCase):
    """Tests to verify the functionality of the OSLA Multi-action agent."""
    
    def setUp(self):
        """Initial setup for the tests."""
        # Configurations for units
        self.troop_config = StatBlockConfig(
            unit_size=1,  # TROOP
            unit_strength=1,
            attacks=6,
            nerve_wave=8,
            nerve_rout=10,
            points=100
        )
        
        # Basic unit (infantry)
        self.infantry_stat_block = StatBlockTemplate(
            name="Test Infantry",
            speed=5,
            melee=4,
            ranged=0,
            defense=4,
            height=2,
            stat_block_configs=[self.troop_config],
            unit_size=1,  # TROOP by default
            unit_type=UnitType.INFANTRY,
            marker="I"
        )
        
        # Unit for archers
        self.ranged_config = RangedConfig(
            name="Test Bow",
            ranged=4,
            attacks=10,
            range_=24,
            special_rules=[]
        )
        
        self.archer_stat_block = StatBlockTemplate(
            name="Test Archer",
            speed=5,
            melee=4,
            ranged=4,
            defense=3,
            height=2,
            stat_block_configs=[self.troop_config],
            unit_size=1,  # TROOP by default
            unit_type=UnitType.INFANTRY,
            marker="A",
            ranged_config=self.ranged_config
        )

        # Configure the OSLA Multi-action agent
        self.osla_multi = OSLAMultiAgent()

        # Create players
        self.player = Player({"units": []}, team=1, agent=self.osla_multi)
        self.enemy = Player({"units": []}, team=2)
        
        # Board for testing
        self.board = Board(30, 30)
        
        # Deterministic combat manager for predictability
        self.combat_manager = DeterministicCombatManager()
    
    def create_infantry(self):
        infantry_stat = StatBlock(stat_block_template=self.infantry_stat_block, unit_size=1)
        return Unit(infantry_stat)
    
    def create_archer(self):
        archer_stat = StatBlock(stat_block_template=self.archer_stat_block, unit_size=1)
        return Unit(archer_stat)
    
    def create_game_state(self, friendly_units=None, enemy_units=None):
        if friendly_units is None:
            friendly_units = []
        if enemy_units is None:
            enemy_units = []
            
        self.player._deployed_units = friendly_units
        self.enemy._deployed_units = enemy_units
        
        game_state = GameState([self.player, self.enemy], self.board)
        return game_state
    
    def test_generate_movement_combinations(self):
        """Verifies that the agent correctly generates combinations of movement orders."""
        # Create two friendly units
        friendly_unit1 = self.create_infantry()
        friendly_unit2 = self.create_infantry()
        
        # Create an enemy unit
        enemy_unit = self.create_infantry()
        
        # Position the units
        friendly_unit1.position = (10, 10)
        friendly_unit2.position = (10, 12)
        enemy_unit.position = (15, 11)  # 5 squares away from both units
        
        # Create warbringers state
        game_state = self.create_game_state([friendly_unit1, friendly_unit2], [enemy_unit])
        
        # Create possible movement orders for each unit
        # For the first unit: MOVE and HALT
        order1_1 = MovementOrder(friendly_unit1.id, Movement.MOVE, source_position = (0,0), target_position =(11, 10))
        order1_2 = MovementOrder(friendly_unit1.id, Movement.HALT, source_position = (0,0), target_position =friendly_unit1.position)
        
        # For the second unit: MOVE and HALT
        order2_1 = MovementOrder(friendly_unit2.id, Movement.MOVE, source_position = (0,0), target_position =(11, 12))
        order2_2 = MovementOrder(friendly_unit2.id, Movement.HALT, source_position = (0,0), target_position =friendly_unit2.position)
        
        # Prepare mock for _select_best_order_combination
        all_orders = [order1_1, order1_2, order2_1, order2_2]
        
        # Group by unit for the expected format
        orders_by_unit = {
            friendly_unit1.id: [order1_1, order1_2],
            friendly_unit2.id: [order2_1, order2_2]
        }
        
        # Call the method with mock
        with patch.object(self.osla_multi, '_select_best_order_combination', return_value=[order1_1, order2_1]) as mock_select:
            result = self.osla_multi._select_best_movement_orders(game_state, all_orders)
            
            # Verify that it was called with the correct arguments
            mock_select.assert_called_once()
            actual_args = mock_select.call_args[0]
            
            # Verify the first argument (game_state)
            self.assertEqual(actual_args[0], game_state)
            
            # Verify the order of arguments
            self.assertEqual(actual_args[2], "movement")
            
            # Verify that orders grouped by unit were passed
            actual_orders_by_unit = actual_args[1]
            self.assertEqual(len(actual_orders_by_unit), len(orders_by_unit))
            
            # Verify that each unit has its corresponding orders
            for unit_id, unit_orders in orders_by_unit.items():
                self.assertIn(unit_id, actual_orders_by_unit)
                self.assertEqual(len(actual_orders_by_unit[unit_id]), len(unit_orders))
        
        # Verify the final result
        self.assertEqual(result, [order1_1, order2_1])
    
    def test_order_combination_evaluation(self):
        """Tests that the _select_best_order_combination method evaluates all possible combinations."""
        # Create two units
        unit1 = self.create_infantry()
        unit2 = self.create_infantry()
        enemy = self.create_infantry()
        
        # Position units
        unit1.position = (5, 5)
        unit2.position = (7, 7)
        enemy.position = (10, 10)
        
        # Create state
        game_state = self.create_game_state([unit1, unit2], [enemy])
        
        # Create test orders
        order1_a = MovementOrder(unit1.id, Movement.MOVE, source_position = (0,0), target_position =(6, 5))
        order1_b = MovementOrder(unit1.id, Movement.HALT, source_position = (0,0), target_position =unit1.position)
        order2_a = MovementOrder(unit2.id, Movement.MOVE, source_position = (0,0), target_position =(8, 7))
        order2_b = MovementOrder(unit2.id, Movement.HALT, source_position = (0,0), target_position = unit2.position)
        
        # Create orders dictionary
        orders_by_unit = {
            unit1.id: [order1_a, order1_b],
            unit2.id: [order2_a, order2_b]
        }
        
        # Calculate number of combinations manually
        expected_combinations = len(orders_by_unit[unit1.id]) * len(orders_by_unit[unit2.id])
        
        # Create a mock for next to verify how many times it's called
        with patch.object(self.osla_multi.forward_model, 'next') as mock_advance:
            self.osla_multi._select_best_order_combination(game_state, orders_by_unit, "movement")
            
            # Verify that it was called exactly expected_combinations times
            self.assertEqual(mock_advance.call_count, expected_combinations)
    
    def test_max_combinations_limit(self):
        """Tests that the agent limits the number of combinations to evaluate."""
        # Create units
        units = [self.create_infantry() for _ in range(5)]  # 5 units with 2 orders each = 32 combinations
        enemy = self.create_infantry()
        
        # Position units
        for i, unit in enumerate(units):
            unit.position = (5 + i, 5)
        enemy.position = (15, 5)
        
        # Create state
        game_state = self.create_game_state(units, [enemy])
        
        # Create orders by unit (2 orders per unit)
        orders_by_unit = {}
        for unit in units:
            orders_by_unit[unit.id] = [
                MovementOrder(unit.id, Movement.MOVE, source_position = (0,0), target_position =(unit.position[0] + 1, unit.position[1])),
                MovementOrder(unit.id, Movement.HALT, source_position = (0,0), target_position =unit.position)
            ]
        
        # Set a low combinations limit to force the fallback
        self.osla_multi.osla_config.max_combinations = 16  # 2^4, so with 5 units (2^5=32) it exceeds the limit
        
        # Create a patch for _fallback_to_individual_evaluation
        with patch.object(self.osla_multi, '_fallback_to_individual_evaluation') as mock_fallback:
            self.osla_multi._select_best_order_combination(game_state, orders_by_unit, "movement")
            
            # Verify that the fallback was called
            mock_fallback.assert_called_once()
    
    def test_best_combination_selection(self):
        """Tests that the agent correctly selects the best combination of orders based on the score."""
        # This test is more complex and we'll simulate the scores for different combinations
        unit1 = self.create_infantry()
        unit2 = self.create_infantry()
        enemy = self.create_infantry()
        
        # Position units
        unit1.position = (5, 5)
        unit2.position = (7, 7)
        enemy.position = (10, 10)
        
        # Create state
        game_state = self.create_game_state([unit1, unit2], [enemy])
        
        # Create test orders
        order1_a = MovementOrder(unit1.id, Movement.MOVE, source_position = (0,0), target_position = (6, 5))
        order1_b = MovementOrder(unit1.id, Movement.HALT, source_position = (0,0), target_position =unit1.position)
        order2_a = MovementOrder(unit2.id, Movement.MOVE ,source_position = (0,0), target_position = (8, 7))
        order2_b = MovementOrder(unit2.id, Movement.HALT, source_position = (0,0), target_position =unit2.position)
        
        # Create orders dictionary
        orders_by_unit = {
            unit1.id: [order1_a, order1_b],
            unit2.id: [order2_a, order2_b]
        }
        
        # Define the score values that _evaluate_state will return for each combination
        eval_scores = {
            (order1_a, order2_a): 100,  # The best combination
            (order1_a, order2_b): 80,
            (order1_b, order2_a): 60,
            (order1_b, order2_b): 40
        }
        
        # Create a mock for _evaluate_state that returns predefined values
        def mock_evaluate_side_effect(state, *args):
            # Determine which combination is currently being evaluated
            # This is simplified, in practice we would need to inspect the state
            nonlocal current_combination_index
            combination = list(eval_scores.keys())[current_combination_index]
            current_combination_index = (current_combination_index + 1) % len(eval_scores)
            return eval_scores[combination]
        
        # Index to track the current combination in the side_effect
        current_combination_index = 0
        
        # Apply the mocks
        with patch.object(self.osla_multi, '_evaluate_state', side_effect=mock_evaluate_side_effect):
            with patch.object(self.osla_multi.forward_model, 'next'):  # Mock to avoid actual execution
                result = self.osla_multi._select_best_order_combination(game_state, orders_by_unit, "movement")
                
                # The best combination is (order1_a, order2_a)
                # But itertools.product may generate a different order, so we verify that both orders are present
                self.assertIn(order1_a, result)
                self.assertIn(order2_a, result)


if __name__ == '__main__':
    unittest.main() 