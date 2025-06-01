import copy
import os
import unittest
from pathlib import Path
from unittest.mock import patch, ANY

# Import MCTSNode base and OSLA
from warbringers.agents.mcts_agent_base import MCTSNode
from warbringers.agents.osla_agent import OSLAAgent
# --- Project imports ---
# Use the specific class and its config
from warbringers.agents.sampling_mcts_agent import SamplingMCTSAgent, SamplingMCTSConfig
from warbringers.rules.army_manager import ArmyManager
from warbringers.core.board import Board
from warbringers.core.game_state import GameState
from warbringers.core.player import Player
# Import the base test class
from tests.agents.test_mcts_agent_base import BaseMCTSAgentTests


# --- End of imports ---

# Inherits from the base test class AND unittest.TestCase
class TestSamplingMCTSAgent(BaseMCTSAgentTests, unittest.TestCase):
    """Unit tests for the SamplingMCTS agent."""

    def setUp(self):
        """Initial setup specific for SamplingMCTSAgent."""
        # Find the project path
        project_root = Path(os.path.abspath(os.path.dirname(__file__))).parent.parent
        
        # Create an army manager
        self.army_manager = ArmyManager()
        
        # Load faction units from JSON files
        self.army_manager.load_faction_units_from_json(str(project_root / "data/army_index_test.json"))
        
        # Load army lists for testing
        army_list1 = self.army_manager.load_army_list_from_json(str(project_root / "data/army_list_test1.json"))
        army_list2 = self.army_manager.load_army_list_from_json(str(project_root / "data/army_list_test1.json"))

        # Create a specific configuration for Sampling MCTS
        self.config = SamplingMCTSConfig(
            iterations=10,  # Low value for tests
            max_rollout_depth=1,
            opponent_agent=OSLAAgent(),
            samples_per_expansion=3 # A low number for the expansion test
        )
        
        # Create specific MCTS agent for Sampling
        self.agent = SamplingMCTSAgent(deterministic=True, config=self.config)
        self.agent.team = 0  # Assign team
        
        # Load board and create test players
        self.board = Board.load_from_json(str(project_root / "data/board_test1.json"))
        
        # Create players
        self.player1 = Player(army_list1, team=0, agent=self.agent)
        self.player2 = Player(army_list2, team=1, agent=OSLAAgent())
        
        # Create warbringers state
        self.game_state = GameState([self.player1, self.player2], self.board, turn=1, max_turns=6, current_player_idx=0)
        
        # Simulate unit deployment
        deploy_area1 = self.board.deployment_areas[0]
        deploy_area2 = self.board.deployment_areas[1]
        
        self.player1.deploy(deploy_area1, board=self.board)
        self.player2.deploy(deploy_area2, board=self.board)
        
        # Register units in the state
        for unit in self.player1._deployed_units:
            if unit:
                self.game_state.register_unit(unit)
            self.board.place_unit(unit)
        
        for unit in self.player2._deployed_units:
            if unit:
                self.game_state.register_unit(unit)
            self.board.place_unit(unit)

    # --- Common tests inherited from BaseMCTSAgentTests --- 
    # test_initialization, test_reset, test_start_turn, test_get_orders_structure,
    # test_node_creation_and_basic_methods, test_ucb_scores, test_action_generation_called,
    # test_cache_optimization, test_mcts_search_time_limit, test_mcts_search_core_loop_calls,
    # test_rollout_logic, test_backpropagate_logic
    # (No need to redefine them here)

    # --- Specific tests for Sampling MCTS --- 
    def test_mcts_expansion_sampling(self):
        """
        Test the sampling mechanism in the expansion phase specific to Sampling.
        """
        # Create a node for expansion
        # Make sure the game_state has a valid current player
        if not self.game_state.current_player:
             self.skipTest("GameState has no current player for test_mcts_expansion_sampling")
        node = MCTSNode(rng=self.agent.rng, game_state=copy.copy(self.game_state))

        # Verify that initially it can be expanded (because untried_actions is None)
        self.assertTrue(self.agent._can_expand_further(node), "Initially, the node should be expandable")

        # Patch the action generator to control the returned samples
        # Use the number of samples configured in setUp
        num_samples = self.agent.mcts_config.samples_per_expansion
        with patch.object(self.agent.action_generator, 'generate_multiple_action_sets') as mock_generate:
            # Prepare sample actions for the mock (we use simple dicts)
            sample_actions = [{'id': i} for i in range(num_samples)]
            mock_generate.return_value = sample_actions.copy() # Return a copy to avoid modifying it

            # --- First Expansion --- 
            # Verify that _can_expand_further is True before expanding
            self.assertTrue(self.agent._can_expand_further(node), "It should be expandable before the first expansion")
            expanded_node_1 = self.agent._expand(node)

            # Verify that generate_multiple_action_sets was called once with the correct arguments
            # We use ANY for the fourth argument (all_possible_orders) because it can vary in each execution
            mock_generate.assert_called_once_with(node.game_state, self.agent.team, num_samples, 
                                                ANY,
                                                self.agent.mcts_config.sampling_bias)

            # Verify that untried_actions was set in the node
            self.assertIsNotNone(node.untried_actions, "untried_actions should have been initialized")
            self.assertEqual(len(node.untried_actions), num_samples - 1)

            # Verify that the expanded node is a child of the original node
            self.assertEqual(expanded_node_1.parent, node)
            self.assertIn(expanded_node_1.action, sample_actions, "The child's action should be one of the samples")

            # --- Subsequent Expansions --- 
            # Expand until samples are exhausted
            for i in range(num_samples - 1):
                # Verify that it can still be expanded
                self.assertTrue(self.agent._can_expand_further(node),
                                f"It should be expandable in iteration {i+1}")
                _ = self.agent._expand(node)
                # Verify that generate_multiple_action_sets was not called again
                mock_generate.assert_called_once()
                # Verify that another action from the untried ones was used
                self.assertEqual(len(node.untried_actions), num_samples - 2 - i)

            # Verify that there are no more untried actions
            self.assertEqual(len(node.untried_actions), 0)

            # Verify that now _can_expand_further returns False
            self.assertFalse(self.agent._can_expand_further(node),
                             "The node should not be expandable after exhausting the samples")



if __name__ == '__main__':
    unittest.main() 