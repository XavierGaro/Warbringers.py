# tests/agents/test_progressive_widening_mcts_agent.py
import copy
import os
import unittest
from pathlib import Path
from unittest.mock import patch

# --- Project imports ---
from warbringers.agents.agent import MovementOrder
# Import the base MCTSNode and OSLA
from warbringers.agents.mcts_agent_base import MCTSNode
from warbringers.agents.osla_agent import OSLAAgent
# Use the specific PW class and its config
from warbringers.agents.progressive_widening_mcts_agent import ProgressiveWideningMCTSAgent, ProgressiveWideningMCTSConfig
from warbringers.rules.army_manager import ArmyManager
from warbringers.core.board import Board
from warbringers.core.game_state import GameState
from warbringers.core.models import Movement
from warbringers.core.player import Player
# Import the base test class
from tests.agents.test_mcts_agent_base import BaseMCTSAgentTests


# --- End of imports ---

# Inherits from the base test class AND unittest.TestCase
class TestProgressiveWideningMCTSAgent(BaseMCTSAgentTests, unittest.TestCase):
    """Unit tests for the ProgressiveWideningMCTSAgent."""

    def setUp(self):
        """Initial setup specific for ProgressiveWideningMCTSAgent."""
        # Find the project path
        project_root = Path(os.path.abspath(os.path.dirname(__file__))).parent.parent

        # Create an army manager
        self.army_manager = ArmyManager()

        # Load faction units from JSON files
        self.army_manager.load_faction_units_from_json(str(project_root / "data/army_index_test.json"))

        # Load army lists for testing
        army_list1 = self.army_manager.load_army_list_from_json(str(project_root / "data/army_list_test1.json"))
        army_list2 = self.army_manager.load_army_list_from_json(str(project_root / "data/army_list_test1.json"))

        # Create a specific configuration for Progressive Widening MCTS
        self.config = ProgressiveWideningMCTSConfig(
            iterations=10,  # Low value for tests
            max_rollout_depth=1,
            sampling_bias=1,
            opponent_agent=OSLAAgent(),
            pw_alpha=0.5, # Typical values for PW
            pw_C=1.0
        )

        # Create the PW-specific MCTS agent
        self.agent = ProgressiveWideningMCTSAgent(deterministic=True, config=self.config)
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
    # (No need to redefine them here)

    # --- Specific tests for Progressive Widening MCTS --- 
    def test_mcts_expansion_pw(self):
        """
        Test the Progressive Widening (PW) expansion mechanism.
        Verify that the condition k <= C * N^alpha is met and unique actions are generated.
        """
        # Root node for testing
        if not self.game_state.current_player:
             self.skipTest("GameState has no current player for test_mcts_expansion_pw")
        root_node = MCTSNode(rng=self.agent.rng, game_state=copy.copy(self.game_state))
        root_node.visits = 10 # Give it some initial visits

        # PW configuration from the agent
        C = self.agent.mcts_config.pw_C
        alpha = self.agent.mcts_config.pw_alpha

        # --- First Expansion (k=0) --- 
        # Calculate PW limit: C * N^alpha = 1.0 * 10^0.5 ~= 3.16
        pw_limit = C * (root_node.visits ** alpha)
        self.assertLessEqual(0, pw_limit, "k=0 should always be <= PW limit")
        self.assertTrue(self.agent._can_expand_further(root_node), "Should be able to expand with k=0")

        # Mock generate_random_uniform_action_set to return controlled actions
        # CORRECTION: Use valid action structure ({'movement':[], 'ranged':[], 'melee':[]})
        def create_mock_action(i):
            # Create a minimal valid structure, using 'i' to differentiate the key
            return {
                'movement': [MovementOrder(unit_id=i, movement_type=Movement.HALT, source_position=(0,0), target_position=(0,0))],
                'ranged': [],
                'melee': []
            }

        # Generate simulated actions with the correct structure
        mock_actions = [create_mock_action(i) for i in range(1, 25)] # 24 unique actions
        mock_actions.append(create_mock_action(1)) # Add a duplicate (based on unit_id=1)

        with patch.object(self.agent.action_generator, 'generate_random_biased_action_set', side_effect=mock_actions) as mock_generate:
            # Expand 1
            child1 = self.agent._expand(root_node)
            self.assertIsNot(child1, root_node, "_expand should return a new child node (1)")
            self.assertEqual(len(root_node.children), 1)
            self.assertEqual(mock_generate.call_count, 1)
            # Use the first action generated by the mock for key checking
            first_mock_action = mock_actions[0]
            self.assertIn(root_node._get_action_key(first_mock_action), self.agent._generated_action_keys[root_node.id])

            # --- Second Expansion (k=1) ---
            self.assertTrue(self.agent._can_expand_further(root_node), "Should be able to expand with k=1 and N=10")
            child2 = self.agent._expand(root_node)
            self.assertIsNot(child2, root_node, "_expand should return a new child node (2)")
            self.assertEqual(len(root_node.children), 2)
            self.assertEqual(mock_generate.call_count, 2)
            second_mock_action = mock_actions[1] # The second action from the side_effect
            self.assertIn(root_node._get_action_key(second_mock_action), self.agent._generated_action_keys[root_node.id])

            # --- Third Expansion (k=2) ---
            self.assertTrue(self.agent._can_expand_further(root_node), "Should be able to expand with k=2 and N=10")
            child3 = self.agent._expand(root_node)
            self.assertIsNot(child3, root_node, "_expand should return a new child node (3)")
            self.assertEqual(len(root_node.children), 3)
            self.assertEqual(mock_generate.call_count, 3)
            third_mock_action = mock_actions[2] # The third action from the side_effect
            self.assertIn(root_node._get_action_key(third_mock_action), self.agent._generated_action_keys[root_node.id])

            # --- Fourth Expansion (k=3) ---
            # k=3 is <= pw_limit (~3.16), so it should still expand
            self.assertTrue(self.agent._can_expand_further(root_node), "Should be able to expand with k=3 and N=10")
            child4 = self.agent._expand(root_node)
            self.assertIsNot(child4, root_node, "_expand should return a new child node (4)")
            self.assertEqual(len(root_node.children), 4)
            self.assertEqual(mock_generate.call_count, 4)
            fourth_mock_action = mock_actions[3] # The fourth action from the side_effect
            self.assertIn(root_node._get_action_key(fourth_mock_action), self.agent._generated_action_keys[root_node.id])

            # --- Fifth Expansion (k=4) ---
            # k=4 is > pw_limit (~3.16), now it should not expand further
            self.assertFalse(self.agent._can_expand_further(root_node), "Should NOT be able to expand with k=4 and N=10")
            # To test _expand directly in this limit scenario:
            
            # NEW IMPLEMENTATION: 
            # Instead of forcing the same duplicate action to be generated repeatedly,
            # we directly patch the _get_action_key method to always return
            # a key that is already in _generated_action_keys[root_node.id]
            
            # First, make sure there is at least one key in the set
            first_key = root_node._get_action_key(mock_actions[0])
            self.assertIn(first_key, self.agent._generated_action_keys[root_node.id], "There should be at least one saved key for the failure test")
            
            # Now force PW to allow expansion and the key to always be the first one
            with patch.object(self.agent, '_pw_condition', return_value=True):
                with patch.object(MCTSNode, '_get_action_key', return_value=first_key):
                    # These patches will make any generated action be considered a duplicate
                    result_node_fail = self.agent._expand(root_node)
                    # Verify that it returned the original node when failing
                    self.assertIs(result_node_fail, root_node, "When generating only duplicate actions, _expand should return the original node")
                    # The number of children should not change
                    self.assertEqual(len(root_node.children), 4, "The number of children should not change if expansion fails due to duplicates")
                    
            # Cleanup: we don't need to verify the number of calls in this case,
            # as the failure is due to our mock and not the algorithm itself


if __name__ == '__main__':
    unittest.main() 