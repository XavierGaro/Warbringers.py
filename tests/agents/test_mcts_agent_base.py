# tests/agents/test_mcts_agent_base.py
import copy
import random
import time
import unittest
from unittest.mock import patch, MagicMock

# --- Project imports ---
from warbringers.agents.agent import MovementOrder, RangedOrder, MeleeOrder
from warbringers.agents.mcts_agent_base import MCTSAgent, MCTSConfig, MCTSNode  # Use the base
from warbringers.core.models import Movement


# --- End imports ---

class BaseMCTSAgentTests:
    """
    Base class (NOT a TestCase) with common tests for any MCTS agent.
    Subclasses MUST:
    1. Inherit from this class AND unittest.TestCase.
    2. Implement setUp to initialize:
       - self.config (the specific MCTSConfig)
       - self.agent (the instance of the specific MCTS agent)
       - self.game_state (a valid GameState)
       - self.player1 (the player associated with the agent)
       - self.player2 (the opponent player)
       - self.army_manager (if needed for setup)
       - self.board (the board)
    """
    # setUp will be implemented in subclasses
    def setUp(self):
        raise NotImplementedError("Subclasses must implement setUp")

    def test_initialization(self):
        """Tests the base initialization of the MCTS agent."""
        self.assertIsInstance(self.agent, MCTSAgent) # Verify it inherits from the base
        self.assertIsInstance(self.agent.mcts_config, MCTSConfig) # Verify base config
        self.assertEqual(self.agent.team, 0)
        self.assertIsNone(self.agent.current_root)

    def test_reset(self):
        """Tests the base reset method of the MCTS agent."""
        # Create an artificial root node
        self.agent.current_root = MCTSNode(rng=self.agent.rng)
        self.agent.search_stats = {"test": "data"}
        self.agent.cached_orders = {"some": "order"}
        self.agent.trees_by_turn = {1: "tree_data"}

        # Reset agent
        self.agent.reset()

        # Verify that the state has been reset
        self.assertIsNone(self.agent.current_root)
        self.assertEqual(self.agent.search_stats, {})
        self.assertIsNone(self.agent.cached_orders)

    def test_start_turn(self):
        """Tests the base start_turn method of the MCTS agent."""
        # Create an artificial root node and cache
        self.agent.current_root = MCTSNode(rng=self.agent.rng)
        self.agent.cached_orders = {"some": "order"}

        # Start new turn
        self.agent.start_turn()

        # Verify that the tree and cache are reset
        self.assertIsNone(self.agent.current_root)
        self.assertIsNone(self.agent.cached_orders)

    def test_get_orders_structure(self):
        """Tests that the get_orders method returns the expected structure."""
        # Make sure the agent is assigned to the player
        self.player1.agent = self.agent
        self.agent.team = self.player1.team

        # Execute get_orders (may call _run_mcts_search)
        # We use patch to avoid the complete execution of the search if it's slow
        with patch.object(self.agent, '_run_mcts_search', return_value={'movement': [], 'ranged': [], 'melee': []}) as mock_search:
            orders = self.agent.get_orders(self.game_state)

        # Verify structure of the returned dictionary
        self.assertIsInstance(orders, dict)
        self.assertIn('movement', orders)
        self.assertIn('ranged', orders)
        self.assertIn('melee', orders)
        self.assertIsInstance(orders['movement'], list)
        self.assertIsInstance(orders['ranged'], list)
        self.assertIsInstance(orders['melee'], list)


    def test_node_creation_and_basic_methods(self):
        """Tests the creation and basic functionality of MCTS nodes."""
        node = MCTSNode(rng=self.agent.rng, game_state=self.game_state)

        # Verify initial state of the node
        self.assertEqual(node.visits, 0)
        self.assertEqual(node.value_sum, 0.0)
        self.assertFalse(node.is_terminal)
        self.assertTrue(node.is_leaf())
        self.assertIsNotNone(node.id) # Verify it has an ID

        # Test update
        node.update(10.0)
        self.assertEqual(node.visits, 1)
        self.assertEqual(node.value_sum, 10.0)
        self.assertEqual(node.get_mean_value(), 10.0)

        # Test basic expansion (just creates the child, doesn't validate the action)
        # Create a simple simulated action
        # Make sure player1 has deployed units
        if not self.player1._deployed_units:
             self.skipTest("Player 1 doesn't have deployed units for test_node_creation")
        mock_action = {'movement': [MovementOrder(unit_id=self.player1._deployed_units[0].id, movement_type=Movement.HALT, source_position=(0,0), target_position=(0,0))]}
        child = node.expand(mock_action, copy.copy(self.game_state), False)
        self.assertIsInstance(child, MCTSNode)
        self.assertEqual(child.parent, node)
        self.assertEqual(child.action, mock_action)
        self.assertFalse(child.is_opponent)
        self.assertFalse(node.is_leaf()) # No longer a leaf
        self.assertIn(node._get_action_key(mock_action), node.children) # Verify it's in the dict

    def test_ucb_scores(self):
        """Directly tests the UCB calculation function under different scenarios."""
        # Use a fixed RNG for this specific test to ensure reproducibility
        test_rng = random.Random(42)
        root = MCTSNode(rng=test_rng, game_state=self.game_state)
        root.visits = 1 # Give a visit to the root to avoid implicit division by zero

        # Case 1: Unvisited node has infinite UCB
        unvisited_node = MCTSNode(rng=test_rng, parent=root, action={"id": 1}, game_state=self.game_state, is_opponent=False)
        unvisited_node.visits = 0
        self.assertEqual(unvisited_node.get_ucb_score(exploration_weight=1.0), float('inf'),
                         "An unvisited node must have an infinite UCB value")

        # Case 2: Opponent node inverts its mean value
        opponent_node = MCTSNode(rng=test_rng, parent=root, action={"id": 2}, game_state=self.game_state, is_opponent=True)
        opponent_node.visits = 10
        opponent_node.value_sum = 50
        self.assertEqual(opponent_node.get_mean_value(), -5.0,
                         "Opponent nodes must invert their mean value")

        # Case 3: Effect of exploration on UCB
        parent = MCTSNode(rng=test_rng, game_state=self.game_state)
        parent.visits = 100

        high_value_node = MCTSNode(rng=test_rng, parent=parent, action={"id": 3}, game_state=self.game_state, is_opponent=False)
        high_value_node.visits = 40
        high_value_node.value_sum = 200 # Mean: 5

        low_visits_node = MCTSNode(rng=test_rng, parent=parent, action={"id": 4}, game_state=self.game_state, is_opponent=False)
        low_visits_node.visits = 10
        low_visits_node.value_sum = 30 # Mean: 3

        ucb_high_value_low_exp = high_value_node.get_ucb_score(exploration_weight=0.1)
        ucb_low_visits_low_exp = low_visits_node.get_ucb_score(exploration_weight=0.1)
        ucb_high_value_high_exp = high_value_node.get_ucb_score(exploration_weight=10.0)
        ucb_low_visits_high_exp = low_visits_node.get_ucb_score(exploration_weight=10.0)

        self.assertGreater(ucb_high_value_low_exp, ucb_low_visits_low_exp,
                           "With low exploration, the node with higher value should have higher UCB")
        self.assertGreater(ucb_low_visits_high_exp, ucb_high_value_high_exp,
                           "With high exploration, the node with fewer visits should have higher UCB")

    def test_action_generation_called(self):
        """Tests that the action generator is used (indirectly via _run_mcts_search -> _expand/_rollout)."""
        # Verify that there are registered units
        if not self.game_state.units_registry or not self.player1._deployed_units:
            self.skipTest("There are no friendly units deployed for this test")

        # Force a small MCTS search and verify that the generator was called
        original_iterations = self.agent.mcts_config.iterations
        self.agent.mcts_config.iterations = 1 # Only 1 iteration
        self.agent.mcts_config.time_limit_ms = 5000 # Enough time for 1 iter

        # We use patch to spy on calls to action_generator
        # We need to spy on specific methods like generate_random_uniform_action_set or generate_multiple_action_sets
        with patch.object(self.agent.action_generator, 'generate_random_biased_action_set', wraps=self.agent.action_generator.generate_random_biased_action_set) as mock_random_gen:
             # The call to _expand might use generate_multiple_action_sets depending on the subclass
             with patch.object(self.agent.action_generator, 'generate_multiple_action_sets', wraps=self.agent.action_generator.generate_multiple_action_sets) as mock_multi_gen:
                 self.agent.get_orders(self.game_state) # Execute the logic that triggers the search

                 # Verify that at least one of the generation methods was called
                 # (The rollout always calls generate_random_uniform_action_set)
                 # (_expand will call one or the other depending on the strategy)
                 self.assertTrue(mock_random_gen.called or mock_multi_gen.called,
                                 "The action generator (random or multiple) should have been called during the MCTS search.")
        # Restore iterations
        self.agent.mcts_config.iterations = original_iterations


    @patch('warbringers.agents.mcts_agent_base.MCTSAgent._run_mcts_search')
    def test_cache_optimization(self, mock_run_mcts):
        """Tests that the order cache at the agent level works."""
        # Mock for _run_mcts_search that returns a simulated result
        mock_orders = {
            'movement': [MovementOrder(unit_id=1, movement_type=Movement.MOVE, source_position=(0,0), target_position=(1,1))],
            'ranged': [RangedOrder(unit_id=2, target_unit_id=3)],
            'melee': [MeleeOrder(unit_id=4, target_unit_id=5)]
        }
        mock_run_mcts.return_value = mock_orders

        # Make sure the agent is assigned to the player
        self.player1.agent = self.agent
        self.agent.team = self.player1.team

        # Get unit IDs (not critical for this cache test)
        friendly_units = [u.id for u in self.player1._deployed_units if u]
        enemy_units = [u.id for u in self.player2._deployed_units if u]

        # --- First call (should execute the search) ---
        #print("Call 1 to get_orders...")
        orders1 = self.agent.get_orders(self.game_state)
        mock_run_mcts.assert_called_once() # Verify that the search was executed
        self.assertEqual(orders1, mock_orders)

        # --- Subsequent calls (should use the cache) ---
        #print("Call to get_movement_orders...")
        movement = self.agent.get_movement_orders(friendly_units, enemy_units, self.game_state)
        mock_run_mcts.assert_called_once() # Should NOT have been called again
        self.assertEqual(movement, mock_orders['movement'])

        #print("Call to get_ranged_orders...")
        ranged = self.agent.get_ranged_orders(friendly_units, self.game_state)
        mock_run_mcts.assert_called_once() # Should NOT have been called again
        self.assertEqual(ranged, mock_orders['ranged'])

        #print("Call to get_melee_orders...")
        melee = self.agent.get_melee_orders(friendly_units, self.game_state)
        mock_run_mcts.assert_called_once() # Should NOT have been called again
        self.assertEqual(melee, mock_orders['melee'])

        #print("Call 2 to get_orders...")
        orders2 = self.agent.get_orders(self.game_state)
        mock_run_mcts.assert_called_once() # Should NOT have been called again
        self.assertEqual(orders2, mock_orders)

    def test_mcts_search_time_limit(self):
        """Test that _run_mcts_search respects the time limit."""
        # Simulate time: start at 0 and increase by 100ms on each call
        # Configure so that each iteration takes 100ms
        time_values = [
            0.0,  # Initial time
            0.1,  # After first iteration: +100ms
            0.2,  # After second iteration: +100ms
            0.3,  # After third iteration: +100ms
            0.4,  # After fourth iteration: +100ms
            0.5,  # After fifth iteration: +100ms
            0.6,  # For any additional time checks...
            0.7,
            0.8,
            0.9,
            1.0,
            1.1,
            1.2,
            1.3,
            1.4,
            1.5, 
            1.6,
            1.7,
            1.8,
            1.9,
            2.0  # Add more values to avoid IndexError if there are more calls than expected
        ]
        
        # Mock for game_state
        mock_game_state = MagicMock()
        mock_game_state.turn = 1
        mock_game_state.copy.return_value = mock_game_state
        
        # Mock for the selected node, which is always terminal to simplify
        # this avoids calling expand and rollout
        mock_selected_node = MagicMock()
        mock_selected_node.is_terminal = True
        mock_selected_node.terminal_value = 42.0
        
        # Patch time.time() to return predefined values
        with patch('time.time', side_effect=time_values):
            # Configure the agent to use a time limit of 200ms
            # should allow only 2 iterations (each takes 100ms)
            self.agent.mcts_config.evaluation_config.time_limit_ms = 200
            self.agent.mcts_config.iterations = 1000  # High value so the limit is by time
            
            # Mock to count calls to _select, which is called once per iteration
            with patch.object(self.agent, '_select', return_value=mock_selected_node) as mock_select:
                # Also patch _backpropagate to avoid errors
                with patch.object(self.agent, '_backpropagate') as mock_backpropagate:
                    # Execute the search with time limit
                    result = self.agent._run_mcts_search(mock_game_state)
                    
                    # Verify number of calls to _select (2 iterations)
                    self.assertEqual(mock_select.call_count, 2, 
                                   "Should execute 2 complete iterations within the 200ms limit")

    def test_mcts_search_core_loop_calls(self):
        """Test that _run_mcts_search correctly calls the MCTS cycle methods."""
        # Create a mock for game_state
        mock_game_state = MagicMock()
        mock_game_state.turn = 1
        mock_game_state.copy.return_value = mock_game_state
        
        # Configure the agent to execute only one iteration
        original_iterations = self.agent.mcts_config.iterations
        original_time_limit = self.agent.config.time_limit_ms
        self.agent.mcts_config.iterations = 1
        self.agent.time_limit_ms = 5000  # Enough time for one iteration
        
        # Patch the MCTS cycle methods to verify they are called
        with patch.object(self.agent, '_select') as mock_select:
            with patch.object(self.agent, '_expand') as mock_expand:
                with patch.object(self.agent, '_rollout', return_value=42.0) as mock_rollout:
                    with patch.object(self.agent, '_backpropagate') as mock_backpropagate:
                        # Configure the behavior of _select and _can_expand_further
                        selected_node = MagicMock()
                        selected_node.is_terminal = False
                        # Important: untried_actions must be None for _can_expand_further to return True
                        selected_node.untried_actions = None 
                        mock_select.return_value = selected_node
                        
                        # Configure the behavior of _expand
                        expanded_node = MagicMock()
                        expanded_node.is_terminal = False
                        mock_expand.return_value = expanded_node
                        
                        # To ensure that _can_expand_further returns True
                        with patch.object(self.agent, '_can_expand_further', return_value=True):
                            # Execute the MCTS search
                            self.agent._run_mcts_search(mock_game_state)
                            
                            # Verify that all MCTS cycle methods were called at least once
                            mock_select.assert_called()
                            mock_expand.assert_called()
                            mock_rollout.assert_called()
                            mock_backpropagate.assert_called()
        
        # Restore original configuration
        self.agent.mcts_config.iterations = original_iterations
        self.agent.mcts_config.time_limit_ms = original_time_limit

    def test_rollout_logic(self):
        """Test of the _rollout method logic."""
        # Create a node to test the rollout
        max_depth = 3 # Maximum depth for the test
        self.agent.mcts_config.max_rollout_depth = max_depth
        # Discount factor to verify the calculation
        discount_factor = self.agent.mcts_config.discount_factor

        # Create a mock of the node
        mock_node = MagicMock()
        mock_node.is_terminal = False  # Explicitly set as False
        mock_node.terminal_value = 100.0  # Different value to verify it's not used
        mock_node.game_state = MagicMock()

        # Mock for warbringers states in the rollout
        mock_state = MagicMock()
        mock_state.is_terminal.side_effect = [False, False, False, True]
        mock_player = MagicMock()
        mock_player.team = 0
        mock_state.current_player = mock_player

        # --- Mock copy.copy ---
        with unittest.mock.patch('warbringers.agents.mcts_agent_base.copy') as mock_deepcopy_module:
            mock_deepcopy_module.copy.return_value = mock_state  # Configure copy.copy() to return mock_state

            # Mock for forward_model.next (previously advance_game_state)
            mock_advance = MagicMock()
            self.agent.forward_model.next = mock_advance

            # Mock for action_generator.generate_random_biased_action_set
            with patch.object(self.agent.action_generator, 'generate_random_biased_action_set') as mock_generate_random:
                # Configure the return of generate_random_biased_action_set
                mock_actions = [{'movement': [], 'ranged': [], 'melee': []} for _ in range(max_depth)]
                mock_generate_random.side_effect = mock_actions

                # Configure the behavior of _evaluate_state
                base_eval_value = 42.0
                mock_evaluate = MagicMock(return_value=base_eval_value)
                self.agent._evaluate_state = mock_evaluate

                # Execute the rollout WITHIN the patch context
                result = self.agent._rollout(mock_node, time.time())

                # Verify the result with the discount applied
                # Since is_terminal is True on the fourth call, depth will be 3
                expected_depth = 3
                expected_result = base_eval_value * (discount_factor ** expected_depth)
                self.assertAlmostEqual(result, expected_result, places=5,
                                    msg=f"The rollout should return {base_eval_value} * ({discount_factor}^{expected_depth})")

                # Verify calls to generate_random_biased_action_set (WITHIN THE PATCH CONTEXT)
                expected_gen_calls = expected_depth
                self.assertEqual(mock_generate_random.call_count, expected_gen_calls,
                                f"generate_random_biased_action_set should be called {expected_gen_calls} times")

                # Verify calls to forward_model.next (WITHIN THE PATCH CONTEXT)
                self.assertEqual(mock_advance.call_count, expected_depth,
                                f"forward_model.next should be called {expected_depth} times")

                # Verify calls to is_terminal (WITHIN THE PATCH CONTEXT)
                # Called once at the beginning of the loop for each iteration
                expected_is_terminal_calls = expected_depth + 1
                self.assertEqual(mock_state.is_terminal.call_count, expected_is_terminal_calls,
                                f"state.is_terminal should be called {expected_is_terminal_calls} times")

                # Verify that _evaluate_state was correctly called at the end (WITHIN THE PATCH CONTEXT)
                mock_evaluate.assert_called_once_with(mock_state)

    def test_backpropagate_logic(self):
        """
        Tests the base logic of the backpropagation phase.
        Verifies the update of visits and value_sum, including inversion for opponent.
        """
        # Create tree: root -> child (opponent) -> grandchild (self)
        root = MCTSNode(rng=self.agent.rng, game_state=copy.copy(self.game_state))
        child = root.expand({"action": "child"}, copy.copy(self.game_state), True) # is_opponent=True
        grandchild = child.expand({"action": "grandchild"}, copy.copy(self.game_state), False) # is_opponent=False

        # Initial state
        self.assertEqual(root.visits, 0)
        self.assertEqual(child.visits, 0)
        self.assertEqual(grandchild.visits, 0)
        self.assertEqual(root.value_sum, 0.0)
        self.assertEqual(child.value_sum, 0.0)
        self.assertEqual(grandchild.value_sum, 0.0)

        # Backpropagate from grandchild with positive reward
        reward1 = 10.0
        self.agent._backpropagate(grandchild, reward1)

        # Verify after 1st backpropagation
        self.assertEqual(grandchild.visits, 1)
        self.assertEqual(child.visits, 1)
        self.assertEqual(root.visits, 1)
        self.assertAlmostEqual(grandchild.value_sum, 10.0) # Receives +10
        self.assertAlmostEqual(child.value_sum, 10.0)      # Receives +10 (comes from non-opponent node)
        self.assertAlmostEqual(root.value_sum, -10.0)      # Receives -10 (comes from opponent node 'child')

        # Backpropagate from grandchild with negative reward
        reward2 = -5.0
        self.agent._backpropagate(grandchild, reward2)

        # Verify after 2nd backpropagation
        self.assertEqual(grandchild.visits, 2)
        self.assertEqual(child.visits, 2)
        self.assertEqual(root.visits, 2)
        self.assertAlmostEqual(grandchild.value_sum, 10.0 - 5.0) # Accumulates +10 - 5 = 5
        self.assertAlmostEqual(child.value_sum, 10.0 - 5.0)      # Accumulates +10 - 5 = 5 (comes from non-opponent node)
        self.assertAlmostEqual(root.value_sum, -10.0 - (-5.0)) # Accumulates -10 - (-5) = -5 (comes from opponent node 'child', inverts -5)

        # Backpropagate from child (opponent) with positive reward (simulating that the simulation started from child)
        reward3 = 8.0
        self.agent._backpropagate(child, reward3)

        # Verify after 3rd backpropagation
        self.assertEqual(grandchild.visits, 2) # Doesn't change
        self.assertEqual(child.visits, 3)
        self.assertEqual(root.visits, 3)
        self.assertAlmostEqual(grandchild.value_sum, 5.0) # Doesn't change
        self.assertAlmostEqual(child.value_sum, 5.0 + 8.0) # Accumulates 5 + 8 = 13
        self.assertAlmostEqual(root.value_sum, -5.0 + (-8.0)) # Accumulates -5 + (-8) = -13 (comes from opponent node 'child', inverts +8)

# Note: This class should not be executed directly. Subclasses will do it.
# if __name__ == '__main__':
#     unittest.main() # Don't run main here 