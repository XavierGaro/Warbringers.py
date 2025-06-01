import copy
import math
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, override

from warbringers.agents import GreedyAgent
from warbringers.agents.action_generator import ActionGenerator
from warbringers.agents.sfp_agent import SFPAgent, SFPEvaluationConfig
from warbringers.core.forward_model import ForwardModel
from warbringers.core.game_state import GameState
from warbringers.utils.decorators import time_simulation_step
from warbringers.utils.game_logger import GameLogger, LogCategory


@dataclass
class MCTSConfig:  # Config base

    # Maximum number of iterations
    iterations: int = 10000

    # Exploration factor for UCB1
    exploration_weight: float = 1.41

    # Maximum depth for simulations
    max_rollout_depth: int = 6  # In this case, we're counting phases, not complete turns (own + opponent)

    # Agent to be used to simulate the opponent
    opponent_agent: Any = GreedyAgent()

    # Sampling strategy
    sampling_bias: float = 0.8  # Probability of using biased vs. uniform sampling (0.0 = always uniform, 1.0 = always biased)

    # Constant for temporal discounting of rewards
    discount_factor: float = 0.95

    # Multiplier to check if better signals fit, the original value used in other agents is
    # too low when applying the discount factor
    evaluation_multiplier = 100
    
    # Evaluation configuration for SFP
    evaluation_config: SFPEvaluationConfig = field(default_factory=lambda: SFPEvaluationConfig())


class MCTSNode:
    def __init__(self, rng: random.Random, game_state=None, parent=None, action=None, is_opponent=False):
        self.game_state = game_state
        self.parent = parent
        self.action = action
        self.is_opponent = is_opponent
        self.visits = 0
        self.value_sum = 0.0
        self.children = {}
        self.untried_actions = None  # Specific to Sampling, but can exist here
        self.is_terminal = False
        self.terminal_value = 0.0
        if rng is not None:
            self.rng = rng
        else:  # Fallback if rng is not passed
            self.rng = random.Random()
        # Assign a simple unique ID for debugging and dict keys
        self.id = id(self)

    def expand(self, action, next_state, is_opponent):
        """
        Expands the node by creating a new child with the given action and state.
        
        Args:
            action: Action that leads to the new state
            next_state: State resulting from the action
            is_opponent: Whether the node represents opponent's turn
            
        Returns:
            The created child node
        """
        action_key = self._get_action_key(action)
        if action_key in self.children:
            return self.children[action_key]
        child = MCTSNode(
            game_state=next_state, parent=self, action=action,
            is_opponent=is_opponent, rng=self.rng
        )
        self.children[action_key] = child
        return child

    def _get_action_key(self, action):
        """
        Generates a unique key for an action to be used as dictionary key.
        
        Args:
            action: The action to generate a key for
            
        Returns:
            String that uniquely represents the action
        """
        if not action: return "NoAction"
        key_parts = []
        # Ensure consistent order for keys
        if 'movement' in action and action['movement']:
            move_parts = [f"M{order.unit_id}:{order.movement_type.name}:{order.target_position}"
                          for order in sorted(action['movement'], key=lambda x: x.unit_id)]
            key_parts.append(','.join(move_parts))
        if 'ranged' in action and action['ranged']:
            ranged_parts = [f"R{order.unit_id}:{order.target_unit_id}"
                            for order in sorted(action['ranged'], key=lambda x: x.unit_id)]
            key_parts.append(','.join(ranged_parts))
        if 'melee' in action and action['melee']:
            melee_parts = [f"C{order.unit_id}:{order.target_unit_id}"
                           for order in sorted(action['melee'], key=lambda x: x.unit_id)]
            key_parts.append(','.join(melee_parts))
        return '|'.join(key_parts) if key_parts else "EmptyAction"

    # is_fully_expanded is not needed in the base, depends on the strategy (_can_expand_further)

    def is_leaf(self):
        """
        Checks if the node is a leaf (has no children).
        
        Returns:
            True if the node has no children, False otherwise
        """
        return len(self.children) == 0

    def get_mean_value(self):
        """
        Gets the mean value of the node, inverting it if it's an opponent node.
        
        Returns:
            Mean value of the node
        """
        if self.visits == 0: return 0.0
        value = self.value_sum / self.visits
        return -value if self.is_opponent else value

    def get_ucb_score(self, exploration_weight):
        """
        Calculates the UCB score for node selection.
        
        Args:
            exploration_weight: Weight for the exploration term
            
        Returns:
            UCB score for the node
        """
        if self.visits == 0: return float('inf')
        mean_value = self.get_mean_value()
        if self.parent is None or self.parent.visits == 0: return mean_value
        # Avoid math domain error with log(0) if parent.visits is 0 (though previous check should cover it)
        parent_visits = max(self.parent.visits, 1)
        node_visits = max(self.visits, 1)  # Avoid division by zero
        exploration_term = math.sqrt(math.log(parent_visits) / node_visits)
        exploration = exploration_weight * exploration_term
        return mean_value + exploration

    def best_child(self, exploration_weight):
        """
        Returns the best child node according to UCB score.
        
        Args:
            exploration_weight: Weight for the exploration term in UCB
            
        Returns:
            Best child node, or None if the node has no children
        """
        if not self.children: return None
        best_score = float('-inf')
        best_children = []
        # Iterate over children deterministically (sorting by key) for reproducibility in ties
        sorted_child_keys = sorted(self.children.keys())
        for key in sorted_child_keys:
            child = self.children[key]
            score = child.get_ucb_score(exploration_weight)
            if score > best_score:
                best_score = score
                best_children = [child]
            elif score == best_score:
                best_children.append(child)
        # Break ties with this node's RNG
        return self.rng.choice(best_children)

    def update(self, result):
        """
        Updates the node's statistics with the result of a simulation.
        
        Args:
            result: Reward from the simulation
        """
        self.visits += 1
        self.value_sum += result

    def __str__(self):
        # Include ID to facilitate debugging
        return f"MCTSNode(id={self.id}, V={self.visits}, Q={self.get_mean_value():.3f}, NChildren={len(self.children)})"


class MCTSAgent(SFPAgent, ABC):
    def __init__(self, deterministic: bool = True, config: MCTSConfig = None):
        """
        Initializes the base MCTS agent.
        
        Args:
            deterministic: If True, a deterministic combat manager will be used for simulations
            config: Configuration for the MCTS agent
        """
        # Use the specific configuration if provided, or create a default one
        self.mcts_config = config if config is not None else MCTSConfig()
        
        # Initialize the base class with the evaluation configuration
        super().__init__(deterministic, self.mcts_config.evaluation_config)
        
        self.team = 0
        self.current_root: Optional[MCTSNode] = None
        self.search_stats: Dict[int, Dict[str, Any]] = {}
        self.stats_collector = None

        # Initialize RNG if a seed is provided
        if self.mcts_config.evaluation_config.seed is not None:
            self.rng = random.Random(self.mcts_config.evaluation_config.seed)
        else:
            self.rng = random.Random()


        # Initialize ActionGenerator and ForwardModel (SFPAgent should have initialized forward_model)
        self.action_generator = ActionGenerator(rng=self.rng)
        if not hasattr(self, 'forward_model'):  # Fallback if SFPAgent doesn't initialize it
            self.forward_model = ForwardModel(combat_manager=self.simulation_combat_manager)

        self.cached_orders: Optional[Dict[str, List]] = None

        self.copy_count = 0
        self.advance_count = 0
        self.evaluate_count = 0


    @override
    def reset(self):
        """Resets the agent to its initial state."""
        super().reset()
        self.current_root = None
        self.search_stats = {}
        if self.mcts_config.evaluation_config.seed is not None:
            self.rng.seed(self.mcts_config.evaluation_config.seed)
        self.cached_orders = None
        GameLogger.info(f"[{self.__class__.__name__}]: MCTS base agent reset completed", LogCategory.AI)

    @override
    def start_turn(self):
        """Called at the start of the agent's turn to reset the search tree."""
        # The logic to save the tree can be optional or handled externally
        self.current_root = None
        self.cached_orders = None
        GameLogger.debug(f"[{self.__class__.__name__}]: Starting MCTS base turn, resetting tree and cache", LogCategory.AI)

    @override
    def get_orders(self, game_state):
        """
        Gets the orders for all units based on the MCTS search.
        
        Args:
            game_state: Current warbringers state
            
        Returns:
            Dictionary with orders by type {'movement': [...], 'ranged': [...], 'melee': [...]}
        """
        # Check if we've already calculated orders for THIS turn
        if self.cached_orders is not None:
            GameLogger.debug(f"[{self.__class__.__name__}]: Using cached orders for turn {game_state.turn}", LogCategory.AI)
            return self.cached_orders

        # Make sure the root exists and is up to date
        if self.current_root is None:            
            self.current_root = MCTSNode(rng=self.rng, game_state=self._timed_copy_state(game_state))

        # Run MCTS search
        is_logger_silent = GameLogger.is_silent()
        GameLogger.set_silent_mode(True)  # Silence during intensive search
        best_action = self._run_mcts_search(game_state)
        GameLogger.set_silent_mode(is_logger_silent)

        # Store in cache
        self.cached_orders = best_action if best_action else {'movement': [], 'ranged': [],
                                                              'melee': []}

        GameLogger.debug(f"[{self.__class__.__name__}]: Updated orders cache for turn {game_state.turn}", LogCategory.AI)
        return self.cached_orders

    @override
    def get_movement_orders(self, friendly_units: List[int], enemy_units: List[int], game_state: GameState):
        """
        Determines movement orders based on MCTS search.
        
        Args:
            friendly_units: List of friendly unit IDs
            enemy_units: List of enemy unit IDs
            game_state: Current warbringers state
            
        Returns:
            List of movement orders
        """
        # enemy_units is not used directly here, but kept for SFPAgent signature
        orders = self.get_orders(game_state)
        return orders.get('movement', [])

    @override
    def get_ranged_orders(self, friendly_units: List[int], game_state: GameState):
        """
        Determines ranged attack orders based on MCTS search.
        
        Args:
            friendly_units: List of friendly unit IDs
            game_state: Current warbringers state
            
        Returns:
            List of ranged attack orders
        """
        orders = self.get_orders(game_state)
        return orders.get('ranged', [])

    @override
    def get_melee_orders(self, friendly_units: List[int], game_state: GameState):
        """
        Determines melee combat orders based on MCTS search.
        
        Args:
            friendly_units: List of friendly unit IDs
            game_state: Current warbringers state
            
        Returns:
            List of melee orders
        """
        orders = self.get_orders(game_state)
        return orders.get('melee', [])

    def _run_mcts_search(self, game_state):
        """
        Runs the MCTS search algorithm to find the best action.
        
        Args:
            game_state: Current warbringers state
            
        Returns:
            The best action found by the MCTS search
        """
        # Detail level for starting search
        GameLogger.detail(f"[{self.__class__.__name__}]: Running MCTS search for turn {game_state.turn}", LogCategory.AI)
        start_time = time.time()
        turn_key = game_state.turn
        self.search_stats[turn_key] = {
            'iterations': 0, 'time_ms': 0, 'nodes': 0, 'best_value': float('-inf')
        }
        iterations = 0

        if self.current_root is None:  # Extra safety
            self.current_root = MCTSNode(rng=self.rng, game_state=self._timed_copy_state(game_state))

        while iterations < self.mcts_config.iterations:
            elapsed_time = (time.time() - start_time) * 1000
            if elapsed_time > self.mcts_config.evaluation_config.time_limit_ms:
                # Warning level is appropriate here
                GameLogger.warning(f"[{self.__class__.__name__}]: MCTS Time limit reached: {iterations} iters, {elapsed_time:.0f}ms", LogCategory.AI)
                break

            # 1. Selection
            selected_node = self._select(self.current_root)

            # If the selected node is terminal, don't expand or simulate, just backpropagate
            if selected_node.is_terminal:
                self._backpropagate(selected_node, selected_node.terminal_value)
                iterations += 1
                continue

            # 2. Expansion (if possible according to the strategy)
            node_to_simulate = selected_node
            if self._can_expand_further(selected_node):
                # _expand must return the new child node or the original node if it couldn't expand
                node_to_simulate = self._expand(selected_node)
                # If _expand failed and returned the original node, and this node IS terminal, backpropagate and continue
                if node_to_simulate == selected_node and node_to_simulate.is_terminal:
                    self._backpropagate(node_to_simulate, node_to_simulate.terminal_value)
                    iterations += 1
                    continue

            # 3. Simulation (Rollout) from the resulting node (new child or selected node)
            # If the node to simulate is terminal (e.g., _expand marked it as such), use its value
            if node_to_simulate.is_terminal:
                reward = node_to_simulate.terminal_value
            else:
                reward = self._rollout(node_to_simulate, start_time)

            # 4. Backpropagation
            self._backpropagate(node_to_simulate, reward)

            iterations += 1

        # Update final statistics
        self.search_stats[turn_key]['iterations'] = iterations
        self.search_stats[turn_key]['time_ms'] = (time.time() - start_time) * 1000
        # Counting nodes can be expensive, make it optional or do it at the end
        # self.search_stats[turn_key]['nodes'] = self._count_nodes(self.current_root)

        # Get best action and final value
        best_action = self._get_best_action()
        best_value = self._get_best_value()
        self.search_stats[turn_key]['best_value'] = best_value

        # Record the number of evaluations performed
        if self.stats_collector and self.stats_collector.is_enabled():
            self.stats_collector.record_agent_evaluations(self.team, turn_key, iterations)

        # Log final search - Detail level for summary
        GameLogger.detail(f"[{self.__class__.__name__}]: MCTS Search Turn {turn_key}: {iterations} iterations, Best Value={best_value:.2f}, Time={self.search_stats[turn_key]['time_ms']:.0f}ms", LogCategory.AI)

        return best_action

    def _select(self, node: MCTSNode) -> MCTSNode:
        """
        Selects a node to expand using UCB selection.
        
        Args:
            node: Root node to start selection from
            
        Returns:
            Selected node to expand
        """
        current_node = node
        while not current_node.is_terminal:
            # If the strategy allows expanding MORE from this node, stop here.
            if self._can_expand_further(current_node):
                return current_node
            else:
                # If we can't expand MORE (or it's already fully expanded for the strategy),
                # we must descend to the best child according to UCB.
                if current_node.is_leaf():  # If it's a leaf and not expandable, we've reached it.
                    return current_node

                best_child_node = current_node.best_child(self.mcts_config.exploration_weight)

                # Handle rare case: not expandable, not leaf, but no children (inconsistent tree?)
                if best_child_node is None:
                    # Error level is appropriate here
                    GameLogger.error(f"[{self.__class__.__name__}]: MCTS _select: Node {current_node.id} not expandable, not leaf, no children!",
                                     LogCategory.AI)
                    # Mark as terminal to avoid infinite loop
                    current_node.is_terminal = True

                    # Use the decorated _evaluate_state method
                    current_node.terminal_value = self._evaluate_state(current_node.game_state)

                    return current_node

                current_node = best_child_node
        # If we exit the loop, it's because current_node is terminal
        return current_node

    @abstractmethod
    def _expand(self, node: MCTSNode) -> MCTSNode:
        """
        Attempts to expand the node by adding a new child according to the strategy.
        Must return the new child node if expansion was successful,
        or the original node if it couldn't be expanded (e.g., no unique action found in PW).
        """
        raise NotImplementedError

    @abstractmethod
    def _can_expand_further(self, node: MCTSNode) -> bool:
        """
        Determines if the expansion strategy allows (or requires)
        adding more children to this node.
        """
        raise NotImplementedError

    def _rollout(self, node, start_time: float):
        """
        Simulates a random warbringers from the node's state to a terminal state or maximum depth.
        
        Args:
            node: Node to start the rollout from
            start_time: Start time of the search (to check time limit)
            
        Returns:
            Reward from the simulation
        """
        if node.is_terminal:
            GameLogger.debug(f"[{self.__class__.__name__}]: MCTS [rollout] terminal node {node.terminal_value}", LogCategory.AI)
            return node.terminal_value

        state = self._timed_copy_state(node.game_state)
        depth = 0

        while not state.is_terminal() and depth < self.mcts_config.max_rollout_depth:

            if (time.time() - start_time) * 1000 > self.mcts_config.evaluation_config.time_limit_ms:
                break
            current_player = state.current_player
            if not current_player:
                break  # Invalid state
            current_team = current_player.team

            # Generate action for the current player
            if current_team == self.team:

                # During rollout we have to create all combinations for each state update
                all_possible_orders = self.action_generator.generate_all_possible_orders(state, current_team)
                action_set = self.action_generator.generate_action_set(state, self.team, all_possible_orders, self.mcts_config.sampling_bias)

            else:
                # Ensure correct team_id for opponent agent
                if hasattr(self.mcts_config.opponent_agent, 'team'):
                    self.mcts_config.opponent_agent.team = current_team
                action_set = self.mcts_config.opponent_agent.get_orders(state)

            # Handle empty action
            if not action_set:
                # Warning level is appropriate
                GameLogger.warning(f"[{self.__class__.__name__}]: Agent {current_team} returned no action in rollout.", LogCategory.AI)
                action_set = {'movement': [], 'ranged': [], 'melee': []}

            # Advance the state using the decorated method
            self._timed_next(state, action_set)

            depth += 1

        # Evaluate the final state using the decorated method
        value = self._evaluate_state(state)

        # Apply discount
        return value * (self.mcts_config.discount_factor ** depth)

    def _backpropagate(self, node, reward):
        """
        Backpropagates the reward through the tree.
        
        Args:
            node: Node to start backpropagation from
            reward: Reward to backpropagate
        """
        current_node = node
        current_reward = reward
        while current_node is not None:
            current_node.update(current_reward)  # update now just does visits += 1, value_sum += reward
            # Invert the reward for the parent IF the current node is from the opponent
            parent_reward = -current_reward if current_node.is_opponent else current_reward
            current_reward = parent_reward
            current_node = current_node.parent

    def _get_best_action(self):
        """
        Gets the best action from the root's children.
        
        Returns:
            The best action found by the search
        """
        if not self.current_root or not self.current_root.children:
            # Warning level is appropriate
            GameLogger.warning(f"[{self.__class__.__name__}]: MCTS _get_best_action: No root or no children", LogCategory.AI)
            return {'movement': [], 'ranged': [], 'melee': []}  # Safe empty action

        most_visited_node = None
        max_visits = -1
        # Iterate deterministically for reproducibility in ties
        sorted_child_keys = sorted(self.current_root.children.keys())
        for key in sorted_child_keys:
            child = self.current_root.children[key]
            if child.visits > max_visits:
                max_visits = child.visits
                most_visited_node = child

        # Return empty action if no child was visited
        return most_visited_node.action if most_visited_node else {'movement': [], 'ranged': [], 'melee': []}

    def _get_best_value(self):
        """
        Gets the best value from the root's children.
        
        Returns:
            The best value found by the search
        """
        if not self.current_root or not self.current_root.children: return 0.0
        best_value = float('-inf')
        for child in self.current_root.children.values():
            value = child.get_mean_value()
            if value > best_value: best_value = value
        # If no child was visited, best_value is still -inf, return 0.0
        return best_value if best_value > float('-inf') else 0.0

    @time_simulation_step('evaluate')
    def _evaluate_state(self, state):
        """
        Evaluates a warbringers state.
        
        Args:
            state: Game state to evaluate
            
        Returns:
            Evaluation value of the state
        """
        # Use the evaluation from SFPAgent (which considers accumulated errors if present in state)
        base_eval = super()._evaluate_state(state)
        result = base_eval * self.mcts_config.evaluation_multiplier
        self.evaluate_count += 1
        GameLogger.debug(f"[{self.__class__.__name__}]: MCTS Evaluate Count {self.evaluate_count}", LogCategory.AI)

        return result

    @override
    def __str__(self):
        return f"MCTSAgent(team_id={self.team})"  # Change in subclasses

    @override
    def set_stats_collector(self, collector):
        """
        Sets the stats collector for the agent.
        
        Args:
            collector: The stats collector to use
        """
        self.stats_collector = collector

    @time_simulation_step('copy')
    def _timed_copy_state(self, game_state):
        """
        Wrapper method for game_state.copy() with timing.
        
        Args:
            game_state: Game state to copy
            
        Returns:
            Copy of the warbringers state
        """
        self.copy_count += 1
        GameLogger.debug(f"[{self.__class__.__name__}]: MCTS Copy Count {self.copy_count}", LogCategory.AI)
        return copy.copy(game_state)

    @time_simulation_step('next')
    def _timed_next(self, game_state, action):
        """
        Wrapper method for forward_model.advance_game_state() with timing.
        
        Args:
            game_state: Game state to advance
            action: Action to apply
            
        Returns:
            Error count from advancing the state
        """
        self.advance_count += 1
        GameLogger.debug(f"[{self.__class__.__name__}]: MCTS Advance Count {self.advance_count}", LogCategory.AI)

        error_count = self.forward_model.next(game_state, action)

        # Advance player and turn if necessary
        self.switch_player(game_state)

        return error_count


