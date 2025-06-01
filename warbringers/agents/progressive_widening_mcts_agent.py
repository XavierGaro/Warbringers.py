# progressive_widening_mcts_agent.py
from dataclasses import dataclass
from typing import Dict, Set, override

from warbringers.agents.mcts_agent_base import MCTSAgent, MCTSConfig, MCTSNode
from warbringers.utils.game_logger import GameLogger, LogCategory


@dataclass
class ProgressiveWideningMCTSConfig(MCTSConfig):  # Inherits from base config
    pw_alpha: float = 0.5  # Exponent for visits (common value)
    pw_C: float = 1.0  # Widening constant (adjust as needed)


class ProgressiveWideningMCTSAgent(MCTSAgent):  # Inherits from MCTS base
    """
    MCTS agent that uses Progressive Widening (DPW) for expansion.
    The idea is to add a new child (action) only if k <= C * N(s)^alpha,
    where k is the current number of children, N(s) the visits to the parent node,
    and C and alpha are parameters.
    """

    def __init__(self, deterministic: bool = True, config: ProgressiveWideningMCTSConfig = None):
        """
        Initializes the MCTS agent with Progressive Widening.
        
        Args:
            deterministic: If True, a deterministic combat manager will be used for simulations
            config: Configuration for the MCTS agent with Progressive Widening
        """
        # Use the specific configuration if provided, or create a default one
        self.pw_config = config if config is not None else ProgressiveWideningMCTSConfig()

        # Initialize the base class with the configuration
        super().__init__(deterministic, self.pw_config)

        # Redefine for correct typing
        self.mcts_config: ProgressiveWideningMCTSConfig = self.pw_config

        # Store action keys already generated for each node to avoid duplicates
        # We use the node ID as key because MCTSNode objects are mutable
        self._generated_action_keys: Dict[int, Set[str]] = {}

    @override
    def reset(self):
        """Resets the agent to its initial state."""
        super().reset()
        self._generated_action_keys = {}  # Clear on reset

    @override
    def _expand(self, node: MCTSNode) -> MCTSNode:
        """
        Attempts to expand the node by generating ONE new UNIQUE candidate action
        if the Progressive Widening condition allows it.
        Returns the new child node if successful, or the original node if it fails.
        
        Args:
            node: Node to expand
            
        Returns:
            The expanded child node or the original node if expansion wasn't possible
        """
        # _select has already determined that _can_expand_further is True.
        # Now we try to generate a *new* action for this node.

        # Initialize set for this node if it doesn't exist (using ID)
        if node.id not in self._generated_action_keys:
            self._generated_action_keys[node.id] = set()

        # Make sure the node's state is not null
        if node.game_state is None:
            GameLogger.error(f"[{self.__class__.__name__}]: PW _expand: Node {node.id} has no game_state!", LogCategory.AI)
            node.is_terminal = True
            node.terminal_value = self._evaluate_state(node.game_state)
            return node  # Return node marked as terminal

        team_id = node.game_state.current_player.team if node.game_state.current_player else 0

        # Generate possible orders only once
        all_possible_orders = self.action_generator.generate_all_possible_orders(node.game_state, team_id)

        # Limit attempts to avoid infinite loops if it's difficult to find a new action
        max_tries = 15
        for _ in range(max_tries):

            # Generate a candidate action using the configured sampling strategy
            candidate_action = self.action_generator.generate_action_set(
                node.game_state, team_id, all_possible_orders, self.mcts_config.sampling_bias)

            # Get its unique key
            candidate_key = node._get_action_key(candidate_action)

            # Check if this action has already been generated for this node
            if candidate_key not in self._generated_action_keys[node.id]:
                # New action found!
                self._generated_action_keys[node.id].add(candidate_key)

                # Simulate the new action to get the next state using decorated methods
                next_state = self._timed_copy_state(node.game_state)
                self._timed_next(next_state, candidate_action)

                # Create and return the new child node
                is_opponent = next_state.current_player and next_state.current_player.team != self.team
                child = node.expand(candidate_action, next_state, is_opponent)
                GameLogger.debug(f"[{self.__class__.__name__}]: PW Expand: Node {node.id} -> New child {child.id} (Action: {candidate_key[:30]}...)", LogCategory.AI)
                return child  # Return the new child

        # If attempts are exceeded without finding a unique action
        GameLogger.warning(
            f"[{self.__class__.__name__}]: PW _expand: Could not generate unique action for node {node.id} after {max_tries} attempts.",
            LogCategory.AI)
        # Could not expand (no new action found), return the original node.
        # The next call to _select might try to expand again if PW allows it,
        # or descend to an existing child if not.
        return node

    def _pw_condition(self, node: MCTSNode) -> bool:
        """
        Evaluates the Progressive Widening condition: k <= C * N(s)^alpha
        
        Args:
            node: Node to evaluate
            
        Returns:
            True if the node should be widened, False otherwise
        """
        # Cannot widen if the node is terminal
        if node.is_terminal:
            return False

        # Always try to generate the first child if there are none
        # if not node.children:
        #     return True # Commented: Let the formula decide even for the first child.

        k = len(node.children)  # Current number of children (tried actions)
        # Use 1 visit minimum to avoid log(0) or power of 0
        visits = max(node.visits, 1)
        alpha = max(self.mcts_config.pw_alpha, 1e-9)  # Ensure alpha > 0

        # PW condition
        should_widen = k <= self.mcts_config.pw_C * (visits ** alpha)
        GameLogger.debug(f"[{self.__class__.__name__}]: PW Check Node {node.id}: k={k}, N={node.visits}, C={self.mcts_config.pw_C}, alpha={alpha} -> Widen={should_widen}", LogCategory.AI)
        return should_widen

    @override
    def _can_expand_further(self, node: MCTSNode) -> bool:
        """
        For Progressive Widening, we can try to add another child
        if the PW condition (k <= C * N^alpha) is met.
        
        Args:
            node: Node to check for expansion possibility
            
        Returns:
            True if the node can be expanded further, False otherwise
        """
        return self._pw_condition(node)

    @override
    def __str__(self):
        return f"ProgressiveWideningMCTSAgent(team_id={self.team}, max_depth={self.mcts_config.max_rollout_depth})"

