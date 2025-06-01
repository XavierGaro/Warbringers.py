"""
Implementation of an MCTS agent with sampling strategy for large action spaces.

Motivation: In wargames, each phase can have an enormous number of possible action combinations
(approx. 10^4 or more). This MCTS agent implements an approach where:
1. Each node represents a state after a complete phase, not an individual action
2. Instead of enumerating all possible action combinations, it generates a limited set
   of random valid samples, making the algorithm more efficient.
"""

from dataclasses import dataclass
from typing import override

from warbringers.agents.action_generator import ActionGenerator
from warbringers.agents.mcts_agent_base import MCTSAgent, MCTSConfig, MCTSNode
from warbringers.utils.game_logger import GameLogger, LogCategory


@dataclass
class SamplingMCTSConfig(MCTSConfig):
    """
    Configuration for the MCTS algorithm with sampling strategy.
    
    Motivation: Separating the agent's configuration parameters allows adjusting
    the MCTS behavior without modifying the agent code.
    """
    
    # Number of samples to generate per node in the expansion phase
    samples_per_expansion: int = 25



class SamplingMCTSAgent(MCTSAgent):
    """
    MCTS agent with sampling strategy for large action spaces.
    
    Motivation: In wargames with a high branching factor, it's necessary
    to adapt standard MCTS to handle enormous action spaces.
    This agent considers each complete phase as a single step (macro-action)
    and uses sampling to explore the action space.
    """
    
    def __init__(self, deterministic: bool = True, config: SamplingMCTSConfig = None):
        """
        Initializes the MCTS agent with sampling strategy.
        
        Args:
            deterministic: If True, a deterministic combat manager will be used for simulations
            config: Configuration for the MCTS agent with sampling
        """
        # Use the specific configuration if provided, or create a default one
        self.sampling_config = config if config is not None else SamplingMCTSConfig()

        # Initialize the base class with the configuration
        super().__init__(deterministic, self.sampling_config)

        # Redefine for correct typing
        self.mcts_config: SamplingMCTSConfig = self.sampling_config
        
        # Action generator
        self.action_generator = ActionGenerator(rng=self.rng)
        
        # Cache for calculated orders
        self.cached_orders = None

    @override
    def _expand(self, node: MCTSNode) -> MCTSNode:
        """
        Implements sampling-based expansion.
        Generates a set of actions the first time, then consumes one per call.
        
        Args:
            node: Node to expand
            
        Returns:
            The expanded child node or the original node if expansion wasn't possible
        """
        # Generate samples if it's the first time for this node
        if node.untried_actions is None:
            # Make sure the node's state is not null
            if node.game_state is None:
                GameLogger.error(f"[{self.__class__.__name__}]: Sampling _expand: Node {node.id} has no game_state!", LogCategory.AI)
                node.is_terminal = True  # Mark as terminal if there's no state
                node.terminal_value = -10000  # Very low value
                return node
        
            team_id = node.game_state.current_player.team if node.game_state.current_player else 0

            all_possible_orders = self.action_generator.generate_all_possible_orders(node.game_state, team_id)

            samples = self.action_generator.generate_multiple_action_sets(
                node.game_state, 
                team_id, 
                self.mcts_config.samples_per_expansion,
                all_possible_orders,
                self.mcts_config.sampling_bias
            )
            node.untried_actions = samples
            # If no actions were generated, the node is terminal
        if not node.untried_actions:
            node.is_terminal = True
            node.terminal_value = self._evaluate_state(node.game_state)
            return node  # Return node marked as terminal

        # If, after generating, there are still no actions left (or all have been consumed)
        if not node.untried_actions:
            # This theoretically shouldn't happen if _can_expand_further is called before
            GameLogger.warning(f"[{self.__class__.__name__}]: Sampling _expand: Node {node.id} has no untried actions available.",
                               LogCategory.AI)
            # Can't expand, return the original node.
            # _select should have avoided calling _expand in this case.
            return node
        
        # Select and remove a random untried action
        # Use randrange to avoid error if only 1 element remains
        action_idx = self.rng.randrange(len(node.untried_actions))
        action = node.untried_actions.pop(action_idx)
        
        # Simulate the action to get the next state using decorated methods
        next_state = self._timed_copy_state(node.game_state)
        self._timed_next(next_state, action)
        
        # Create and return the new child node
        is_opponent = next_state.current_player and next_state.current_player.team != self.team
        child = node.expand(action, next_state, is_opponent)
        GameLogger.debug(f"[{self.__class__.__name__}]: Sampling Expand: Node {node.id} -> New child {child.id}", LogCategory.AI)
        return child
    
    @override
    def _can_expand_further(self, node: MCTSNode) -> bool:
        """
        For Sampling MCTS, expansion is possible if samples haven't been generated/exhausted.
        Returns True if actions haven't been generated yet (untried_actions is None)
        or if there are still actions left in the untried_actions list.
        
        Args:
            node: Node to check for expansion possibility
            
        Returns:
            True if the node can be expanded further, False otherwise
        """
        # Can try to generate actions if untried_actions is None,
        # or can take an existing action if the list is not empty.
        return node.untried_actions is None or len(node.untried_actions) > 0
    
    @override
    def __str__(self):
        return f"SamplingMCTSAgent(team_id={self.team}, samples={self.mcts_config.samples_per_expansion}, max_depth={self.mcts_config.max_rollout_depth})"
        
