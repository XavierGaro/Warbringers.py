import random
import time
from typing import List, Optional, override

from warbringers.agents.action_generator import ActionGenerator
from warbringers.agents.agent import Agent, MovementOrder, RangedOrder, MeleeOrder
from warbringers.core.game_state import GameState
from warbringers.core.unit import Unit
from warbringers.utils.game_logger import GameLogger, LogCategory


class UniformRandomAgent(Agent):
    """
    Agent that makes random decisions to serve as a baseline for comparison.
    """

    def __init__(self, seed: Optional[int] = None) -> None:
        """
        Initializes the agent with its team and randomness parameters.
        
        Args:
            seed: Seed for the random number generator (optional)
        """
        super().__init__()

        # Initialize the random number generator
        if seed is None:
            # If no seed is provided, use the current time
            seed = int(time.time_ns() * 1000) & 0xFFFFFFFF
            self.resetable_seed = True
        else:
            self.resetable_seed = False

        self.rng = random.Random(seed)
        self.seed = seed

        self.action_generator = ActionGenerator(self.rng)
        self.evaluations_count = 1

        GameLogger.info(f"[{self.__class__.__name__}]: Initialized with seed: {seed}", LogCategory.AI)

    @override
    def get_orders(self, game_state):
        """
        Gets all orders for the current turn.
        
        Args:
            game_state: Current warbringers state
            
        Returns:
            Dictionary with orders by type
        """
        orders = super().get_orders(game_state)

        # Record the evaluation
        if self.stats_collector and self.stats_collector.is_enabled():
            self.stats_collector.record_agent_evaluations(self.team, game_state.turn, self.evaluations_count)

        return orders

    @override
    def reset(self):
        """
        Resets the agent's internal state, generating a new random seed if needed.
        """
        if self.resetable_seed:
            self.seed = int(time.time_ns() * 1000) & 0xFFFFFFFF
            self.rng.seed(self.seed)
            GameLogger.info(f"[{self.__class__.__name__}]: Reset with new seed: {self.seed}", LogCategory.AI)

    @override
    def get_movement_orders(self, friendly_units: List[Unit], enemy_units: List[Unit], game_state) -> List[
        MovementOrder]:
        """
        Determines random movement orders for the player's units.
        
        Args:
            friendly_units: List of friendly units
            enemy_units: List of enemy units
            game_state: Current warbringers state
            
        Returns:
            List of movement orders
        """
        if not friendly_units: return []
        valid_orders = self.action_generator.generate_movement_orders(game_state, friendly_units)

        return self.action_generator.select_random_uniform_movement_orders(game_state, valid_orders)

    @override
    def get_ranged_orders(self, friendly_units: List[Unit], game_state: GameState) -> List[RangedOrder]:
        """
        Determines random ranged attack orders for the player's units.

        Args:
            friendly_units: List of friendly units
            game_state: Current warbringers state

        Returns:
            List of ranged attack orders
        """
        if not friendly_units: return []

        valid_orders = self.action_generator.generate_valid_ranged_orders(game_state, friendly_units)
        return self.action_generator.select_random_ranged_orders(game_state, valid_orders)

    @override
    def get_melee_orders(self, friendly_units: List[Unit], game_state) -> List[MeleeOrder]:
        """
        Determines random melee combat orders for the player's units.
        
        Args:
            friendly_units: List of friendly units
            game_state: Current warbringers state
            
        Returns:
            List of combat orders
        """
        valid_orders = self.action_generator.generate_valid_melee_orders(game_state, friendly_units)
        return self.action_generator.select_random_melee_orders(game_state, valid_orders)

    def __str__(self):
        return f"UniformRandomAgent(team_id={self.team})" if self.resetable_seed else f"UniformRandomAgent(team_id={self.team}, seed={self.seed})"
