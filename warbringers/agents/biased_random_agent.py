# biased_random_agent.py
from typing import List, Optional, override

from warbringers.agents.agent import MovementOrder
from warbringers.agents.uniform_random_agent import UniformRandomAgent  # Import the base class
from warbringers.core.game_state import GameState
from warbringers.core.unit import Unit
from warbringers.utils.game_logger import GameLogger, LogCategory


class BiasedRandomAgent(UniformRandomAgent):
    """
    Random agent that uses biased/heuristic selection for movement orders,
    and uniform selection for shooting and combat.
    Inherits from UniformRandomAgent.
    """

    def __init__(self, seed: Optional[int] = None) -> None:
        """
        Initializes the random agent with bias in movement.

        Args:
            seed: Seed for the random number generator (optional)
        """

        super().__init__(seed)

        GameLogger.info(f"[{self.__class__.__name__}]: initialized (inherits seed: {self.seed})", LogCategory.AI)

    @override
    def get_movement_orders(self, friendly_units: List[Unit], enemy_unit_ids: List[Unit], game_state: GameState) -> List[MovementOrder]:
        """
        Determines movement orders using biased/heuristic selection
        over the valid actions.
        
        Args:
            friendly_units: List of friendly units
            enemy_unit_ids: List of enemy units
            game_state: Current warbringers state
            
        Returns:
            List of movement orders selected with bias
        """

        if not friendly_units: return []

        valid_orders_by_unit = self.action_generator.generate_movement_orders(game_state, friendly_units)
        return self.action_generator.select_random_biased_movement_orders(game_state, valid_orders_by_unit)

    @override
    def __str__(self):
        return f"BiasedRandomAgent(team_id={self.team})" if self.resetable_seed else f"BiasedRandomAgent(team_id={self.team}, seed={self.seed})"