from dataclasses import dataclass
from typing import override

from warbringers.agents.osla_agent import OSLAAgent, OSLAConfig
from warbringers.core.game_state import GameState
from warbringers.utils.game_logger import GameLogger, LogCategory


@dataclass
class OSLAMultiConfig(OSLAConfig):
    """
    Extended configuration for the OSLAMulti agent that includes
    specific parameters for combination evaluation.
    """
    # Maximum combination limit to evaluate to avoid combinatorial explosion
    # An initial turn with 5 units can exceed 200,000 possible orders
    # With a sufficiently large maximum number, it should always find the best solution
    # as it would try all possible combinations
    max_combinations: int = 0  # Adjust as needed, # 0 to ignore the combination limit


class OSLAMultiAgent(OSLAAgent):
    """
    Advanced implementation of a One Step Look Ahead (OSLA) agent.
    Evaluates all possible combinations of orders for all units,
    finding the best global combination instead of the best individual order for each unit.
    """

    def __init__(self, deterministic: bool = True, config: OSLAMultiConfig = None):
        """
        Initializes the OSLA Multi-action agent.

        Args:
            deterministic: If True, a deterministic combat manager will be used for simulations
            config: Configuration for the OSLA Multi agent
        """
        # Use the specific configuration if provided, or create a default one
        self.osla_config = config if config is not None else OSLAMultiConfig()

        # Initialize the base class with the configuration
        super().__init__(deterministic, self.osla_config)

    @override
    def _select_best_movement_orders(self, game_state: GameState, all_orders):
        """
        Selects the best movement orders by evaluating all possible combinations.

        Args:
            game_state: Current warbringers state
            all_orders: List of all possible movement orders

        Returns:
            List of the best movement orders to execute
        """
        if not all_orders:
            return []

        # Record the number of indicative evaluations
        self.evaluations_count += len(all_orders)

        # Group orders by unit
        orders_by_unit = {}
        for order in all_orders:
            if order.unit_id not in orders_by_unit:
                orders_by_unit[order.unit_id] = []
            orders_by_unit[order.unit_id].append(order)

        return self._select_best_order_combination(game_state, orders_by_unit, "movement")

    @override
    def _select_best_ranged_orders(self, game_state: GameState, all_orders):
        """
        Selects the best ranged attack orders by evaluating all possible combinations.

        Args:
            game_state: Current warbringers state
            all_orders: List of all possible ranged attack orders

        Returns:
            List of the best ranged attack orders to execute
        """
        if not all_orders:
            return []

        # Record the number of indicative evaluations
        self.evaluations_count += len(all_orders)

        # Group orders by unit
        orders_by_unit = {}
        for order in all_orders:

            # We cannot attack engaged units, so ignore units we charged
            # this turn
            if order.target_unit_id in self.charged_enemies_ids: continue

            if order.unit_id not in orders_by_unit:
                orders_by_unit[order.unit_id] = []
            orders_by_unit[order.unit_id].append(order)

        # Get all order combinations
        return self._select_best_order_combination(game_state, orders_by_unit, "ranged")

    @override
    def _select_best_melee_orders(self, game_state: GameState, all_orders):
        """
        Selects the best combat orders by evaluating all possible combinations.

        Args:
            game_state: Current warbringers state
            all_orders: List of all possible combat orders

        Returns:
            List of the best combat orders to execute
        """
        if not all_orders:
            return []

        # Record the number of evaluations
        self.evaluations_count += len(all_orders)

        # Group orders by unit
        orders_by_unit = {}
        for order in all_orders:
            if order.unit_id not in orders_by_unit:
                orders_by_unit[order.unit_id] = []
            orders_by_unit[order.unit_id].append(order)

        # Get all order combinations
        return self._select_best_order_combination(game_state, orders_by_unit, "melee")

    def _select_best_order_combination(self, game_state: GameState, orders_by_unit, order_type):
        """
        Evaluates all possible order combinations for all units and selects the best.

        Args:
            game_state: Current warbringers state
            orders_by_unit: Dictionary of orders grouped by unit
            order_type: Type of order ("movement", "ranged", "melee")

        Returns:
            List with the best combination of orders
        """
        # If no orders, return an empty list
        if not orders_by_unit:
            return []

        # Get all orders per unit as a list of lists
        unit_orders_list = list(orders_by_unit.values())

        # Calculate the total number of combinations
        total_combinations = 1
        for unit_orders in unit_orders_list:
            total_combinations *= len(unit_orders)

        GameLogger.debug(f"[{self.__class__.__name__}]: Evaluating {total_combinations} combinations", LogCategory.AI)

        # If too many combinations, limit
        if self.osla_config.max_combinations != 0 and total_combinations > self.osla_config.max_combinations:
            GameLogger.warning(
                f"Too many possible combinations: {total_combinations}. Limiting to {self.osla_config.max_combinations}.",
                LogCategory.AI)
            return self._fallback_to_individual_evaluation(game_state, orders_by_unit)

        return self._evaluate_all_combinations(game_state, unit_orders_list, order_type)

    def _fallback_to_individual_evaluation(self, game_state, orders_by_unit):
        """
        If there are too many combinations, fall back to individual order evaluation.
        
        Args:
            game_state: Current warbringers state
            orders_by_unit: Dictionary of orders grouped by unit
            
        Returns:
            List of the best individual orders
        """
        best_orders = []

        for unit_id, unit_orders in orders_by_unit.items():
            best_order = super()._select_best_order_for_unit(game_state, unit_orders)
            if best_order:
                best_orders.append(best_order)

        return best_orders

    @override
    def __str__(self):
        return f"OSLAMultiAgent(team_id={self.team})"
