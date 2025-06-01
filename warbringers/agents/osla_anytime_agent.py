import time
from dataclasses import dataclass
from typing import override

from warbringers.agents.action_generator import ActionGenerator
from warbringers.agents.osla_agent import OSLAAgent, OSLAConfig
from warbringers.core.game_state import GameState
from warbringers.utils.game_logger import GameLogger, LogCategory


@dataclass
class OSLAAnytimeConfig(OSLAConfig):
    """
    Extended configuration for the OSLAAnytime agent that includes
    specific parameters for the anytime approach.
    """
    # Threshold to use exhaustive search vs. anytime
    exhaustive_threshold: int = 500  # If there are fewer combinations than this value, evaluate all
    sampling_bias: float = 0.8  # Probability of using biased vs. uniform sampling (0.0 = always uniform, 1.0 = always biased)


class OSLAAnytimeAgent(OSLAAgent):
    """
    Advanced implementation of a One Step Look Ahead (OSLA) agent with an anytime approach.
    
    Unlike OSLAMultiAgent, this agent generates and evaluates combinations while
    time is available, prioritizing always having a response available
    even if it is not optimal.
    """

    def __init__(self, deterministic: bool = True, config: OSLAAnytimeConfig = None):
        """
        Initializes the OSLA Anytime agent.

        Args:
            deterministic: If True, a deterministic combat manager will be used for simulations
            config: Configuration for the OSLA Anytime agent
        """
        # Use the specific configuration if provided, or create a default one
        self.osla_config = config if config is not None else OSLAAnytimeConfig()

        # Initialize the base class with the configuration
        super().__init__(deterministic, self.osla_config)

        # Instantiate the action generator
        self.action_generator = ActionGenerator(rng=self.rng)


    @override
    def _select_best_movement_orders(self, game_state: GameState, all_orders):
        """
        Selects the best movement orders by evaluating combinations within the time limit.

        Args:
            game_state: Current warbringers state
            all_orders: List of all possible movement orders

        Returns:
            List of the best movement orders to execute
        """
        if not all_orders:
            return []


        orders_by_unit = {}
        for order in all_orders:
            if order.unit_id not in orders_by_unit:
                orders_by_unit[order.unit_id] = []
            orders_by_unit[order.unit_id].append(order)

        return self._select_best_order_combination(game_state, orders_by_unit, "movement")

    @override
    def _select_best_ranged_orders(self, game_state: GameState, all_orders):
        """
        Selects the best ranged attack orders by evaluating combinations within the time limit.

        Args:
            game_state: Current warbringers state
            all_orders: List of all possible ranged attack orders

        Returns:
            List of the best ranged attack orders to execute
        """
        if not all_orders:
            return []


        orders_by_unit = {}
        for order in all_orders:

            # We cannot attack engaged units, so ignore units we charged
            # this turn
            if order.target_unit_id in self.charged_enemies_ids: continue

            if order.unit_id not in orders_by_unit:
                orders_by_unit[order.unit_id] = []
            orders_by_unit[order.unit_id].append(order)

        return self._select_best_order_combination(game_state, orders_by_unit, "ranged")

    @override
    def _select_best_melee_orders(self, game_state: GameState, all_orders):
        """
        Selects the best combat orders by evaluating combinations within the time limit.

        Args:
            game_state: Current warbringers state
            all_orders: List of all possible combat orders

        Returns:
            List of the best combat orders to execute
        """
        if not all_orders:
            return []

        # Group orders by unit
        orders_by_unit = {}

        for order in all_orders:
            if order.unit_id not in orders_by_unit:
                orders_by_unit[order.unit_id] = []
            orders_by_unit[order.unit_id].append(order)

        return self._select_best_order_combination(game_state, orders_by_unit, "melee")

    def _select_best_order_combination(self, game_state: GameState, orders_by_unit, order_type):
        """
        Evaluates order combinations within the available time limit and selects the best.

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
        unit_ids = list(orders_by_unit.keys())

        # Calculate the total number of combinations
        total_combinations = 1
        for unit_orders in unit_orders_list:
            total_combinations *= len(unit_orders)

        # If few combinations, evaluate them all exhaustively
        if total_combinations <= self.osla_config.exhaustive_threshold:
            GameLogger.info(f"[{self.__class__.__name__}]: Exhaustively evaluating {total_combinations} combinations of {order_type}.",
                            LogCategory.AI)
            return self._evaluate_all_combinations(game_state, unit_orders_list, order_type)

        # If there are too many combinations, use anytime approach
        GameLogger.info(f"[{self.__class__.__name__}]: Using anytime algorithm to evaluate {order_type} (total possible: {total_combinations}).",
                        LogCategory.AI)
        return self._evaluate_anytime(game_state, orders_by_unit, unit_ids, order_type)

    def _evaluate_anytime(self, game_state, orders_by_unit, unit_ids, order_type):
        """
        Evaluates random combinations while time is available.
        Uses the configured sampling strategy to generate combinations.
        
        Args:
            game_state: Current warbringers state
            orders_by_unit: Dictionary of orders per unit
            unit_ids: List of unit IDs
            order_type: Type of order
            
        Returns:
            The best combination of orders found within the time limit
        """
        start_time = time.time()

        # Prepare for simulation
        evaluated_keys = set()
        evaluated_results = {}  # Store {key: (score, combination)}

        is_logger_silent = GameLogger.is_silent()
        GameLogger.set_silent_mode(True)

        # 1. Evaluate initial combination (based on individual selection)
        initial_combination = []
        for unit_id in unit_ids:
            unit_orders = orders_by_unit.get(unit_id, [])
            if not unit_orders:
                continue
            # Use base OSLA logic for the first evaluation
            best_unit_order = super()._select_best_order_for_unit(game_state, unit_orders)
            if best_unit_order:  # Ensure an order was found
                initial_combination.append(best_unit_order)

        if initial_combination:  # Only if we could form an initial combination
            initial_score = self._evaluate_combination(game_state, initial_combination, order_type)
            # Store the initial combination and its score
            initial_key = self._get_combination_key(tuple(initial_combination))
            evaluated_keys.add(initial_key)
            evaluated_results[initial_key] = (initial_score, initial_combination)
            evaluated_count = 1
        else:
            # If the initial one could not be generated, return empty
            GameLogger.warning(f"[{self.__class__.__name__}]: Anytime: Could not generate initial combination for {order_type}", LogCategory.AI)
            return []

        # Create a dictionary of possible orders in the format required by generate_action_set
        all_possible_orders = {
            'movement': {},
            'ranged': {},
            'melee': {}
        }
        all_possible_orders[order_type] = orders_by_unit

        # Anytime loop until time runs out
        while (time.time() - start_time) * 1000 < self.osla_config.evaluation_config.time_limit_ms:
            # 1. Generate ONE combination using the configured sampling strategy
            action_set = self.action_generator.generate_action_set(
                game_state,
                self.team,
                all_possible_orders,
                self.osla_config.sampling_bias
            )
            
            # Extract orders of the specific type we are evaluating
            current_combination = action_set.get(order_type, [])
            
            if not current_combination:
                continue  # Skip to the next iteration if no orders were generated

            # 2. Get key
            current_key = self._get_combination_key(tuple(current_combination))

            # 3. Check if already evaluated
            if current_key not in evaluated_keys:
                evaluated_keys.add(current_key)
                evaluated_count += 1

                # 4. Evaluate
                score = self._evaluate_combination(game_state, current_combination, order_type)

                # 5. Store the result
                evaluated_results[current_key] = (score, current_combination)


        # 6. Find the best combination among all evaluated
        best_combination_found = []
        best_score_found = float('-inf')

        if evaluated_results:
            best_key_found = max(evaluated_results, key=lambda k: evaluated_results[k][0])
            best_score_found = evaluated_results[best_key_found][0]
            best_combination_found = evaluated_results[best_key_found][1]

        elapsed_time = (time.time() - start_time) * 1000


        GameLogger.info(
            f"[{self.__class__.__name__}]: Anytime search for turn {game_state.turn + 1} completed. {evaluated_count} combinations evaluated in {elapsed_time:.2f}ms.",
            LogCategory.AI)

        GameLogger.info(f"[{self.__class__.__name__}]: Best score found: {best_score_found}", LogCategory.AI)

        GameLogger.set_silent_mode(is_logger_silent)

        self.evaluations_count += evaluated_count

        return best_combination_found

    def _get_combination_key(self, combination_tuple):
        """
        Generates a unique and ordered key for a combination of orders.
        
        Args:
            combination_tuple: Tuple of orders
            
        Returns:
            Unique string representing the combination
        """
        if not combination_tuple:
            return "NoAction"

        # Use the string representation of each order, sorted by unit_id
        key_parts = [str(order) for order in sorted(combination_tuple, key=lambda o: o.unit_id)]
        return "|".join(key_parts)

    @override
    def __str__(self):
        return f"OSLAAnytimeAgent(team_id={self.team}, time_limit={self.osla_config.evaluation_config.time_limit_ms}ms)"
