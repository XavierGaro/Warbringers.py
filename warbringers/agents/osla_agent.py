import itertools
import random
import time
from dataclasses import dataclass, field
from typing import List, override

from warbringers.agents.agent import MovementOrder, RangedOrder, MeleeOrder
from warbringers.agents.sfp_agent import SFPAgent, SFPEvaluationConfig
from warbringers.core.board import Board
from warbringers.core.game_state import GameState
from warbringers.utils.game_logger import GameLogger, LogCategory


@dataclass
class OSLAConfig:
    """Configuration for the One Step Look Ahead (OSLA) agent"""

    # Evaluation configuration for SFP
    evaluation_config: SFPEvaluationConfig = field(default_factory=lambda: SFPEvaluationConfig())


class OSLAAgent(SFPAgent):
    """
    Implementation of a One Step Look Ahead (OSLA) agent.
    Evaluates all possible order combinations and selects the best one
    based on an evaluation function.
    """
    
    def __init__(self, deterministic: bool = True, config: OSLAConfig = None):
        """
        Initializes the OSLA agent.
        
        Args:
            deterministic: If True, a deterministic combat manager will be used for simulations
            config: Configuration for the OSLA agent
        """
        self.osla_config = config if config is not None else OSLAConfig()
        super().__init__(deterministic, self.osla_config.evaluation_config)

        if self.osla_config.evaluation_config.seed is not None:
            self.rng = random.Random(self.osla_config.evaluation_config.seed)
        else:
            self.rng = random.Random()

        self.charged_enemies_ids: List[int]= []

    @override
    def get_orders(self, game_state):
        self.evaluations_count = 0
        orders = super().get_orders(game_state)

        if self.stats_collector and self.stats_collector.is_enabled():
            self.stats_collector.record_agent_evaluations(self.team, game_state.turn, self.evaluations_count)

        return orders

    def _select_best_movement_orders(self, game_state: GameState, all_orders):
        """
        Selects the best movement orders by evaluating each one with OSLA.
        
        Args:
            game_state: Current warbringers state
            all_orders: List of all possible movement orders
            
        Returns:
            List of the best movement orders to execute
        """
        if not all_orders:
            return []

        self.evaluations_count += len(all_orders)

        orders_by_unit = {}
        for order in all_orders:
            if order.unit_id not in orders_by_unit:
                orders_by_unit[order.unit_id] = []
            orders_by_unit[order.unit_id].append(order)
        
        best_orders = []
        for unit_id, unit_orders in orders_by_unit.items():
            best_order = self._select_best_order_for_unit(game_state, unit_orders)
            if best_order:
                best_orders.append(best_order)

        return best_orders
    
    def _select_best_ranged_orders(self, game_state: GameState, all_orders):
        """
        Selects the best ranged attack orders by evaluating each one with OSLA.
        
        Args:
            game_state: Current warbringers state
            all_orders: List of all possible ranged attack orders
            
        Returns:
            List of the best ranged attack orders to execute
        """
        if not all_orders:
            return []

        self.evaluations_count += len(all_orders)
        
        orders_by_unit = {}
        for order in all_orders:
            if order.target_unit_id in self.charged_enemies_ids: 
                continue

            if order.unit_id not in orders_by_unit:
                orders_by_unit[order.unit_id] = []
            orders_by_unit[order.unit_id].append(order)
        
        best_orders = []
        for unit_id, unit_orders in orders_by_unit.items():
            best_order = self._select_best_order_for_unit(game_state, unit_orders)
            if best_order:
                best_orders.append(best_order)
        
        return best_orders
    
    def _select_best_melee_orders(self, game_state: GameState, all_orders):
        """
        Selects the best combat orders by evaluating each one with OSLA.
        
        Args:
            game_state: Current warbringers state
            all_orders: List of all possible combat orders
            
        Returns:
            List of the best combat orders to execute
        """
        if not all_orders:
            return []

        self.evaluations_count += len(all_orders)

        orders_by_unit = {}
        for order in all_orders:
            if order.unit_id not in orders_by_unit:
                orders_by_unit[order.unit_id] = []
            orders_by_unit[order.unit_id].append(order)
        
        best_orders = []
        for unit_id, unit_orders in orders_by_unit.items():
            best_order = self._select_best_order_for_unit(game_state, unit_orders)
            if best_order:
                best_orders.append(best_order)
        
        return best_orders
    
    def _select_best_order_for_unit(self, game_state: GameState, unit_orders):
        """
        Selects the best order for a specific unit.
        
        Args:
            game_state: Current warbringers state
            unit_orders: List of possible orders for the unit
            
        Returns:
            The best order for the unit
        """
        if not unit_orders:
            return None
        
        best_score = float('-inf')
        best_order = None
        
        is_logger_silent = GameLogger.is_silent()
        GameLogger.set_silent_mode(True)
        
        for order in unit_orders:
            sim_state = self._timed_copy_state(game_state)

            unit = sim_state.get_unit_by_id(order.unit_id)
            GameLogger.debug(f"[{self.__class__.__name__}]: Evaluating {unit} in {Board.normalize_position(unit.position)}. Order: {order}",
                             LogCategory.AI)
            
            if isinstance(order, MovementOrder):
                orders_dict = {'movement': [order], 'ranged': [], 'melee': []}
            elif isinstance(order, RangedOrder):
                orders_dict = {'movement': [], 'ranged': [order], 'melee': []}
            elif isinstance(order, MeleeOrder):
                orders_dict = {'movement': [], 'ranged': [], 'melee': [order]}
            else:
                continue
            
            GameLogger.disable()
            self._timed_next(sim_state, orders_dict)
            GameLogger.enable()
            
            score = self._evaluate_state(sim_state)

            GameLogger.debug(f"[{self.__class__.__name__}]: OSLA Score:{score}", LogCategory.AI)
            
            if score > best_score:
                best_score = score
                best_order = order

        GameLogger.set_silent_mode(is_logger_silent)

        GameLogger.detail(f"[{self.__class__.__name__}]: OSLA Best Score:{best_score} for unit {best_order.unit_id if best_order else 'N/A'}. Order: {best_order}", LogCategory.AI)

        return best_order

    def _evaluate_combination(self, game_state, combination, order_type):
        """
        Evaluates a specific combination of orders.
        
        Args:
            game_state: Current warbringers state
            combination: Combination of orders to evaluate
            order_type: Type of order
            
        Returns:
            Score of the combination
        """
        sim_state = self._timed_copy_state(game_state)

        orders_dict = {'movement': [], 'ranged': [], 'melee': []}
        orders_dict[order_type] = list(combination)

        GameLogger.disable()
        self._timed_next(sim_state, orders_dict)
        GameLogger.enable()

        score = self._evaluate_state(sim_state)

        return score

    def _evaluate_all_combinations(self, game_state, unit_orders_list, order_type):
        """
        Exhaustively evaluates all possible combinations.
        
        Args:
            game_state: Current warbringers state
            unit_orders_list: List of lists of orders per unit
            order_type: Type of order
            
        Returns:
            The best combination of orders
        """
        all_combinations = list(itertools.product(*unit_orders_list))

        self.evaluations_count += len(all_combinations)

        best_score = float('-inf')
        best_combination = None

        is_logger_silent = GameLogger.is_silent()
        GameLogger.set_silent_mode(True)

        GameLogger.detail(f"[{self.__class__.__name__}]: Exhaustively evaluating {len(all_combinations)} order combinations of type {order_type}",
                         LogCategory.AI)

        start_time = time.time()
        evaluated = 0

        for combination in all_combinations:
            score = self._evaluate_combination(game_state, combination, order_type)
            evaluated += 1

            if score > best_score:
                best_score = score
                best_combination = combination

        elapsed_time = (time.time() - start_time) * 1000
        GameLogger.info(
            f"[{self.__class__.__name__}]: Exhaustive evaluation for turn {game_state.turn+1} completed. {evaluated} combinations evaluated in {elapsed_time:.2f}ms.",
            LogCategory.AI)

        GameLogger.set_silent_mode(is_logger_silent)

        return list(best_combination) if best_combination else []

    @override
    def __str__(self):
        return f"OslaAgent(team_id={self.team})"
