from abc import ABC, abstractmethod
from typing import List, Tuple, Dict

from warbringers.core.board import Board, DeploymentArea
from warbringers.core.game_state import GameState
from warbringers.core.order import MovementOrder, MeleeOrder, RangedOrder
from warbringers.core.unit import Unit
from warbringers.utils.game_stats import GameStats


class Agent(ABC):
    """Base interface for agents making decisions in the warbringers."""

    def __init__(self):
        self.team = None
        self.stats_collector = None  # GameStats instance for collecting statistics
        self.evaluations_count = 0  # Counter used by some agents for evaluations performed by the agent in a turn

    def set_stats_collector(self, collector: GameStats):
        """
        Sets the GameStats instance for this agent.
        
        :param collector: GameStats instance
        """
        self.stats_collector = collector

    def start_turn(self):
        """Called to start the agent's turn"""
        pass

    def end_turn(self):
        """Called when the agent's turn ends"""
        pass

    def reset(self):
        """Called to reset the agent, this logic is optional"""

    def deploy(self, deployment_area: DeploymentArea, board: Board, units: List[int]) -> Dict[int, Tuple[int, int]]:
        """
        Determines the initial position of each unit in the deployment area.
        Implements a simple equidistant deployment strategy.

        :param deployment_area: Available deployment area
        :param board: Current state of the board
        :param units: List of unit IDs to deploy
        :return: Dictionary mapping unit IDs to (x, y) positions
        """

        positions = deployment_area.generate_equidistant_positions(len(units), board)

        # Assign positions to units
        deployment_positions = {}
        for i, unit_id in enumerate(units):
            if i < len(positions):
                deployment_positions[unit_id] = positions[i]

        return deployment_positions

    def get_orders(self, game_state) -> Dict[str, List[MovementOrder | RangedOrder | MeleeOrder]]:
        """
        Gets the orders for all units based on the warbringers state.

        Args:
            game_state: Current state of the warbringers

        Returns:
            Dictionary with orders by type {'movement': [...], 'ranged': [...], 'melee': [...]}
        """

        friendly_units, enemy_units = game_state.get_active_opponent_units(self.team)

        # Get orders for each phase using the respective methods
        movement_orders = self.get_movement_orders(friendly_units, enemy_units, game_state)
        ranged_orders = self.get_ranged_orders(friendly_units, game_state)
        melee_orders = self.get_melee_orders(friendly_units, game_state)

        orders = {
            'movement': movement_orders,
            'ranged': ranged_orders,
            'melee': melee_orders
        }

        return orders

    @abstractmethod
    def get_movement_orders(self, friendly_units: List[int], enemy_units: List[int], game_state: GameState) -> List[
        MovementOrder]:
        """
        Determines movement orders.
        
        Args:
            friendly_units: List of friendly unit IDs
            enemy_units: List of enemy unit IDs
            board: Current state of the board
        
        Returns:
            List of movement orders
            :param enemy_units:
            :param friendly_units:
            :param game_state:
        """
        raise NotImplementedError("This method must be implemented by derived classes")

    @abstractmethod
    def get_ranged_orders(self, friendly_units: List[int], game_state) -> List[RangedOrder]:
        """
        Determines ranged attack orders.
        
        Args:
            friendly_units: List of friendly unit IDs
            board: Current state of the board
        
        Returns:
            List of ranged attack orders
            :param friendly_units:
            :param game_state:
        """
        raise NotImplementedError("This method must be implemented by derived classes")

    @abstractmethod
    def get_melee_orders(self, friendly_units: List[int], game_state: GameState) -> List[MeleeOrder]:
        """
        Determines melee combat orders.
        
        Args:
            friendly_units: List of friendly unit IDs
            board: Current state of the board
        
        Returns:
            List of combat orders
            :param friendly_units:
            :param game_state:
        """
        raise NotImplementedError("This method must be implemented by derived classes")

