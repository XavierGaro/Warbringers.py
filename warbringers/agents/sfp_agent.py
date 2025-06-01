import copy
from abc import ABC
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from warbringers.agents.EvaluationStrategies import EvaluationStrategy
from warbringers.agents.EvaluationStrategies.DomainEvaluationStrategy import DomainEvaluationStrategy
from warbringers.agents.action_generator import ActionGenerator
from warbringers.agents.agent import Agent, MovementOrder, RangedOrder, MeleeOrder
from warbringers.combat.combat_manager import CombatManager
from warbringers.core.forward_model import ForwardModel
from warbringers.core.game_state import GameState
from warbringers.core.models import Movement
from warbringers.core.unit import Unit
from warbringers.utils.decorators import time_simulation_step
from warbringers.utils.game_logger import GameLogger, LogCategory
from warbringers.utils.utils import Utils


@dataclass
class SFPEvaluationConfig:
    # Error weights, chosen arbitrarily. Movement errors are always very serious
    movement_error_weight: float = 100
    ranged_error_weight: float = 1  # Ranged errors are expected because we always try to shoot after any normal movement
    melee_error_weight: float = 25

    time_limit_ms: float = 10000  # Time limit to make a decision
    seed: Optional[int] = 42  # Seed for reproducibility

    evaluation_strategy: EvaluationStrategy = DomainEvaluationStrategy()  # Works much better with OSLA
    #evaluation_strategy: EvaluationStrategy = TacticalAdvantageEvaluationStrategy()


class SFPAgent(Agent, ABC):
    """
    Base class for Statistical Forward Planning (SFP) agents.
    These agents use warbringers simulations to decide their actions.
    """

    def __init__(self, deterministic: bool = True, config: SFPEvaluationConfig = None):
        """
        Initializes an SFP agent.
        
        Args:
            team_id: ID of the agent's team
            deterministic: If True, use deterministic simulations
        """
        super().__init__()
        self.game_state = None  # Game state updated on each call

        # Use provided configuration or default
        self.config = config if config is not None else SFPEvaluationConfig()

        # Configure the combat manager for simulations
        if deterministic:
            from warbringers.combat import DeterministicCombatManager
            self.simulation_combat_manager = DeterministicCombatManager()
        else:
            self.simulation_combat_manager = CombatManager()

        # Create the forward model for simulations
        self.forward_model = ForwardModel(combat_manager=self.simulation_combat_manager)
        self.combat_manager = self.simulation_combat_manager
        self.evaluation_strategy = self.config.evaluation_strategy

    def get_movement_orders(self, friendly_units: List[Unit], enemy_units: List[Unit], game_state: GameState) -> List[
        MovementOrder]:
        """
        Determines movement orders based on simulations.
        
        Args:
            friendly_units: List of friendly unit IDs
            enemy_units: List of enemy unit IDs
            board: Current state of the board
            game_state: Current warbringers state (optional)
            
        Returns:
            List of movement orders
        """

        all_orders = []
        for unit in friendly_units:
            # Generate all possible orders for each unit
            unit_orders = self._generate_all_possible_movement_orders(game_state, unit)
            all_orders.extend(unit_orders)

        # If no orders are available, return an empty list
        if not all_orders:
            return []

        # Choose the best orders (specific implementation in derived classes)
        best_orders = self._select_best_movement_orders(game_state, all_orders)

        return best_orders

    def get_ranged_orders(self, friendly_units: List[Unit], game_state: GameState) -> List[RangedOrder]:
        """
        Determines ranged attack orders based on simulations.
        
        Args:
            friendly_units: List of friendly unit IDs
            board: Current state of the board
            game_state: Current warbringers state (optional)
            
        Returns:
            List of ranged attack orders
        """

        all_orders = []
        for unit in friendly_units:
            unit = game_state.get_unit_by_id(unit.id)
            # Check if the unit can shoot
            if unit and unit.can_shoot() and not unit.is_wavering:
                # Find valid targets
                valid_targets = self._get_valid_ranged_targets(game_state, unit)
                for target_id, _ in valid_targets:
                    all_orders.append(RangedOrder(unit.id, target_id))

        # If no orders are available, return an empty list
        if not all_orders:
            return []

        # Choose the best orders (specific implementation in derived classes)
        best_orders = self._select_best_ranged_orders(game_state, all_orders)

        # Filter to keep only one order per unit
        filtered_orders = []
        processed_units = set()

        for order in best_orders:
            if order.unit_id not in processed_units:
                # Validate that the order is executable
                unit = game_state.get_unit_by_id(order.unit_id)
                target = game_state.get_unit_by_id(order.target_unit_id)
                if unit and target:
                    has_los, _ = self.combat_manager.has_line_of_sight(unit.position, target.position, game_state.board,
                                                                       unit.stat_block.ranged_config.range)
                    if has_los and self.combat_manager.unit_can_shoot_to(unit, target):
                        filtered_orders.append(order)
                        processed_units.add(order.unit_id)

        return filtered_orders

    def get_melee_orders(self, friendly_units: List[Unit], game_state: GameState) -> List[MeleeOrder]:
        """
        Determines melee combat orders based on simulations.
        
        Args:
            friendly_units: List of friendly unit IDs
            board: Current state of the board
            game_state: Current warbringers state (optional)
            
        Returns:
            List of combat orders
        """

        all_orders = []
        for unit in friendly_units:
            # Check if the unit is in combat
            if unit and unit.is_engaged and not unit.is_wavering:
                # Get enemy units it is engaged with
                engaged_units = unit.get_engaged_units()
                for enemy_unit_id in engaged_units:
                    all_orders.append(MeleeOrder(unit.id, enemy_unit_id))

        # If no orders are available, return an empty list
        if not all_orders:
            return []

        # Choose the best orders (specific implementation in derived classes)
        best_orders = self._select_best_melee_orders(game_state, all_orders)

        # Filter to keep only one order per unit
        filtered_orders = []
        processed_units = set()

        for order in best_orders:
            if order.unit_id not in processed_units:
                # Validate that the order is executable
                unit = game_state.get_unit_by_id(order.unit_id)
                target = game_state.get_unit_by_id(order.target_unit_id)
                if unit and target and unit.is_engaged and target.id in unit.get_engaged_units():
                    filtered_orders.append(order)
                    processed_units.add(order.unit_id)

        return filtered_orders

    def _generate_all_possible_movement_orders(self, game_state, unit: Unit):
        """
        Generates all possible movement orders for a friendly unit,
        including charges, moves in 8 directions, and HALT.
        
        Args:
            game_state: Current warbringers state
            unit: Unit: ID of the friendly unit
            
        Returns:
            List of valid MovementOrder for the unit
        """

        if not unit:
            return []

        valid_orders = []
        forward_model = self.forward_model
        board = game_state.board

        # If the unit is wavering or engaged in combat, it can only HALT
        if unit.is_wavering or unit.is_engaged:
            return [MovementOrder(unit_id=unit.id, movement_type=Movement.HALT, source_position=unit.position,
                                  target_position=unit.position)]

        # Do not automatically add HALT to all units
        # We will add it only if there is LoS or no other valid orders

        # For units that are not engaged or wavering, only add HALT if they have line of sight to an enemy
        has_los_to_any_enemy = False

        closest_distance = float('inf')

        # Find enemies with line of sight and the closest one
        candidate_enemies = []
        for player in game_state.players:
            if player.team != unit.team:  # For each enemy player
                for enemy_unit in player._deployed_units:

                    # Check line of sight
                    has_los, distance = self.combat_manager.has_line_of_sight(
                        unit.position, enemy_unit.position, board, unit.speed * 2
                        # Use charge distance as maximum
                    )

                    # Update the closest enemy
                    if has_los:
                        GameLogger.debug(f"[{self.__class__.__name__}]: Most likely enemy charge candidate: {unit.name}, HAS LOS",
                                         LogCategory.MOVEMENT)
                        if distance < closest_distance:
                            closest_distance = distance

                        has_los_to_any_enemy = True
                        candidate_enemies.append(enemy_unit)

        # 1. Generate possible charges

        for enemy_unit in candidate_enemies:
            # Check if we can charge this enemy unit
            if forward_model.can_charge(unit, enemy_unit, board):
                # Calculate the final charge position (near the enemy)
                direction_vector = np.array(enemy_unit.position) - np.array(unit.position)
                distance = Utils.calculate_distance(unit.position, enemy_unit.position)
                if distance > 0:
                    normalized_direction = direction_vector / distance
                    new_position = np.array(enemy_unit.position) - normalized_direction * 0.1

                    ChargeOrder = MovementOrder(
                        unit_id=unit.id, movement_type=Movement.CHARGE,
                        source_position=unit.position,
                        target_position=tuple(new_position),
                        target_unit_id=enemy_unit.id
                    )

                    valid_orders.append(ChargeOrder)

        # Always add the HALT option

        valid_orders.append(MovementOrder(unit_id=unit.id, movement_type=Movement.HALT, source_position=unit.position,
                                          target_position=unit.position))

        # 2. Generate moves in 8 directions
        movement_distance = unit.speed

        # Use normalized directions from ActionGenerator instead of generating and normalizing manually
        
        # Try each direction
        for direction in ActionGenerator.NORMALIZED_DIRECTIONS:
            # Calculate the new position by multiplying normalized directions by the distance
            new_position = (
                unit.position[0] + direction[0] * movement_distance, 
                unit.position[1] + direction[1] * movement_distance
            )
            
            # Check if we can move to that position
            if forward_model.can_move(unit, new_position, Movement.MOVE, board):
                valid_orders.append(
                    MovementOrder(unit_id=unit.id, movement_type=Movement.MOVE, source_position=unit.position,
                                  target_position=new_position))

        # 3. Generate marches (only if the unit can run)
        if unit.can_run():
            march_distance = movement_distance * 2
            
            # Use the same normalized directions but with the march distance
            for direction in ActionGenerator.NORMALIZED_DIRECTIONS:
                # Calculate the new position by multiplying by the march distance
                new_position = (
                    unit.position[0] + direction[0] * march_distance, 
                    unit.position[1] + direction[1] * march_distance
                )
                
                # Check if we can march to that position
                if forward_model.can_move(unit, new_position, Movement.MARCH, board):
                    valid_orders.append(
                        MovementOrder(unit_id=unit.id, movement_type=Movement.MARCH, source_position=unit.position,
                                      target_position=new_position))

        return valid_orders

    def _generate_all_possible_ranged_orders(self, game_state, unit) -> List[RangedOrder]:
        ranged_orders = []
        if unit and unit.can_shoot() and not unit.is_wavering:
            valid_targets = self._get_valid_ranged_targets(game_state, unit)
            if valid_targets:
                ranged_orders = [RangedOrder(unit.id, target_id) for target_id, _ in valid_targets]

        return ranged_orders

    def _generate_all_possible_melee_orders(self, game_state, unit):
        melee_orders = []
        if unit and unit.is_engaged and not unit.is_wavering:
            engaged_units = unit.get_engaged_units()
            if engaged_units:
                melee_orders = [MeleeOrder(unit.id, enemy_id) for enemy_id in engaged_units]
        return melee_orders

    def _select_best_movement_orders(self, game_state, all_orders):
        """
        Selects the best movement orders from all possible ones.
        This method must be implemented by derived classes.

        Args:
            game_state: Current warbringers state
            all_orders: List of all possible movement orders

        Returns:
            List of the best movement orders to execute
        """
        raise NotImplementedError("This method must be implemented by derived classes")

    def _get_valid_ranged_targets(self, game_state, unit):
        """
        Gets valid targets for a ranged attack.

        Args:
            game_state: Current warbringers state
            unit: Unit performing the attack

        Returns:
            List of tuples (target_id, distance)
        """
        valid_targets = []

        # If the unit is in combat, it cannot shoot
        if unit.is_engaged:
            return valid_targets

        # Check each enemy unit
        for player in game_state.players:
            if player.team != unit.team:
                for enemy in player._deployed_units:
                    # Check if it can shoot this unit
                    if self.combat_manager.unit_can_shoot_to(unit, enemy):
                        # Check line of sight and distance
                        has_los, distance = self.combat_manager.has_line_of_sight(
                            unit.position, enemy.position, game_state.board, unit.stat_block.ranged_config.range
                        )
                        if has_los:
                            valid_targets.append((enemy.id, distance))

        # Sort by distance
        valid_targets.sort(key=lambda x: x[1])
        return valid_targets

    def _select_best_ranged_orders(self, game_state, all_orders):
        """
        Selects the best ranged attack orders from all possible ones.
        This method must be implemented by derived classes.

        Args:
            game_state: Current warbringers state
            all_orders: List of all possible ranged attack orders

        Returns:
            List of the best ranged attack orders to execute
        """
        raise NotImplementedError("This method must be implemented by derived classes")

    def _select_best_melee_orders(self, game_state, all_orders):
        """
        Selects the best combat orders from all possible ones.
        This method must be implemented by derived classes.

        Args:
            game_state: Current warbringers state
            all_orders: List of all possible combat orders

        Returns:
            List of the best combat orders to execute
        """
        raise NotImplementedError("This method must be implemented by derived classes")

    @time_simulation_step('evaluate')
    def _evaluate_state(self, game_state: GameState):
        # Delegate evaluation to the strategy
        if not self.evaluation_strategy:
            return 0

        return self.evaluation_strategy.evaluate(game_state, self.team)

    def _calculate_error_penalty(self, error_counts):
        """
        Calculates the penalty for errors.

        Args:
            error_counts: Dictionary with error counts by type

        Returns:
            Value of the error penalty
        """
        # Calculate the penalty using configured weights
        error_penalty = (
                error_counts['movement_errors'] * self.config.movement_error_weight +
                error_counts['ranged_errors'] * self.config.ranged_error_weight +
                error_counts['melee_errors'] * self.config.melee_error_weight
        )

        return error_penalty

    def _ensure_unique_unit_orders(self, orders):
        """
        Ensures that each unit has at most one order in the list.
        Removes duplicate orders for the same unit, keeping the last one.

        Args:
            orders: List of orders

        Returns:
            List of orders where each unit appears at most once
        """
        # Use a dictionary to store the last order for each unit
        unique_orders_dict = {}

        # Iterate through the orders in the original order
        for order in orders:
            unique_orders_dict[order.unit_id] = order

        # Return the list of unique orders
        return list(unique_orders_dict.values())

    def switch_player(self, game_state: GameState):
        """
        Switches the current player and advances the turn if necessary.

        Args:
            game_state: Current warbringers state
        """
        if game_state.current_player_idx == len(game_state.players) - 1:
            game_state.turn += 1
            game_state.current_player_idx = 0
        else:
            game_state.current_player_idx += 1

    @time_simulation_step('copy')
    def _timed_copy_state(self, game_state):
        """Wrapper method for game_state.copy() with timing."""
        return copy.copy(game_state)

    @time_simulation_step('next')
    def _timed_next(self, game_state, action):
        """Wrapper method for forward_model.advance_game_state() with timing."""
        return self.forward_model.next(game_state, action)
