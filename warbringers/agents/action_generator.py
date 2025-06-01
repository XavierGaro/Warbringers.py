import random
from typing import Dict, List, Tuple

import numpy as np

from warbringers.agents.agent import MovementOrder, RangedOrder, MeleeOrder
from warbringers.combat.combat_manager import CombatManager
from warbringers.core.forward_model import ForwardModel
from warbringers.core.game_state import GameState
from warbringers.core.models import Movement
from warbringers.core.order import Order
from warbringers.core.unit import Unit
from warbringers.utils.utils import Utils


class ActionGenerator:
    """
    Class responsible for generating valid action sets for different warbringers phases.
    Provides methods for generating movement, shooting, and combat orders, as well as
    combining them into complete action sets for a warbringers phase.

    Motivation: Centralize action generation to ensure consistency
    among different statistical planning agents.
    """

    # Helpers to optimize euclidean direction calculation
    SQRT2 = np.sqrt(2)
    NORMALIZED_DIRECTIONS = [
        (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0),  # Horizontal/Vertical
        (1 / SQRT2, 1 / SQRT2), (1 / SQRT2, -1 / SQRT2), (-1 / SQRT2, 1 / SQRT2), (-1 / SQRT2, -1 / SQRT2)  # Diagonal
    ]

    def __init__(self, rng=None, p=0.6):
        """
        Initializes the action generator.

        Args:
            rng: Random number generator for reproducibility
            p: Probability for geometric distribution (higher p -> more bias towards the best)
        """
        self.rng = rng or random.Random()
        self.p = p  # Probability for geometric distribution (higher p -> more bias towards the best)

    def generate_movement_orders(self, game_state: GameState, team_units: List[Unit]) -> Dict[
        int, List[MovementOrder]]:
        """
        Generates all possible movement orders for the team's units
        using a sophisticated approach that considers line of sight, charges, and
        movements in multiple directions.

        Args:
            game_state: Current warbringers state
            team_units: List of units for the team for which to generate orders

        Returns:
            Dictionary of possible movement orders grouped by unit
        """
        movement_orders = {}

        for unit in team_units:
            unit_orders = self.generate_movement_orders_for_unit(unit.id, game_state, )

            if unit_orders:
                movement_orders[unit.id] = unit_orders

        return movement_orders

    def generate_movement_orders_for_unit(self, unit_id: int, game_state: GameState,
                                          source_position: tuple[float, float] = None,
                                          include_charges: bool = True) -> List[MovementOrder]:
        """
        Generates all possible movement orders for the unit.

        Args:
            unit_id: Unit ID
            game_state: Game state
            source_position: Initial position (optional)
            include_charges: Whether charge orders should be included

        Returns:
            List of possible movement orders
        """
        unit = game_state.get_unit_by_id(unit_id)
        if not unit:
            return []

        if source_position is None:
            source_position = unit.position

        # Generate all possible orders for this unit
        possible_orders = []

        # Add HALT because this order is always feasible
        halt_order = MovementOrder(unit_id=unit_id, movement_type=Movement.HALT,
                                   source_position=source_position, target_position=source_position)
        possible_orders.append(halt_order)

        # Generate charge orders if necessary
        if include_charges:
            charge_orders = self.generate_charge_orders_for_unit(unit_id, game_state, source_position)
            possible_orders.extend(charge_orders)

        # Generate MOVE and MARCH in all directions
        board = game_state.board
        movement_distance = unit.speed
        march_distance = movement_distance * 2 if unit.can_run() else movement_distance

        # List of movement parameters: (Movement Type, Distance to use)
        move_params_to_check: List[(Movement, float)] = [(Movement.MOVE, movement_distance)]
        if unit.can_run():
            move_params_to_check.append((Movement.MARCH, march_distance))

        # Normalized directions
        directions = ActionGenerator.NORMALIZED_DIRECTIONS

        # Unified loop for MOVE and MARCH
        for move_type, distance in move_params_to_check:
            for direction in directions:
                # Calculate potential destination position
                new_pos = (
                    source_position[0] + direction[0] * distance,
                    source_position[1] + direction[1] * distance
                )

                if not board.is_within_bounds(new_pos[0], new_pos[1]):
                    continue

                if ForwardModel.can_move(unit, new_pos, move_type, board, source_position):
                    # Create and add the order if valid
                    order = MovementOrder(unit_id=unit.id,
                                          movement_type=move_type,
                                          source_position=source_position,
                                          target_position=new_pos)
                    possible_orders.append(order)

        return possible_orders

    def generate_charge_orders_for_unit(self, unit_id: int, game_state: GameState,
                                        source_position: tuple[float, float] = None) -> List[MovementOrder]:
        """
        Generates exclusively charge orders for the unit.

        Args:
            unit_id: Unit ID
            game_state: Game state
            source_position: Initial position (optional)

        Returns:
            List of possible charge orders
        """

        unit = game_state.get_unit_by_id(unit_id)
        if not unit or unit.melee_attacks <= 0:
            return []

        if source_position is None:
            source_position = unit.position

        charge_orders = []
        board = game_state.board

        # Generate CHARGE if possible
        opponent_units = game_state.get_opponent_units(unit.team)

        for enemy_unit in opponent_units:
            if ForwardModel.can_charge(unit, enemy_unit, board, source_position):

                direction_vector = np.array(enemy_unit.position) - np.array(source_position)
                distance = Utils.calculate_distance(source_position, enemy_unit.position)
                if distance > 0:
                    normalized_direction = direction_vector / distance
                    charge_position = tuple(np.array(enemy_unit.position) - normalized_direction * 0.1)

                    # Clamp to the board
                    charge_position = (
                        max(0, min(board.width - 1, charge_position[0])),
                        max(0, min(board.height - 1, charge_position[1]))
                    )

                    charge_order = MovementOrder(unit_id=unit_id,
                                                 movement_type=Movement.CHARGE,
                                                 source_position=source_position,
                                                 target_position=charge_position,
                                                 target_unit_id=enemy_unit.id)
                    charge_orders.append(charge_order)

        return charge_orders

    def generate_valid_ranged_orders(self, game_state: GameState, team_units: List[Unit]) -> Dict[
        int, List[RangedOrder]]:
        """
        Generates all possible ranged attack orders for the team's units.

        Args:
            game_state: Current warbringers state
            team_units: List of team units

        Returns:
            Dictionary of possible ranged attack orders grouped by unit
        """
        ranged_orders = {}

        for unit in team_units:
            if not unit.can_shoot(ignore_move=True):
                continue

            valid_targets = self.get_valid_ranged_targets(game_state, unit)

            unit_orders = []
            for target_id, _ in valid_targets:
                unit_orders.append(RangedOrder(unit.id, target_id))

            if unit_orders:
                ranged_orders[unit.id] = unit_orders

        return ranged_orders

    def get_valid_charge_targets(self, game_state: GameState, unit: Unit):
        """
        Gets valid charge targets with their distance.

        Args:
            game_state: Current warbringers state
            unit: Unit that will charge

        Returns:
            List of tuples (target unit ID, distance)
        """
        valid_targets = []

        # If the unit is already in combat, it cannot charge
        if unit.is_engaged:
            return valid_targets

        opponent_units = game_state.get_opponent_units(unit.team)

        for enemy in opponent_units:

            has_los, distance = CombatManager.has_line_of_sight(
                unit.position, enemy.position, game_state.board, unit.speed * 2
            )

            if has_los:
                valid_targets.append((enemy.id, distance))

        # Sort by distance
        valid_targets.sort(key=lambda x: x[1])
        return valid_targets

    def get_valid_ranged_targets(self, game_state: GameState, unit: Unit) -> List[Tuple[int, float]]:
        """
        Gets valid targets for ranged attack with their distance.

        Args:
            game_state: Current warbringers state
            unit: Unit that will shoot

        Returns:
            List of tuples (target unit ID, distance)
        """
        valid_targets = []

        if not unit.can_shoot():
            return []

        opponent_units = game_state.get_opponent_units(unit.team)
        for enemy in opponent_units:
            game_state.get_opponent_units(unit.team)

            if CombatManager.unit_can_shoot_to(unit, enemy):

                has_los, distance = CombatManager.has_line_of_sight(
                    unit.position, enemy.position, game_state.board, unit.ranged_config.range
                )
                if has_los:
                    valid_targets.append((enemy.id, distance))

        valid_targets.sort(key=lambda x: x[1])
        return valid_targets

    def generate_valid_melee_orders(self, game_state: GameState, team_units: List[Unit]) -> Dict[int, List[MeleeOrder]]:
        """
        Generates all possible combat orders for the team's units.

        Args:
            game_state: Current warbringers state
            team_units: List of team units

        Returns:
            Dictionary of possible combat orders grouped by unit
        """
        melee_orders = {}

        for unit in team_units:
            if not unit.is_engaged:
                continue

            unit_orders = []
            for target_id in unit.get_engaged_units():
                target_unit = game_state.get_unit_by_id(target_id)
                if target_unit and target_unit.team != unit.team:
                    unit_orders.append(MeleeOrder(unit.id, target_id))

            if unit_orders:
                melee_orders[unit.id] = unit_orders

        return melee_orders

    def select_random_biased_movement_orders(self, game_state: GameState,
                                             possible_movement_orders: Dict[int, List[MovementOrder]]) -> List[
        MovementOrder]:
        """
        Generates a random set of movement orders using biased selection.

        Args:
            game_state: Current warbringers state.
            possible_movement_orders: Dictionary with possible movement orders
                                      grouped by unit ID.

        Returns:
            List of selected movement orders (at most one per unit).
        """
        selected_movement_orders = []
        for unit_id, unit_orders in possible_movement_orders.items():
            if unit_orders:

                chosen_order = self.select_biased_movement_order(unit_id, game_state, unit_orders)
                if chosen_order:
                    selected_movement_orders.append(chosen_order)
        return selected_movement_orders

    def select_random_ranged_orders(self, game_state: GameState, possible_ranged_orders: Dict[int, List[RangedOrder]],
                                    selected_movement_orders: List[MovementOrder] = None) -> List[RangedOrder]:
        """
        Generates a random set of ranged attack orders, ensuring compatibility
        with the selected movement orders if passed as an argument. Otherwise,
        uses simple uniform selection.

        Args:
            game_state: Current warbringers state.
            possible_ranged_orders: Dictionary with possible ranged attack orders per unit.
            selected_movement_orders: List of already selected movement orders.

        Returns:
            List of selected ranged attack orders.
        """
        selected_ranged_orders = []

        if selected_movement_orders:
            movement_map = {order.unit_id: order for order in selected_movement_orders}

            for unit_id, unit_orders in possible_ranged_orders.items():
                if unit_orders:
                    chosen_move = movement_map.get(unit_id)

                    if chosen_move and chosen_move.movement_type in [Movement.MOVE, Movement.HALT]:
                        # Select a random target from the possible ones
                        selected_order = self.rng.choice(unit_orders)
                        selected_ranged_orders.append(selected_order)

        else:

            # We don't know the movement orders, select a random attack order
            for unit_id, unit_orders in possible_ranged_orders.items():
                if unit_orders:
                    selected_order = self.rng.choice(unit_orders)
                    selected_ranged_orders.append(selected_order)

        return selected_ranged_orders

    def select_random_melee_orders(self, game_state: GameState, possible_melee_orders: Dict[int, List[MeleeOrder]],
                                   selected_movement_orders: List[MovementOrder] = None) -> List[MeleeOrder]:
        """
        Generates a random set of combat orders, ensuring compatibility
        with selected movement orders (especially charges) if movement orders are provided,
        or a uniform random selection if those data are not available.

        Args:
            game_state: Current warbringers state.
            possible_melee_orders: Dictionary with possible combat orders per unit.
            selected_movement_orders: List of already selected movement orders.

        Returns:
            List of selected combat orders.
        """
        selected_melee_orders = []

        if selected_movement_orders:
            movement_map = {order.unit_id: order for order in selected_movement_orders}

            for unit_id, unit_orders in possible_melee_orders.items():
                if unit_orders:
                    chosen_move = movement_map.get(unit_id)

                    # If the movement was CHARGE, the melee target MUST be the same
                    if chosen_move and chosen_move.movement_type == Movement.CHARGE:
                        target_id = chosen_move.target_unit_id

                        # Find the specific melee order
                        correct_order = next((o for o in unit_orders if o.target_unit_id == target_id), None)
                        if correct_order:
                            selected_melee_orders.append(correct_order)

                    # If the movement was HALT and the unit is engaged (checked when generating possible_melee_orders)
                    elif chosen_move and chosen_move.movement_type == Movement.HALT:
                        # Check if the unit is actually engaged in the current state
                        unit = game_state.get_unit_by_id(unit_id)
                        if unit and unit.is_engaged:
                            # Select a random target from the engaged ones
                            selected_order = self.rng.choice(unit_orders)
                            selected_melee_orders.append(selected_order)
        else:
            for unit_id, unit_orders in possible_melee_orders.items():
                if unit_orders:
                    selected_order = self.rng.choice(unit_orders)
                    selected_melee_orders.append(selected_order)

        return selected_melee_orders

    def generate_random_biased_action_set(self, game_state: GameState, team_id: int,
                                          all_possible_orders: Dict[str, Dict[int, List]]) -> Dict[str, List]:
        """
        Generates a complete random set of valid actions for a turn,
        using biased selection for movement and compatible random selection for
        ranged and melee.

        Args:
            game_state: Current warbringers state.
            team_id: ID of the team for which to generate orders.
            all_possible_orders: All possible orders grouped by phase.

        Returns:
            Dictionary with lists of selected orders for each phase.
        """
        # Generate the movement set using biased selection
        selected_movements = self.select_random_biased_movement_orders(
            game_state, all_possible_orders['movement']
        )

        # Generate the ranged set compatible with the movement
        selected_ranged = self.select_random_ranged_orders(
            game_state, all_possible_orders['ranged'], selected_movements
        )

        # Generate the combat set compatible with the movement
        selected_melee = self.select_random_melee_orders(
            game_state, all_possible_orders['melee'], selected_movements
        )

        return {
            'movement': selected_movements,
            'ranged': selected_ranged,
            'melee': selected_melee
        }

    def select_random_uniform_orders(self, unit_ids, game_state: GameState, orders_by_unit: Dict[int, List[Order]]):
        current_combination = []
        valid_combination = True

        for unit_id in unit_ids:
            unit_orders = orders_by_unit.get(unit_id, [])
            if not unit_orders:
                valid_combination = False
                break

            # Apply random selection
            chosen_order = self.rng.choice(unit_orders)
            if chosen_order is None:
                valid_combination = False
                break

            current_combination.append(chosen_order)

        return current_combination, valid_combination

    def generate_all_possible_orders(self, game_state: GameState, team_id: int) -> Dict[str, Dict[int, List]]:
        """
        Generates all possible orders for each phase (movement, ranged, combat)
        for the specified team.

        Args:
            game_state: Current warbringers state
            team_id: ID of the team for which to generate orders

        Returns:
            Dictionary with orders grouped by unit for each phase
        """
        # Get active units of the team
        player = game_state.current_player if game_state.current_player.team == team_id else game_state.other_player
        team_units = [unit for unit in player._deployed_units]

        # Generate movement orders
        movement_orders = self.generate_movement_orders(game_state, team_units)

        # Generate ranged orders
        ranged_orders = self.generate_valid_ranged_orders(game_state, team_units)

        # Generate combat orders
        melee_orders = self.generate_valid_melee_orders(game_state, team_units)

        return {
            'movement': movement_orders,
            'ranged': ranged_orders,
            'melee': melee_orders
        }

    def generate_multiple_action_sets(self, game_state: GameState, team_id: int, count: int, all_possible_orders,
                                      sampling_bias: float = 1.0) -> List[Dict[str, List]]:
        """
        Generates multiple random sets of valid actions.

        Motivation: Generate multiple samples for MCTS expansion or EA/RHEA initial population.

        Args:
            game_state: Current warbringers state
            team_id: ID of the team for which to generate orders
            count: Number of action sets to generate
            all_possible_orders: All possible orders grouped by phase
            sampling_bias: Probability of using biased sampling vs. uniform (0.0 = always uniform, 1.0 = always biased)

        Returns:
            List of dictionaries with orders for each phase
        """
        action_sets = []

        for _ in range(count):
            action_set = self.generate_action_set(
                game_state,
                team_id,
                all_possible_orders,
                sampling_bias
            )
            action_sets.append(action_set)

        return action_sets

    def select_biased_movement_order(self, unit_id, game_state, unit_orders):
        """
        Selects a movement order using biased randomization based on whether the unit
        has a ranged attack or not.

        Args:
            unit_id: Unit ID
            game_state: Current warbringers state
            unit_orders: List of available movement orders

        Returns:
            A movement order selected with strategic bias
        """
        unit = game_state.get_unit_by_id(unit_id)
        if not unit or not unit_orders:
            return None

        # Classify orders by type
        halt_orders = [order for order in unit_orders if order.movement_type == Movement.HALT]
        move_orders = [order for order in unit_orders if order.movement_type == Movement.MOVE]
        march_orders = [order for order in unit_orders if order.movement_type == Movement.MARCH]

        # Only consider charge orders if the unit has melee attacks
        charge_orders = []
        if unit.melee_attacks > 0:
            charge_orders = [order for order in unit_orders if order.movement_type == Movement.CHARGE]

        # Find the closest enemy for directional references
        closest_enemy = None
        min_dist_sq = float('inf')
        for player in game_state.players:
            if player.team != unit.team:
                for enemy_unit in player._deployed_units:
                    dist_sq = Utils.calculate_distance_sq(unit.position, enemy_unit.position)
                    if dist_sq < min_dist_sq:
                        min_dist_sq = dist_sq
                        closest_enemy = enemy_unit

        # If there are no enemies, choose HALT or a random order
        if not closest_enemy:
            if halt_orders:
                return halt_orders[0]
            return self.rng.choice(unit_orders) if unit_orders else None

        # Direction vector towards the enemy (normalized)
        enemy_vector = np.array([
            closest_enemy.position[0] - unit.position[0],
            closest_enemy.position[1] - unit.position[1]
        ])
        enemy_dist = np.linalg.norm(enemy_vector)
        if enemy_dist > 0:
            enemy_dir = enemy_vector / enemy_dist
        else:  # They are in the exact same position (unlikely but possible)
            enemy_dir = np.array([0.0, 0.0])

        # Backward direction (away from the enemy)
        backward_dir = -enemy_dir

        # Sideways directions can be ignored

        # Categorize orders by direction
        move_by_direction = {
            'MOVE_FORWARD': [], 'MOVE_BACKWARD': [], 'MOVE_SIDEWAYS': [],
            'MARCH_FORWARD': [], 'MARCH_BACKWARD': [], 'MARCH_SIDEWAYS': [],
            'CHARGE': charge_orders, 'HALT': halt_orders
        }

        # Helper function to categorize
        def categorize_order(order, order_list, type_prefix):
            move_dir = np.array([order.target_position[0] - unit.position[0],
                                 order.target_position[1] - unit.position[1]])
            move_dist = Utils.calculate_distance(unit.position, order.target_position)
            if move_dist > 0 and not np.all(enemy_dir == 0):
                move_dir = move_dir / move_dist
                forward_dot = np.dot(move_dir, enemy_dir)
                backward_dot = np.dot(move_dir, backward_dir)

                # Adjustment: use threshold to decide if it's sufficiently "forward/backward"
                threshold = 0.7  # High threshold to consider "forward/backward"
                if forward_dot > threshold:
                    order_list[f'{type_prefix}_FORWARD'].append(order)
                elif backward_dot > threshold:
                    order_list[f'{type_prefix}_BACKWARD'].append(order)
                else:  # If not clearly forward/backward, classify as sideways/diagonal
                    order_list[f'{type_prefix}_SIDEWAYS'].append(order)
            elif move_dist > 0:  # If enemy_dir is 0, classify everything as sideways
                order_list[f'{type_prefix}_SIDEWAYS'].append(order)

        # Categorize orders
        for order in move_orders:
            categorize_order(order, move_by_direction, 'MOVE')
        for order in march_orders:
            categorize_order(order, move_by_direction, 'MARCH')

        # Define priorities based on whether the unit has ranged attack or not
        if unit.has_ranged_attack:
            priorities = {'HALT': 8, 'MOVE_BACKWARD': 7, 'MOVE_SIDEWAYS': 6, 'MARCH_BACKWARD': 5,
                          'MARCH_SIDEWAYS': 4, 'CHARGE': 3, 'MOVE_FORWARD': 2, 'MARCH_FORWARD': 1}
            in_shooting_range = False
            if unit.stat_block.ranged_config:
                has_los, distance = CombatManager.has_line_of_sight(
                    unit.position, closest_enemy.position, game_state.board, unit.stat_block.ranged_config.range
                )
                in_shooting_range = has_los
            if in_shooting_range:
                priorities['HALT'] = 10  # Increase priority if it can shoot
        else:
            priorities = {'CHARGE': 8, 'MARCH_FORWARD': 7, 'MOVE_FORWARD': 6, 'MARCH_SIDEWAYS': 5,
                          'MOVE_SIDEWAYS': 4, 'HALT': 3, 'MARCH_BACKWARD': 2, 'MOVE_BACKWARD': 1}

        weighted_orders = []
        for movement_type, orders in move_by_direction.items():
            if orders:
                weight = priorities.get(movement_type, 0)
                for order in orders:
                    weighted_orders.append((order, weight))

        if not weighted_orders:
            # If for some reason there are no weighted orders (e.g., only halt and no enemies),
            # return the first possible order (which is usually HALT)
            return unit_orders[0] if unit_orders else None

        # Sort by weight (highest to lowest) for geometric selection
        weighted_orders.sort(key=lambda x: x[1], reverse=True)

        geom_idx = self.geometric_sample(self.p) - 1
        geom_idx = min(geom_idx, len(weighted_orders) - 1)  # Ensure valid index

        return weighted_orders[geom_idx][0]

    def geometric_sample(self, p):
        """
        Deterministic implementation of geometric distribution using self.rng.
        
        Args:
            p: Probability parameter for the geometric distribution
            
        Returns:
            A sample from the geometric distribution
        """
        k = 1
        while self.rng.random() > p:
            k += 1
        return k

    def generate_action_set(self, game_state: GameState, team_id: int, all_possible_orders: Dict[str, Dict[int, List]],
                            sampling_bias: float = 1.0) -> Dict[str, List]:
        """
        Generates a complete random set of valid actions for a turn,
        choosing between a biased strategy or uniform strategy based on the sampling_bias parameter.

        Args:
            game_state: Current warbringers state.
            team_id: ID of the team for which to generate orders.
            all_possible_orders: All possible orders grouped by phase.
            sampling_bias: Probability of using biased sampling vs. uniform (0.0 = always uniform, 1.0 = always biased).

        Returns:
            Dictionary with lists of selected orders for each phase.
        """

        if self.rng.random() < sampling_bias:
            return self.generate_random_biased_action_set(game_state, team_id, all_possible_orders)
        else:
            return self.generate_random_uniform_action_set(game_state, team_id, all_possible_orders)

    def generate_random_uniform_action_set(self, game_state: GameState, team_id: int,
                                           all_possible_orders: Dict[str, Dict[int, List]]) -> Dict[str, List]:
        """
        Generates a complete random set of valid actions for a turn,
        using uniform selection for each phase.

        Args:
            game_state: Current warbringers state.
            team_id: ID of the team for which to generate orders.
            all_possible_orders: All possible orders grouped by phase.

        Returns:
            Dictionary with lists of selected orders for each phase.
        """
        # 1. Generate the movement set using uniform selection
        selected_movements = self.select_random_uniform_movement_orders(
            game_state, all_possible_orders['movement']
        )

        # 2. Generate the ranged set compatible with the movement
        selected_ranged = self.select_random_ranged_orders(
            game_state, all_possible_orders['ranged'], selected_movements
        )

        # 3. Generate the combat set compatible with the movement
        selected_melee = self.select_random_melee_orders(
            game_state, all_possible_orders['melee'], selected_movements
        )

        # 4. Return the complete set
        return {
            'movement': selected_movements,
            'ranged': selected_ranged,
            'melee': selected_melee
        }

    def select_random_uniform_movement_orders(self, game_state: GameState,
                                              possible_movement_orders: Dict[int, List[MovementOrder]]) -> List[
        MovementOrder]:
        """
        Generates a random set of movement orders using uniform selection.

        Args:
            game_state: Current warbringers state.
            possible_movement_orders: Dictionary with possible movement orders
                                      grouped by unit ID.

        Returns:
            List of selected movement orders (at most one per unit).
        """
        selected_movement_orders = []

        for unit_id, unit_orders in possible_movement_orders.items():
            if unit_orders:
                # Select an order at random with uniform distribution
                chosen_order = self.rng.choice(unit_orders)
                if chosen_order:
                    selected_movement_orders.append(chosen_order)

        return selected_movement_orders

    def generate_random_ranged_attack(self, unit_id: int, game_state: GameState) -> RangedOrder | None:
        """
        Generates a random ranged attack order for a unit.
        These orders are potentially invalid.

        Args:
            unit_id: Unit ID
            game_state: Current warbringers state to identify enemies

        Returns:
            A random ranged attack order or None if not possible
        """
        unit = game_state.get_unit_by_id(unit_id)
        if not unit or not unit.has_ranged_attack:
            return None

        opponent_units = game_state.get_opponent_units(unit.team)
        enemy_targets = []
        for enemy_unit in opponent_units:
            enemy_targets.append(enemy_unit.id)

        if not enemy_targets:
            return None

        target_id = self.rng.choice(enemy_targets)

        return RangedOrder(unit_id=unit_id, target_unit_id=target_id)

    def generate_random_melee_attack(self, unit_id, game_state) -> MeleeOrder | None:
        """
        Generates a random melee attack order for a unit.
        These orders are potentially invalid.

        Args:
            unit_id: Unit ID
            game_state: Current warbringers state to identify enemies

        Returns:
            A random melee attack order or None if there are no enemies
        """
        unit = game_state.get_unit_by_id(unit_id)
        if not unit:
            return None

        opponent_units = game_state.get_opponent_units(unit.team)
        enemy_targets = []
        for enemy_unit in opponent_units:
            enemy_targets.append(enemy_unit.id)

        if not enemy_targets:
            return None

        target_id = self.rng.choice(enemy_targets)

        return MeleeOrder(unit_id=unit_id, target_unit_id=target_id)
