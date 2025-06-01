from typing import List, Dict

import numpy as np

from warbringers.combat.combat_manager import CombatManager
from warbringers.core.board import Board
from warbringers.core.models import Movement, NerveResult, SpecialRuleType, Constants
from warbringers.core.order import MovementOrder, MeleeOrder, RangedOrder
from warbringers.core.unit import Unit
from warbringers.utils.game_logger import GameLogger, LogCategory
from warbringers.utils.utils import Utils


class ForwardModel:
    """
    Forward model for warbringers simulation using statistical forward planning.
    Simulates warbringers progression based on given orders.
    """

    def __init__(self, combat_manager=None):
        """
        Initializes the forward model.
        
        Args:
            combat_manager: Combat manager to use (a new one is created by default)
        """
        self.combat_manager = combat_manager or CombatManager()

    def next(self, game_state, orders: Dict, action_visualizer=None, log_stats: bool = False):
        """
        Advances the warbringers state by processing the given orders.
        Processes orders in the correct sequence: movement, ranged, melee.

        Args:
            game_state: Game state to advance
            orders: Dictionary with orders to execute
            action_visualizer: Visualizer for actions (optional)
            log_stats: Whether to log statistics (optional)

        Returns:
            Tuple with (updated warbringers state, error dictionary)
        """

        # Start of turn
        self.start_round(game_state.current_player, False)

        # Record errors
        error_counts = {
            'movement_errors': 0,
            'ranged_errors': 0,
            'melee_errors': 0
        }

        # Process movement orders
        movement_orders = orders.get('movement', [])
        error_counts['movement_errors'], _ = self._process_movement_orders(game_state, movement_orders, action_visualizer=action_visualizer, log_stats=log_stats)

        self._resolve_movement_effects(game_state)

        # Process ranged orders
        ranged_orders = orders.get('ranged', [])

        # Process all ranged orders
        error_counts['ranged_errors'], _ = self._process_ranged_orders(game_state, ranged_orders, action_visualizer=action_visualizer, log_stats=log_stats)

        # Process melee orders
        melee_orders = orders.get('melee', [])

        # Create a list with all valid orders
        all_melee_orders = []

        # First add explicit orders that are feasible
        for melee_order in melee_orders:
            unit = game_state.get_unit_by_id(melee_order.unit_id)
            if unit and unit._engaged_with and melee_order.target_unit_id in unit._engaged_with:
                all_melee_orders.append(melee_order)

        # Get units with explicit orders
        units_with_orders = [order.unit_id for order in all_melee_orders]

        # Add orders for all engaged units without orders
        for unit in game_state.current_player._deployed_units:
            if unit.is_engaged and unit.id not in units_with_orders and unit._engaged_with:
                # If no explicit order, attack the first engaged enemy
                engaged_enemy = next(iter(unit._engaged_with))
                all_melee_orders.append(MeleeOrder(unit.id, engaged_enemy))

        # Process all melee orders
        error_counts['melee_errors'], _ = self._process_melee_orders(game_state, all_melee_orders, action_visualizer=action_visualizer, log_stats=log_stats)

        # End of turn phase
        self.end_round(game_state, game_state.current_player)


        return error_counts

    def start_round(self, player, process_player_turn_start: bool = True):
        """
        Initial phase of the turn: Clear temporary effects.

        Args:
            player: Player starting their turn
            process_player_turn_start: Whether to process player's turn start
        """
        GameLogger.detail("Clearing start status.", LogCategory.SYSTEM)

        for unit in player._deployed_units:
            unit.clear_start()

        if process_player_turn_start:
            GameLogger.detail("---------------------", LogCategory.SYSTEM)
            player.start_turn()

    def end_round(self, game_state, player):
        """
        Final phase of the turn: Clear temporary effects and show summary.

        Args:
            game_state: Current warbringers state
            player: Player ending their turn
        """
        GameLogger.detail("Clearing end status.", LogCategory.SYSTEM)

        for unit in player._deployed_units:
            unit.clear_end()

    def _resolve_movement_effects(self, game_state):
        """
        Resolves effects after movement phase.
        
        Args:
            game_state: Current warbringers state
        """
        # Get lists of friendly and enemy units
        friendly_units, enemy_units = game_state.get_active_opponent_units(game_state.current_player.team)

        for unit in friendly_units:
            # Regeneration: only friendly units
            if unit.has_special_rule(SpecialRuleType.REGENERATION):
                self.combat_manager.apply_regeneration(unit, unit.get_special_rule_value(SpecialRuleType.REGENERATION))

            # Inspiration
            if unit.has_special_rule(SpecialRuleType.INSPIRING):
                GameLogger.combat(f"  - Unit {unit.name} is inspired.", unit.team)
                unit.inspire()

                for other_friendly_unit in friendly_units:
                    if other_friendly_unit == unit: continue

                    distance_sq = Utils.calculate_distance_sq(unit.position, other_friendly_unit.position)
                    if distance_sq <= Constants.AURA_RADIUS * Constants.AURA_RADIUS:
                        GameLogger.combat(f"  - Unit {other_friendly_unit.name} is Inspired.", other_friendly_unit.team)
                        other_friendly_unit.inspire()

            # Dread
            if unit.has_special_rule(SpecialRuleType.DREAD):
                for enemy_unit in enemy_units:

                    distance_sq = Utils.calculate_distance_sq(unit.position, enemy_unit.position)
                    if distance_sq <= Constants.AURA_RADIUS * Constants.AURA_RADIUS:
                        GameLogger.combat(f"  - Unit {enemy_unit.name} is Frightened.", enemy_unit.team)
                        enemy_unit.dread()

        for enemy_unit in enemy_units:

            # Dread: all units, because friendly units can move inside the dread area
            if enemy_unit.has_special_rule(SpecialRuleType.DREAD):
                for friendly_unit in friendly_units:

                    distance_sq = Utils.calculate_distance_sq(enemy_unit.position, friendly_unit.position)
                    if distance_sq <= Constants.AURA_RADIUS * Constants.AURA_RADIUS:
                        GameLogger.combat(f"Unit {friendly_unit.name} is Frightened.", friendly_unit.team)
                        friendly_unit.dread()

    def _perform_nerve_tests(self, game_state, damaged_units):
        """
        Performs nerve tests for damaged units and removes those that flee.

        Args:
            game_state: Current warbringers state
            damaged_units: Set of damaged units that must perform nerve tests
        """
        if not damaged_units:
            return

        GameLogger.info("\nNerve tests:")
        units_to_remove = []  # List of units to remove

        for damaged_unit in damaged_units:
            GameLogger.result(f"{damaged_unit} nerve test. Damage taken: {damaged_unit.damage_taken:.2f}", damaged_unit.team)
            result = self.combat_manager.nerve_test(damaged_unit)

            # If the result is ROUT, add to the list of units to remove
            if result == NerveResult.ROUT:
                GameLogger.result(f"  → ROUT! {damaged_unit.name} flees from the battlefield!", damaged_unit.team)
                units_to_remove.append(damaged_unit)
            elif result == NerveResult.WAVERING:
                GameLogger.result(f"  → WAVERING {damaged_unit.name} wavers but holds position",
                                  damaged_unit.team)
            else:
                GameLogger.result(f"  → STEADY {damaged_unit.name} maintains formation", damaged_unit.team)

        # Remove units that have fled
        self._remove_routed_units(game_state, units_to_remove)

    def _remove_routed_units(self, game_state, units):
        """
        Removes units that have fled from the board and from player unit lists.
        Also updates engaged_with lists of affected units.

        Args:
            game_state: Current warbringers state
            units: List of units to remove
        """
        if not units:
            return

        for unit in units:

            # First, update engaged_with lists
            # Get all units that were engaged with the removed unit
            engaged_units = list(unit._engaged_with)  # Create a copy to avoid modifying during iteration

            # Update engaged_with lists
            for engaged_id in engaged_units:
                engaged_unit = game_state.get_unit_by_id(engaged_id)
                # Safely disengage
                if unit.id in engaged_unit._engaged_with:
                    engaged_unit._engaged_with.remove(unit.id)

                GameLogger.detail(f"  - {engaged_unit} is no longer engaged with {unit}", LogCategory.RESULT)

                # If the unit is no longer engaged with any other, clear its state
                if len(engaged_unit._engaged_with) == 0:
                    GameLogger.detail(f"  - {engaged_unit} is no longer in combat", LogCategory.RESULT)

            # Clear the engaged_with list of the removed unit
            unit._engaged_with.clear()

            # Remove the unit from the board
            game_state.board.clear_unit(unit)

            # Remove the unit from the player's deployed units list
            for player in game_state.players:
                if unit in player._deployed_units:
                    player._deployed_units.remove(unit)
                    break

    def _process_movement_orders(self, game_state, movement_orders: List[MovementOrder], log_stats: bool = False, action_visualizer=None) -> \
            tuple[int, List[MovementOrder]]:
        """
        Processes all movement orders, applying changes to the warbringers state.

        Args:
            game_state: Game state
            movement_orders: List of movement orders
            log_stats: Whether to log statistics
            action_visualizer: Visualizer for actions

        Returns:
            Tuple: (Number of errors found during processing, List of successful orders)
        """
        error_count = 0
        successful_orders = []

        if not movement_orders:
            return error_count, successful_orders

        # Check that there are no duplicate orders for the same unit
        unit_ids = [order.unit_id for order in movement_orders]
        if len(unit_ids) != len(set(unit_ids)):
            # Find duplicate IDs
            duplicate_ids = [uid for uid in unit_ids if unit_ids.count(uid) > 1]
            error_msg = f"Error: Multiple movement orders for units: {set(duplicate_ids)}"
            GameLogger.error(error_msg, LogCategory.ERROR)
            raise ValueError(error_msg)

        for order in movement_orders:
            unit = game_state.get_unit_by_id(order.unit_id)
            if not unit:
                error_count += 1
                continue

            GameLogger.debug(f"Executing movement order: {order}", LogCategory.MOVEMENT)
            old_position = unit.position

            # Check if it's a charge or a normal movement
            if order.movement_type == Movement.CHARGE and order.target_unit_id is not None:
                target = game_state.get_unit_by_id(order.target_unit_id)
                if target:
                    success = self.charge(unit, target, game_state.board)

                    if success:
                        # Generate detailed movement message
                        from_pos = Board.normalize_position(old_position)
                        to_pos = Board.normalize_position(unit.position)
                        movement_msg = f"{unit} CHARGE from {from_pos} to {to_pos} against {target.name}"
                        if unit.is_engaged:
                            movement_msg += " (engaged)"
                        GameLogger.movement(movement_msg, unit.team)

                        # Record the order in statistics if available
                        if log_stats:
                            self._register_movement_order(game_state, unit, old_position, unit.position,
                                                          Movement.CHARGE, target)

                        # Add to successful orders
                        successful_orders.append(order)

                        # Visualize the charge if there's a visualizer
                        if action_visualizer:
                            action_visualizer.draw_charge_path(old_position, unit.position, unit.team)

                    else:
                        GameLogger.movement(f"\tFAILED CHARGE: {unit} couldn't charge against {target.name}", unit.team)
                        error_count += 1
                        continue
                else:
                    error_count += 1
                    continue
            else:
                # Calculate path to get terrain information
                path = game_state.board.calculate_path(old_position, order.target_position)
                has_obstacle = game_state.board.contains_blocking_terrain(path)
                has_difficult = game_state.board.contains_difficult_terrain(path)

                # Move the unit to the target position
                success = self.move(unit, order.target_position, order.movement_type, game_state.board)

                if success:
                    # Add information about the route
                    route_info = []
                    if has_obstacle:
                        route_info.append("BLOCKING TERRAIN")
                    if has_difficult:
                        route_info.append("DIFFICULT TERRAIN")

                    # Generate movement message with the required format
                    movement_type_name = order.movement_type.name
                    from_pos = Board.normalize_position(old_position)
                    to_pos = Board.normalize_position(unit.position)

                    movement_msg = f"{unit} {movement_type_name}"
                    if order.movement_type != Movement.HALT:
                        movement_msg += f" from {from_pos} to {to_pos}"
                    else:
                        movement_msg += f" at {from_pos}"

                    if has_difficult:
                        if unit.has_special_rule(SpecialRuleType.PATHFINDER) or unit.has_special_rule(
                                SpecialRuleType.FLY):
                            movement_msg += " (ignoring difficult terrain)"
                        else:
                            movement_msg += " (through difficult terrain)"

                    if unit.is_engaged:
                        movement_msg += " (engaged)"

                    GameLogger.movement(movement_msg, unit.team)

                    # Record the order in statistics if available
                    if log_stats:
                        self._register_movement_order(game_state, unit, old_position, unit.position,
                                                      order.movement_type, None)

                    # Add to successful orders
                    successful_orders.append(order)

                    # Visualize the movement if there's a visualizer
                    if action_visualizer:
                        symbol = None
                        if order.movement_type == Movement.MARCH:
                            symbol = "»"
                        elif order.movement_type == Movement.MOVE:
                            symbol = "·"
                        elif order.movement_type == Movement.HALT:
                            symbol = "■"

                        if symbol:
                            action_visualizer.draw_move_path(old_position, unit.position, symbol, unit.team)

                else:
                    GameLogger.movement(
                        f"\tFAILED MOVEMENT: {unit} couldn't move to {Board.normalize_position(order.target_position)}",
                        unit.team)
                    error_count += 1
                    continue

        return error_count, successful_orders

    def _process_ranged_orders(self, game_state, ranged_orders: List[RangedOrder], log_stats: bool = False,
                               action_visualizer=None) -> \
            tuple[int, List[RangedOrder]]:
        """
        Processes all ranged orders, applying changes to the warbringers state.

        Args:
            game_state: Game state
            ranged_orders: List of ranged orders
            log_stats: Whether to log statistics
            action_visualizer: Visualizer for actions

        Returns:
            Tuple: (Number of errors found during processing, List of successful orders)
        """
        error_count = 0
        successful_orders = []

        if not ranged_orders:
            return error_count, successful_orders

        # Check that there are no duplicate orders for the same unit
        unit_ids = [order.unit_id for order in ranged_orders]
        if len(unit_ids) != len(set(unit_ids)):
            # Find duplicate IDs
            duplicate_ids = [uid for uid in unit_ids if unit_ids.count(uid) > 1]
            error_msg = f"Error: Multiple ranged orders for units: {set(duplicate_ids)}"

            # We consider this a serious issue, only one order for each unit must be issued
            GameLogger.error(error_msg, LogCategory.ERROR)
            raise ValueError(error_msg)

        # Set to store damaged units
        damaged_units = set()

        for order in ranged_orders:
            unit = game_state.get_unit_by_id(order.unit_id)
            target = game_state.get_unit_by_id(order.target_unit_id)

            if not unit or not target:
                error_count += 1
                continue

            # Perform the ranged attack
            damage, success = self.combat_manager.ranged_attack(unit, target, game_state.board)

            if success:
                # Generate message to show the attack result
                unit_pos = Board.normalize_position(unit.position)
                target_pos = Board.normalize_position(target.position)

                ranged_msg = f"{unit} shoots from {unit_pos} at {target.name} at {target_pos}"

                if damage > 0:
                    target.take_damage(damage)
                    damaged_units.add(target)
                    ranged_msg += f" causing {damage:.2f} damage"
                else:
                    ranged_msg += " without causing damage"

                GameLogger.debug(ranged_msg, LogCategory.COMBAT)

                # Record the order in statistics if available
                if log_stats:
                    self._register_ranged_order(game_state, unit, target)

                # Add to successful orders
                successful_orders.append(order)

                # Visualize the shot if there's a visualizer
                if action_visualizer:
                    action_visualizer.draw_ranged_path(unit.position, target.position, unit.team)

            else:
                error_count += 1
                GameLogger.info(f"FAILED ATTACK: {unit} couldn't shoot at {target.name}", LogCategory.COMBAT)

        # Perform nerve tests for damaged units
        self._perform_nerve_tests(game_state, damaged_units)

        return error_count, successful_orders

    def _process_melee_orders(self, game_state, melee_orders: List[MeleeOrder], log_stats: bool = False,
                              action_visualizer=None) -> tuple[
        int, List[MeleeOrder]]:
        """
        Processes all melee combat orders, applying changes to the warbringers state.

        Args:
            game_state: Game state
            melee_orders: List of melee orders
            log_stats: Whether to log statistics
            action_visualizer: Visualizer for actions

        Returns:
            Tuple: (Number of errors found during processing, List of successful orders)
        """
        error_count = 0
        successful_orders = []

        if not melee_orders:
            return error_count, successful_orders

        # Check that there are no duplicate orders for the same unit
        unit_ids = [order.unit_id for order in melee_orders]
        if len(unit_ids) != len(set(unit_ids)):
            # Find duplicate IDs
            duplicate_ids = [uid for uid in unit_ids if unit_ids.count(uid) > 1]
            error_msg = f"Error: Multiple melee orders for units: {set(duplicate_ids)}"

            # We consider this a serious issue, only one order for each unit must be issued
            GameLogger.error(error_msg, LogCategory.ERROR)
            raise ValueError(error_msg)

        # Set to store damaged units
        damaged_units = set()

        for order in melee_orders:
            unit = game_state.get_unit_by_id(order.unit_id)
            target = game_state.get_unit_by_id(order.target_unit_id)

            if not unit or not target:
                error_count += 1
                continue

            # Perform the melee attack
            damage, success = self.combat_manager.melee_attack(unit, target)

            if success:
                # Generate message to show the attack result
                unit_pos = Board.normalize_position(unit.position)
                target_pos = Board.normalize_position(target.position)

                melee_msg = f"{unit} attacks in melee from {unit_pos} against {target.name} at {target_pos}"

                if damage > 0:
                    target.take_damage(damage)
                    damaged_units.add(target)
                    melee_msg += f" causing {damage:.2f} damage"
                else:
                    melee_msg += " without causing damage"

                GameLogger.info(melee_msg, LogCategory.COMBAT)

                # Record the order in statistics if available
                if log_stats:
                    self._register_melee_order(game_state, unit, target)

                # Add to successful orders
                successful_orders.append(order)

                # Visualize the melee combat if there's a visualizer
                if action_visualizer:
                    action_visualizer.draw_melee_indicator(unit.position, target.position, unit.team)

            else:
                error_count += 1
                GameLogger.info(f"FAILED ATTACK: {unit} couldn't attack in melee against {target.name}",
                                LogCategory.COMBAT)

        # Perform nerve tests for damaged units
        self._perform_nerve_tests(game_state, damaged_units)

        return error_count, successful_orders


    @staticmethod
    def _validate_move(unit: Unit, old_position: tuple, new_position: tuple, movement_type: Movement,
                       board: Board, ignore_blocked_path: bool = False) -> tuple[bool, bool]:
        """
        Validates if a movement is legal and if it results in 'hindered'.

        Args:
            unit: Unit to move
            old_position: Starting position
            new_position: Target position
            movement_type: Type of movement
            board: Game board
            ignore_blocked_path: Whether to ignore obstacles in the path (for charges)

        Returns:
            Tuple (is_valid: bool, is_hindered: bool)
        """
        if not unit: return False, False
        if not unit.can_move() and movement_type != Movement.HALT: return False, False
        if movement_type == Movement.MARCH and not unit.can_run(): return False, False
        if movement_type == Movement.HALT and old_position != new_position: return False, False  # Or raise error

        # Distance validation
        distance = Utils.calculate_distance(old_position, new_position)
        max_distance = unit.speed * 2 if movement_type in [Movement.MARCH, Movement.CHARGE] else unit.speed

        if distance > max_distance + Constants.FLOAT_COMPARISON_EPSILON:
            GameLogger.debug(f"Movement validation failed due to distance {distance:.2f}/{max_distance}", LogCategory.MOVEMENT)
            return False, False

        if not board.is_within_bounds(new_position[0], new_position[1]): return False, False

        # Path and terrain validation
        path = board.calculate_path(old_position, new_position)
        has_obstacles = board.contains_blocking_terrain(path)
        has_difficult_terrain = board.contains_difficult_terrain(path)

        if not ignore_blocked_path and has_obstacles and not unit.has_special_rule(SpecialRuleType.FLY):
            GameLogger.debug(f"Movement validation failed due to obstacle in path", LogCategory.MOVEMENT)
            return False, False

        if has_difficult_terrain and movement_type == Movement.MARCH and not (
                unit.has_special_rule(SpecialRuleType.PATHFINDER) or unit.has_special_rule(SpecialRuleType.FLY)):
            GameLogger.debug(f"Movement validation failed due to marching in difficult terrain without ability",
                             LogCategory.MOVEMENT)
            return False, False

        # Endpoint validation
        end_terrain_type = board.get_terrain_at(*new_position)
        if end_terrain_type == Board.BLOCKING_TERRAIN and not unit.has_special_rule(SpecialRuleType.FLY):
            GameLogger.debug(f"Movement validation failed due to blocking destination without FLY", LogCategory.MOVEMENT)
            return False, False

        # Determine if hindered
        is_hindered = has_difficult_terrain and not (
                unit.has_special_rule(SpecialRuleType.STRIDER) or
                unit.has_special_rule(SpecialRuleType.PATHFINDER) or
                unit.has_special_rule(SpecialRuleType.FLY)
        )

        return True, is_hindered

    @staticmethod
    def can_move(unit, new_position, movement_type, board, source_position=None) -> bool:
        """
        Checks if the unit can move to the target position.
        
        Args:
            unit: Unit to move
            new_position: Target position
            movement_type: Type of movement
            board: Game board
            source_position: Optional starting position (if different from unit's current position)
            
        Returns:
            True if the movement is valid, False otherwise
        """
        old_position = source_position if source_position is not None else unit.position
        is_valid, _ = ForwardModel._validate_move(unit, old_position, new_position, movement_type, board,
                                          ignore_blocked_path=False)
        return is_valid

    def move(self, unit, new_position, movement_type, board, ignore_blocked_path: bool = False,
             source_position=None) -> bool:
        """
        Moves a unit to a new position on the board.
        
        Args:
            unit: Unit to move
            new_position: Target position
            movement_type: Type of movement
            board: Game board
            ignore_blocked_path: Whether to ignore obstacles in the path
            source_position: Optional starting position (if different from unit's current position)
            
        Returns:
            True if the movement was successful, False otherwise
        """
        old_position = source_position if source_position is not None else unit.position
        is_valid, is_hindered = ForwardModel._validate_move(unit, old_position, new_position, movement_type, board,
                                                    ignore_blocked_path)

        if not is_valid:
            # Debug logs were already done in _validate_move
            return False

        # Apply state effects based on validation
        if is_hindered:
            unit.hinder()

        end_terrain_type = board.get_terrain_at(*new_position)
        unit.set_cover(end_terrain_type == Board.DIFFICULT_TERRAIN)

        # Apply state changes for moving (if not HALT)
        if movement_type != Movement.HALT:
            distance = Utils.calculate_distance(old_position, new_position)
            if distance > 0:
                unit.look_at(unit, new_position)
                unit.set_moved(True)
                if movement_type == Movement.MARCH:
                    unit.set_marched(True)

        # Update position
        unit.position = new_position
        board.update_unit_position(unit, old_position)

        return True


    @staticmethod
    def _validate_charge_conditions(charger: Unit, target: Unit, board: Board, source_position=None) -> bool:
        """
        Validates initial conditions for a charge (state, distance, LoS).
        
        Args:
            charger: Charging unit
            target: Target unit
            board: Game board
            source_position: Optional starting position (if different from charger's current position)
            
        Returns:
            True if the charge is valid, False otherwise
        """
        if not charger or not target: return False
        if charger.is_engaged or charger.is_wavering: return False

        charger_position = source_position if source_position is not None else charger.position
        distance = Utils.calculate_distance(charger_position, target.position)
        max_charge_distance = charger.speed * 2

        # Use tolerance
        if distance > max_charge_distance + Constants.FLOAT_COMPARISON_EPSILON: return False

        # LoS Check (if not flying)
        if not charger.has_special_rule(SpecialRuleType.FLY):
            has_los, _ = CombatManager.has_line_of_sight(charger_position, target.position, board,
                                                               max_charge_distance)
            if not has_los: return False

        return True

    @staticmethod
    def can_charge(charger, target, board, source_position=None) -> bool:
        """
        Checks if a unit can initiate a charge against a target.
        
        Args:
            charger: Charging unit
            target: Target unit
            board: Game board
            source_position: Optional starting position (if different from charger's current position)
            
        Returns:
            True if the charge is valid, False otherwise
        """
        return ForwardModel._validate_charge_conditions(charger, target, board, source_position)

    def charge(self, charger: Unit, target: Unit, board) -> bool:
        """
        Performs a charge of one unit against another.
        
        Args:
            charger: Charging unit
            target: Target unit
            board: Game board
            
        Returns:
            True if the charge was successful, False otherwise
        """
        if not self._validate_charge_conditions(charger, target, board):
            # Debug logs should go in _validate_charge_conditions if detail is wanted
            GameLogger.debug(f"Charge validation failed for {charger} vs {target}", LogCategory.MOVEMENT)
            return False

        # Calculate final charge position
        direction_vector = np.array(target.position) - np.array(charger.position)
        distance = Utils.calculate_distance(charger.position, target.position)
        new_position = charger.position  # Default, if distance is 0 (unlikely)

        if distance > 0:
            normalized_direction = direction_vector / distance
            charger.forward = tuple(normalized_direction)  # Update orientation
            # Calculate point just before the target
            new_position = tuple(np.array(target.position) - normalized_direction * 0.1)

        # Try to move the unit to the charge position, ignoring obstacles in the path
        # Validation of the *final* point is still done in move/_validate_move
        move_success = self.move(charger, new_position, movement_type=Movement.CHARGE, board=board,
                                 ignore_blocked_path=True)

        if not move_success:
            GameLogger.debug(f"Charge failed for {charger} because move to final position failed.",
                             LogCategory.MOVEMENT)
            return False

        # Engage units
        charger.engage(target)
        return True

    def _register_movement_order(self, game_state, unit, old_position, new_position, movement_type, target_unit=None):
        """
        Registers a movement order in statistics (for testing).
        
        Args:
            game_state: Current warbringers state
            unit: Unit performing the movement
            old_position: Starting position
            new_position: Final position
            movement_type: Type of movement
            target_unit: Target unit (only for charges)
        """
        stats_collector = next((player.agent.stats_collector
                                for player in game_state.players
                                if player and player.agent and hasattr(player.agent, 'stats_collector')),
                               None)

        if stats_collector:
            stats_collector.record_order(
                turn=game_state.turn + 1,
                order_type='MOVEMENT',
                team_id=unit.team,
                unit_id=unit.id,
                target_id=target_unit.id if target_unit else None,
                from_pos=Board.normalize_position(old_position),
                to_pos=Board.normalize_position(new_position),
                order_details=movement_type.name
            )

    def _register_ranged_order(self, game_state, unit, target):
        """
        Registers a ranged order in statistics (for testing).
        
        Args:
            game_state: Current warbringers state
            unit: Shooting unit
            target: Target unit
        """
        stats_collector = next((player.agent.stats_collector
                                for player in game_state.players
                                if player and player.agent and hasattr(player.agent, 'stats_collector')),
                               None)

        if stats_collector:
            stats_collector.record_order(
                turn=game_state.turn + 1,
                order_type='RANGED',
                team_id=unit.team,
                unit_id=unit.id,
                target_id=target.id
            )

    def _register_melee_order(self, game_state, unit, target):
        """
        Registers a melee combat order in statistics (for testing).
        
        Args:
            game_state: Current warbringers state
            unit: Attacking unit
            target: Target unit
        """
        stats_collector = next((player.agent.stats_collector
                                for player in game_state.players
                                if player and player.agent and hasattr(player.agent, 'stats_collector')),
                               None)

        if stats_collector:
            stats_collector.record_order(
                turn=game_state.turn + 1,
                order_type='MELEE',
                team_id=unit.team,
                unit_id=unit.id,
                target_id=target.id
            )


