from typing import List, Optional, override

from warbringers.agents.action_generator import ActionGenerator
from warbringers.agents.agent import Agent, MovementOrder, RangedOrder, MeleeOrder
from warbringers.core.game_state import GameState
from warbringers.core.models import Movement
from warbringers.core.unit import Unit
from warbringers.utils.utils import Utils


class GreedyAgent(Agent):
    """
    Agent that makes decisions based on simple and direct strategies.
    Implements a greedy strategy for each phase of the warbringers.
    """

    def __init__(self):
        """
        Initializes the agent with its team.

        """
        super().__init__()

        self.action_generator = ActionGenerator()
        self.evaluations_count = 1

    @override
    def get_orders(self, game_state: GameState) -> dict[str, List[MovementOrder | RangedOrder | MeleeOrder]]:
        orders = super().get_orders(game_state)

        if self.stats_collector and self.stats_collector.is_enabled():
            self.stats_collector.record_agent_evaluations(self.team, game_state.turn, self.evaluations_count)

        return orders

    @override
    def get_movement_orders(self, friendly_units: List[Unit], enemy_units: List[Unit], game_state: GameState) -> List[MovementOrder]:
        """
        Determines movement orders for the player's units.
        Implements a simple strategy: move towards the nearest enemy.
        
        Args:
            friendly_units: List of friendly units
            enemy_units: List of enemy units
            game_state: Current warbringers state
            
        Returns:
            List of movement orders
        """
        if not enemy_units or not friendly_units:
            return []

        orders = []

        for unit in friendly_units:
            order = self._get_movement_order_for_unit(unit, enemy_units, game_state)
            orders.append(order)

        return orders

    def _get_movement_order_for_unit(self, unit: Unit, enemy_units: List[Unit], game_state: GameState) -> MovementOrder:
        """
        Determines the best movement order for a specific unit.
        
        Args:
            unit: The unit to get an order for
            enemy_units: List of enemy units
            game_state: Current warbringers state
            
        Returns:
            A movement order for the unit
        """
        default_order = MovementOrder(
            unit_id=unit.id,
            movement_type=Movement.HALT,
            source_position=unit.position if unit else (0, 0),
            target_position=unit.position if unit else (0, 0),
            target_unit_id=None
        )

        if not unit or not unit.can_move():
            return default_order

        closest_enemy = self._find_closest_enemy(unit, enemy_units, game_state)
        if not closest_enemy:
            return default_order

        closest_distance = Utils.calculate_distance(unit.position, closest_enemy.position)

        # If it can shoot and is in range, stay put
        if unit.has_ranged_attack and closest_distance <= unit.ranged_config.range:
            return default_order

        # Check if it can charge
        charge_targets = self.action_generator.get_valid_charge_targets(game_state, unit)
        if charge_targets:
            charge_target = game_state.get_unit_by_id(charge_targets[0][0])
            return MovementOrder(
                unit_id=unit.id,
                movement_type=Movement.CHARGE,
                source_position=unit.position,
                target_position=charge_target.position,
                target_unit_id=charge_target.id
            )

        # Move towards the enemy
        valid_orders = self.action_generator.generate_movement_orders_for_unit(unit.id, game_state,
                                                                               include_charges=False)

        if not valid_orders:
            return default_order

        selected_order = None
        min_distance = float('inf')
        for order in valid_orders:
            target_position = order.target_position
            distance = Utils.calculate_distance(closest_enemy.position, target_position)
            if distance < min_distance:
                min_distance = distance
                selected_order = order

        return selected_order if selected_order else default_order

    def _find_closest_enemy(self, unit: Unit, enemy_units: List[Unit], game_state: GameState) -> Optional[Unit]:
        """
        Finds the enemy closest to the given unit.
        
        Args:
            unit: The unit to find the closest enemy for
            enemy_units: List of enemy units
            game_state: Current warbringers state
            
        Returns:
            The closest enemy unit or None if there are no enemies
        """
        closest_enemy = None
        closest_distance_sq = float('inf')

        for enemy in enemy_units:
            if not enemy:
                continue

            distance_sq = Utils.calculate_distance_sq(unit.position, enemy.position)
            if distance_sq < closest_distance_sq:
                closest_distance_sq = distance_sq
                closest_enemy = enemy

        return closest_enemy

    @override
    def get_ranged_orders(self, friendly_units: List[Unit], game_state: GameState) -> List[RangedOrder]:
        """
        Determines ranged attack orders for the player's units.
        Implements a simple strategy: shoot the nearest enemy in range.
        
        Args:
            friendly_units: List of friendly units
            game_state: Current warbringers state
            
        Returns:
            List of ranged attack orders
        """
        if not friendly_units: 
            return []

        valid_orders = []

        for unit in friendly_units:
            if not unit:
                continue

            valid_targets = self.action_generator.get_valid_ranged_targets(game_state, unit)

            if valid_targets:
                valid_targets.sort(key=lambda x: x[1])
                target_id = valid_targets[0][0]

                valid_orders.append(RangedOrder(
                    unit_id=unit.id,
                    target_unit_id=target_id
                ))

        return valid_orders

    @override
    def get_melee_orders(self, friendly_units: List[Unit], game_state: GameState) -> List[MeleeOrder]:
        """
        Determines melee combat orders for the player's units.
        Implements strategy: attack the most damaged engaged enemy.
        
        Args:
            friendly_units: List of friendly units
            game_state: Current warbringers state
            
        Returns:
            List of melee combat orders
        """
        if not friendly_units: 
            return []

        all_melee_orders_by_unit = self.action_generator.generate_valid_melee_orders(game_state, friendly_units)

        selected_orders = []

        for unit_id, possible_orders in all_melee_orders_by_unit.items():
            if not possible_orders:
                continue

            # If there is only one option, take it
            if len(possible_orders) == 1:
                selected_orders.append(possible_orders[0])
            else:
                # Greedy Logic: Choose the most damaged target
                best_order_for_unit = None
                max_damage_seen = float('-inf')

                for order in possible_orders:
                    enemy_unit = game_state.units_registry.get(order.target_unit_id)

                    if not enemy_unit:
                        continue

                    if enemy_unit.damage_taken > max_damage_seen:
                        max_damage_seen = enemy_unit.damage_taken
                        best_order_for_unit = order

                if best_order_for_unit:
                    selected_orders.append(best_order_for_unit)
                elif possible_orders:  # Fallback: if something failed, add the first order as in the previous logic
                    selected_orders.append(possible_orders[0])

        return selected_orders

    def __str__(self):
        return f"GreedyAgent(team_id={self.team})"
