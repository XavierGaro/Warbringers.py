from typing import Optional, Tuple

from warbringers.core.board import Board
from warbringers.core.models import Movement


class Order:
    """Base class for representing unit orders."""

    _next_order_id = 0

    def __init__(self, unit_id: int):
        """
        Initializes a basic order.
        
        Args:
            unit_id: ID of the unit receiving the order
        """
        self.unit_id = unit_id
        self.order_id = Order._next_order_id
        Order._next_order_id += 1

class MovementOrder(Order):
    """Represents a movement order for a unit."""
    
    def __init__(self, unit_id: int, movement_type: Movement, source_position: Tuple[float, float], target_position: Tuple[float, float],
                 target_unit_id: Optional[int] = None):
        """
        Initializes a movement order.
        
        Args:
            unit_id: ID of the unit to move
            movement_type: Type of movement (MOVE, MARCH, CHARGE, HALT)
            source_position: Starting position
            target_position: Destination position
            target_unit_id: Target unit ID (only for charges)
        """
        super().__init__(unit_id)
        self.movement_type = movement_type
        self.source_position = source_position
        self.target_position = target_position
        self.target_unit_id = target_unit_id  # Only for charges

    def __str__(self):
        return f"MovementOrder({self.order_id}) {self.unit_id} {self.movement_type} from {Board.normalize_position(self.source_position)} to {Board.normalize_position(self.target_position)}"

class RangedOrder(Order):
    """Represents a ranged attack order for a unit."""
    
    def __init__(self, unit_id: int, target_unit_id: int):
        """
        Initializes a ranged attack order.
        
        Args:
            unit_id: ID of the shooting unit
            target_unit_id: ID of the target unit
        """
        super().__init__(unit_id)
        self.target_unit_id = target_unit_id

    def __str__(self):
        return f"RangedOrder({self.order_id}) from {self.unit_id} to {self.target_unit_id}"

class MeleeOrder(Order):
    """Represents a melee combat order for a unit."""
    
    def __init__(self, unit_id: int, target_unit_id: int):
        """
        Initializes a melee combat order.
        
        Args:
            unit_id: ID of the attacking unit
            target_unit_id: ID of the target unit
        """
        super().__init__(unit_id)
        self.target_unit_id = target_unit_id

    def __str__(self):
        return f"MeleeOrder({self.order_id}) from {self.unit_id} to {self.target_unit_id}"