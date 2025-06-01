import random
from typing import List, Optional

from warbringers.utils.game_logger import GameLogger, LogCategory


class DiceRoller:
    """
    Class to manage dice rolls in the warbringers.
    Allows switching between a stochastic (random) and deterministic (controlled) model.
    """
    _instance = None
    
    @classmethod
    def get_instance(cls) -> 'DiceRoller':
        """
        Singleton implementation to ensure a single instance.
        
        Returns:
            The singleton instance of DiceRoller
        """
        if cls._instance is None:
            cls._instance = DiceRoller()
        return cls._instance
    
    def __init__(self):
        """Initializes the DiceRoller in random mode by default."""
        self.deterministic = False
        self.preset_rolls = []
        self.roll_index = 0
    
    def set_deterministic(self, deterministic: bool, preset_rolls: Optional[List[int]] = None) -> None:
        """
        Configures the rolling mode.
        
        Args:
            deterministic: True for deterministic mode, False for random
            preset_rolls: List of predefined results for deterministic mode
        """
        self.deterministic = deterministic
        self.preset_rolls = preset_rolls # None is a valid preset
        self.roll_index = 0


    def add_preset_rolls(self, rolls: List[int]) -> None:
        """
        Adds predefined results to the existing list.
        
        Args:
            rolls: List of results to add
        """
        self.preset_rolls.extend(rolls)
    
    def clear_preset_rolls(self) -> None:
        """Clears the list of predefined results."""
        self.preset_rolls = []
        self.roll_index = 0
    
    def roll(self, min_val: int = 1, max_val: int = 6, mod_val: int = 0) -> int:
        """
        Rolls a die.
        
        Args:
            min_val: Minimum value of the die (default 1)
            max_val: Maximum value of the die (default 6)
            mod_val: Modifier to add to the result (default 0)
            
        Returns:
            Result of the roll (integer)
        """
        if self.deterministic:

            if self.preset_rolls:
                # Deterministic mode: use the next predefined value
                if self.roll_index >= len(self.preset_rolls):
                    # If we run out of values, go back to the beginning
                    self.roll_index = 0

                result = self.preset_rolls[self.roll_index]
                self.roll_index += 1

                # Make sure the result is in the requested range
                if result < min_val or result > max_val:
                    GameLogger.warning(
                        f"Predefined value {result} outside the range [{min_val}, {max_val}]",
                        LogCategory.WARNING)
                    result = min_val

                return result + mod_val

            else:
                # Average roll
                return (max_val + min_val) / 2 + mod_val
        else:
            return random.randint(min_val, max_val) + mod_val
    
    def roll_multiple(self, num_dice: int, min_val: int = 1, max_val: int = 6, mod_val: int = 0) -> List[int]:
        """
        Rolls multiple dice.
        
        Args:
            num_dice: Number of dice to roll
            min_val: Minimum value of each die (default 1)
            max_val: Maximum value of each die (default 6)
            mod_val: Modifier to add to each result (default 0)
            
        Returns:
            List with the results of the rolls (list of integers)
        """
        return [self.roll(min_val, max_val, mod_val) for _ in range(num_dice)]
    
    def roll_sum(self, num_dice: int, min_val: int = 1, max_val: int = 6, mod_val: int = 0) -> int:
        """
        Rolls multiple dice and returns the sum.
        
        Args:
            num_dice: Number of dice to roll
            min_val: Minimum value of each die (default 1)
            max_val: Maximum value of each die (default 6)
            mod_val: Modifier to add to each result (default 0)
            
        Returns:
            Sum of the results of the rolls (integer)
        """
        return sum(self.roll_multiple(num_dice, min_val, max_val, mod_val))