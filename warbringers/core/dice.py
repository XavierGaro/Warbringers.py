import random


class Dice:
    """Helper class to simulate dice rolls."""

    def __init__(self, num: int, max: int, mod: int = 0):
        """
        Initialize a dice roller.
        
        Args:
            num: Number of dice to roll
            max: Maximum value for each die
            mod: Modifier to add to the final result
        """
        self.num = num
        self.max_val = max
        self.mod_val = mod

    # Warning! Non-deterministic result with no seed
    def roll(self) -> int:
        """
        Roll the dice and return the sum.
        
        Returns:
            The sum of all dice plus the modifier (integer)
        """
        return sum(random.randint(1, self.max_val) for _ in range(self.num)) + self.mod_val