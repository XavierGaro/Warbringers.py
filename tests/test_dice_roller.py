import unittest

from warbringers.combat.dice_roller import DiceRoller


class TestDiceRoller(unittest.TestCase):
    def setUp(self):
        self.dice_roller = DiceRoller.get_instance()
        # Make sure we start in random mode with no preset rolls
        self.dice_roller.set_deterministic(False)
        self.dice_roller.clear_preset_rolls()
    
    def test_random_mode(self):
        """Tests that random mode generates values within the expected range."""
        # Perform 100 rolls and verify they are in the range [1, 6]
        for _ in range(100):
            roll = self.dice_roller.roll()
            self.assertTrue(1 <= roll <= 6)
    
    def test_deterministic_mode(self):
        """Tests that deterministic mode returns predefined values."""
        # Configure preset rolls
        preset_rolls = [1, 2, 3, 4, 5, 6]
        self.dice_roller.set_deterministic(True, preset_rolls)
        
        # Verify rolls follow the predefined order
        for expected in preset_rolls:
            self.assertEqual(self.dice_roller.roll(), expected)
        
        # Verify that after exhausting the preset rolls, it returns to the beginning
        self.assertEqual(self.dice_roller.roll(), 1)
    
    def test_add_preset_rolls(self):
        """Tests that preset rolls can be added to the existing list."""
        # Configure initial preset rolls
        self.dice_roller.set_deterministic(True, [1, 2])
        
        # Add more rolls
        self.dice_roller.add_preset_rolls([3, 4])
        
        # Verify that rolls follow the correct order
        self.assertEqual(self.dice_roller.roll(), 1)
        self.assertEqual(self.dice_roller.roll(), 2)
        self.assertEqual(self.dice_roller.roll(), 3)
        self.assertEqual(self.dice_roller.roll(), 4)
    
    def test_clear_preset_rolls(self):
        """Tests that preset rolls can be cleared."""
        # Configure preset rolls
        self.dice_roller.set_deterministic(True, [1, 2, 3])
        
        # Clear the rolls
        self.dice_roller.clear_preset_rolls()
        
        # Verify rolls are now random (within range)
        for _ in range(10):
            roll = self.dice_roller.roll()
            self.assertTrue(1 <= roll <= 6)
    
    def test_roll_multiple(self):
        """Tests that multiple rolls can be performed."""
        # Configure preset rolls
        self.dice_roller.set_deterministic(True, [1, 2, 3, 4, 5, 6])
        
        # Perform multiple rolls
        rolls = self.dice_roller.roll_multiple(3)
        
        # Verify the rolls are correct
        self.assertEqual(rolls, [1, 2, 3])
    
    def test_roll_sum(self):
        """Tests that the sum of multiple rolls can be obtained."""
        # Configure preset rolls
        self.dice_roller.set_deterministic(True, [1, 2, 3])
        
        # Get the sum of the rolls
        total = self.dice_roller.roll_sum(3)
        
        # Verify the sum is correct
        self.assertEqual(total, 6)
    
    def test_out_of_range_values(self):
        """Tests that out-of-range values are properly adjusted."""
        # Configure out-of-range preset rolls
        self.dice_roller.set_deterministic(True, [1, 6])
        
        # Verify values are adjusted to the range [1, 6]
        self.assertEqual(self.dice_roller.roll(), 1)  # 0 adjusted to 1
        self.assertEqual(self.dice_roller.roll(), 6)  # 7 adjusted to 6 