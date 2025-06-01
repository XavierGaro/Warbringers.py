import copy
import time
import unittest

from warbringers.core.board import Board, TerrainMatrix
from warbringers.core.game_state import GameState
from warbringers.core.models import UnitType
from warbringers.core.player import Player
from warbringers.rules.stat_block import StatBlock, StatBlockConfig, StatBlockTemplate
from warbringers.core.unit import Unit
from warbringers.visualization.board_renderer_ascii import BoardRendererAscii


class TestBoardOptimization(unittest.TestCase):
    """Tests to verify the optimization of the Board and GameState classes."""
    
    def setUp(self):
        """Initial setup for the tests."""
        # Create a basic board for testing
        self.board = Board(width=30, height=20)
        self.renderer = BoardRendererAscii()
        
        # Create configurations for test units
        self.troop_config = StatBlockConfig(
            unit_size=1,
            unit_strength=1,
            attacks=6,
            nerve_wave=8,
            nerve_rout=10,
            points=100
        )
        
        # Create a test unit
        self.stat_block = StatBlockTemplate(
            name="Test Unit",
            speed=5,
            melee=4,
            ranged=0,
            defense=4,
            height=2,
            stat_block_configs=[self.troop_config],
            unit_size=1,
            unit_type=UnitType.INFANTRY,
            marker="T"
        )
        
    def test_board_memory_usage(self):
        """Verify that the optimized board uses less memory."""
        # Create a large board for testing
        large_board_old = self._create_old_board(100, 100)
        large_board_new = Board(100, 100)
        
        # Add some elements
        large_board_old.place_forest((50, 50), 10)
        large_board_new.place_forest((50, 50), 10)
        
        large_board_old.place_building((20, 20), 10, 5, 45)
        large_board_new.place_building((20, 20), 10, 5, 45)
        
        # Verify that the new board uses dictionaries and not complete matrices
        self.assertIsInstance(large_board_new.terrain, TerrainMatrix)
        self.assertIsInstance(large_board_new.terrain_visual, dict)
        self.assertIsInstance(large_board_new.temp_visual, dict)
        
        # Verify that the dictionaries contain only non-empty elements
        # The terrain is mostly open, it should have many fewer entries than cells
        self.assertLess(len(large_board_new.terrain.data), large_board_new.width * large_board_new.height)
        
    def test_board_copy_speed(self):
        """Verify that copying the optimized board is faster."""
        # Create a large board for testing
        large_board = Board(100, 100)
        
        # Add some elements
        large_board.place_forest((50, 50), 10)
        large_board.place_building((20, 20), 10, 5, 45)
        
        # Measure copy time
        start_time = time.time()
        board_copy = copy.copy(large_board)
        copy_time = time.time() - start_time
        
        # Should be very fast (less than 1ms normally)
        self.assertLess(copy_time, 0.01)
        
        # Verify that the copy maintains references to immutable elements
        self.assertIs(board_copy.terrain, large_board.terrain)
        self.assertIs(board_copy.terrain_visual, large_board.terrain_visual)
        
        # Verify that mutable elements are independent
        self.assertIsNot(board_copy.temp_visual, large_board.temp_visual)
        self.assertIsNot(board_copy.unit_positions, large_board.unit_positions)
        
    def test_board_rendering(self):
        """Verify that rendering still works correctly."""
        # Create a test board
        test_board = Board(width=10, height=10, renderer=self.renderer)
        
        # Add some elements
        test_board.place_forest((5, 5), 2)
        
        # Create test unit
        unit_stat = StatBlock(stat_block_template=self.stat_block, unit_size=1)
        unit = Unit(unit_stat)
        unit.team = 1
        unit.position = (3, 3)
        
        # Place unit
        test_board.place_unit(unit)
        
        # Perform rendering (verify that it doesn't cause exceptions)
        try:
            test_board.display()
            # If we get here, rendering worked
            self.assertTrue(True)
        except Exception as e:
            self.fail(f"Rendering failed with exception: {e}")
            
    def test_game_state_copy(self):
        """Verify that copying GameState is efficient and maintains functionality."""
        # Create players and units
        players = self._create_test_players(2, 3)
        
        # Create GameState
        game_state = GameState(players, self.board)
        
        # Measure copy time
        start_time = time.time()
        state_copy = copy.copy(game_state)
        copy_time = time.time() - start_time
        
        # Copying should be reasonably fast
        print(f"GameState copy time: {copy_time * 1000:.2f} ms")
        
        # Verify that the copy maintains the same structure
        self.assertEqual(len(state_copy.players), len(game_state.players))
        
        for i, player in enumerate(game_state.players):
            new_player = state_copy.players[i]
            
            # Verify shared immutable attributes
            self.assertIs(new_player.agent, player.agent)
            self.assertEqual(new_player.team, player.team)
            
            # Verify deployed units copied correctly
            self.assertEqual(len(new_player._deployed_units), len(player._deployed_units))
            
            for j, unit in enumerate(player._deployed_units):
                new_unit = new_player._deployed_units[j]
                
                # Verify that immutable attributes are shared
                self.assertIs(new_unit.stat_block, unit.stat_block)
                
                # Verify that mutable attributes are independent
                unit.position = (999, 999)  # Modify original
                self.assertNotEqual(new_unit.position, unit.position)
        
        # Verify that the board is copied by reference for immutable elements
        self.assertIs(state_copy.board.terrain, game_state.board.terrain)
        self.assertIs(state_copy.board.terrain_visual, game_state.board.terrain_visual)
        
    def test_unit_engagement_after_copy(self):
        """Verify that engaged_with relationships are maintained after copying."""
        # Create players and units
        players = self._create_test_players(2, 2)
        
        # Create GameState
        game_state = GameState(players, self.board)
        
        # Create engaged_with relationship between units
        unit1 = players[0]._deployed_units[0]
        unit2 = players[1]._deployed_units[0]
        unit1.engage(unit2)
        
        # Verify that the units are engaged
        self.assertIn(unit2.id, unit1._engaged_with)
        self.assertIn(unit1.id, unit2._engaged_with)
        
        # Copy the state
        state_copy = copy.copy(game_state)
        
        # Get references to the new units
        new_unit1 = state_copy.units_registry[unit1.id]
        new_unit2 = state_copy.units_registry[unit2.id]
        
        # Verify that the engaged_with relationship is maintained
        self.assertEqual(len(new_unit1._engaged_with), 1)
        self.assertEqual(len(new_unit2._engaged_with), 1)
        self.assertIn(new_unit2.id, new_unit1._engaged_with)
        self.assertIn(new_unit1.id, new_unit2._engaged_with)
        
        # Verify that the relationships are independent
        unit1._engaged_with.clear()
        self.assertFalse(unit1._engaged_with)  # Original is no longer engaged
        self.assertTrue(new_unit1._engaged_with)  # Copy is still engaged
        
    def _create_test_players(self, num_players, units_per_player):
        """Create test players with units."""
        players = []
        
        for p in range(num_players):
            # Create units
            units = []
            for u in range(units_per_player):
                unit_stat = StatBlock(stat_block_template=self.stat_block, unit_size=1)
                unit = Unit(unit_stat)
                unit.team = p
                unit.position = (p*5 + u, p*5 + u)
                units.append(unit)
                
            # Create player
            player = Player({"units": units}, team=p)
            player._deployed_units = units
            players.append(player)
            
        return players
        
    def _create_old_board(self, width, height):
        """Create a board with the previous implementation (matrices instead of dictionaries)."""
        class OldBoard:
            def __init__(self, width, height):
                self.width = width
                self.height = height
                self.terrain = [[Board.OPEN_TERRAIN for _ in range(width)] for _ in range(height)]
                self.terrain_visual = [[" " for _ in range(width)] for _ in range(height)]
                self.temp_visual = [[" " for _ in range(width)] for _ in range(height)]
                
            def place_forest(self, center, radius):
                pass
                
            def place_building(self, center, width, height, angle):
                pass
                
        return OldBoard(width, height)


if __name__ == '__main__':
    unittest.main() 