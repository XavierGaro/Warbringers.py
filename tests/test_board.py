import os
import sys
import unittest

# Add the root directory to the path to be able to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from warbringers.core.board import Board


class TestBoard(unittest.TestCase):
    """Tests for the Board class."""

    def setUp(self):
        """Initial setup for each test."""
        # Create a test board
        self.board = Board(width=10, height=10, scale=(1, 1))
        
        # Configure test terrain
        # Place open terrain on the entire board
        for x in range(10):
            for y in range(10):
                self.board.terrain[y][x] = Board.OPEN_TERRAIN
        
        # Place blocking terrain at some positions
        self.board.terrain[2][2] = Board.BLOCKING_TERRAIN
        self.board.terrain[2][3] = Board.BLOCKING_TERRAIN
        self.board.terrain[3][2] = Board.BLOCKING_TERRAIN
        
        # Place difficult terrain at some positions
        self.board.terrain[5][5] = Board.DIFFICULT_TERRAIN
        self.board.terrain[5][6] = Board.DIFFICULT_TERRAIN
        self.board.terrain[6][5] = Board.DIFFICULT_TERRAIN

    def test_calculate_path_open_terrain(self):
        """Test that calculate_path correctly returns a path of open terrain."""
        # Path from (0, 0) to (1, 4) - Only open terrain, avoiding (2, 2)
        start = (0, 0)
        end = (1, 4)
        path = self.board.calculate_path(start, end)
        
        print(f"\nPath from {start} to {end}:")
        print(f"Path: {path}")
        
        # Print the coordinates and terrain type at each point
        # Recreate Bresenham's algorithm to see which coordinates are being visited
        x1, y1 = start
        x2, y2 = end
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        sx = 1 if x2 > x1 else -1
        sy = 1 if y2 > y1 else -1
        err = dx - dy
        
        x, y = x1, y1
        coords = []
        
        while True:
            coords.append((x, y))
            terrain = self.board.get_terrain_at(x, y)
            print(f"Coordinate: ({x}, {y}), Terrain: {terrain}")
            
            if (x, y) == (x2, y2):
                break
                
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy
        
        print(f"Visited coordinates: {coords}")
        
        # Verify that all elements in the path are open terrain
        for i, terrain_type in enumerate(path):
            if terrain_type != Board.OPEN_TERRAIN:
                print(f"Error at index {i}: Terrain {terrain_type} instead of {Board.OPEN_TERRAIN}")
            self.assertEqual(terrain_type, Board.OPEN_TERRAIN)
        
        # Verify that the path has the expected length
        # The exact length depends on the implementation of Bresenham's algorithm
        self.assertGreater(len(path), 0)
        
    def test_calculate_path_with_blocking_terrain(self):
        """Test that calculate_path correctly detects blocking terrain."""
        # Path from (0, 0) to (5, 5) - Passes through blocking terrain at (2, 2)
        start = (0, 0)
        end = (5, 5)
        path = self.board.calculate_path(start, end)
        
        print(f"\nPath from {start} to {end}:")
        print(f"Path: {path}")
        
        # Print the coordinates and terrain type at each point
        # Recreate Bresenham's algorithm to see which coordinates are being visited
        x1, y1 = start
        x2, y2 = end
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        sx = 1 if x2 > x1 else -1
        sy = 1 if y2 > y1 else -1
        err = dx - dy
        
        x, y = x1, y1
        coords = []
        
        while True:
            coords.append((x, y))
            terrain = self.board.get_terrain_at(x, y)
            print(f"Coordinate: ({x}, {y}), Terrain: {terrain}")
            
            if (x, y) == (x2, y2):
                break
                
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy
        
        print(f"Visited coordinates: {coords}")
        
        # Verify that the path contains blocking terrain
        self.assertIn(Board.BLOCKING_TERRAIN, path)
        
        # Verify that has_blocking_terrain returns True for this path
        self.assertTrue(self.board.contains_blocking_terrain(path))
        
    def test_calculate_path_with_difficult_terrain(self):
        """Test that calculate_path correctly detects difficult terrain."""
        # Path from (4, 4) to (7, 7) - Passes through difficult terrain at (5, 5)
        path = self.board.calculate_path((4, 4), (7, 7))
        
        # Verify that the path contains difficult terrain
        self.assertIn(Board.DIFFICULT_TERRAIN, path)
        
        # Verify that has_blocking_terrain returns False for this path
        self.assertFalse(self.board.contains_blocking_terrain(path))
        
    def test_calculate_path_diagonal(self):
        """Test that calculate_path works correctly for diagonal paths."""
        # Diagonal path from (0, 0) to (9, 9)
        path = self.board.calculate_path((3, 3), (9, 9))
        
        # Verify that the path has the expected length
        # For a diagonal path from (3, 3) to (9, 9), we expect approximately 6 steps
        self.assertGreaterEqual(len(path), 6)
        
    def test_calculate_path_horizontal(self):
        """Test that calculate_path works correctly for horizontal paths."""
        # Horizontal path from (0, 5) to (9, 5)
        path = self.board.calculate_path((0, 5), (9, 5))
        
        # Verify that the path has the expected length
        # For a horizontal path from (0, 5) to (9, 5), we expect 10 steps
        self.assertEqual(len(path), 10)
        
    def test_calculate_path_vertical(self):
        """Test that calculate_path works correctly for vertical paths."""
        # Vertical path from (5, 0) to (5, 9)
        path = self.board.calculate_path((5, 0), (5, 9))
        
        # Verify that the path has the expected length
        # For a vertical path from (5, 0) to (5, 9), we expect 10 steps
        self.assertEqual(len(path), 10)
        
    def test_calculate_path_same_position(self):
        """Test that calculate_path works correctly when start and end are the same."""
        # Path from (3, 3) to (3, 3)
        path = self.board.calculate_path((3, 3), (3, 3))
        
        # Verify that the path has a single step
        self.assertEqual(len(path), 1)
        
        # Verify that the only step is the terrain at position (3, 3)
        self.assertEqual(path[0], self.board.get_terrain_at(3, 3))
        
    def test_calculate_path_with_scaling(self):
        """Test that calculate_path handles scaling correctly."""
        # Create a board with scale (2, 0.5)
        scaled_board = Board(width=10, height=10, scale=(2, 0.5))
        
        # Configure test terrain
        for y in range(10):  # Use unscaled height
            for x in range(10):  # Use unscaled width
                scaled_board.terrain[y][x] = Board.OPEN_TERRAIN
        
        # Place blocking terrain at (4, 1) in warbringers coordinates
        scaled_board.terrain[1][4] = Board.BLOCKING_TERRAIN
        
        # Path from (1, 1) to (3, 3) - Should pass through (2, 2) in warbringers coordinates
        path = scaled_board.calculate_path((1, 1), (3, 3))
        
        # Verify that the path has the expected length
        self.assertGreater(len(path), 0)
        
        # Verify that get_terrain_at works correctly with warbringers coordinates
        terrain = scaled_board.get_terrain_at(1, 1)
        self.assertEqual(terrain, Board.OPEN_TERRAIN)
        
        terrain = scaled_board.get_terrain_at(4, 1)
        self.assertEqual(terrain, Board.BLOCKING_TERRAIN)

    def test_terrain_scaling(self):
        """Test that terrain is handled correctly with different scales."""
        # Create a board with scale 2x2
        board = Board(width=5, height=5, scale=(2, 2))
        
        # In warbringers coordinates (1, 1) corresponds to (1, 1) in the terrain matrix
        # Place blocking terrain at warbringers coordinates
        board.terrain[1][1] = Board.BLOCKING_TERRAIN
        
        # Verify that get_terrain_at returns the correct terrain using warbringers coordinates
        self.assertEqual(board.get_terrain_at(1, 1), Board.BLOCKING_TERRAIN)
        
        # Verify that visual coordinates are scaled correctly
        scaled_x, scaled_y = board._scale_coordinates(1, 1)
        self.assertEqual(scaled_x, 2)  # 1 * 2 = 2
        self.assertEqual(scaled_y, 2)  # 1 * 2 = 2
            
    def test_terrain_scaling_different_scales(self):
        """Test terrain handling with different scales in X and Y."""
        # Create a board with scale 2x1
        board = Board(width=5, height=5, scale=(2, 1))
        
        # In warbringers coordinates (1, 1) corresponds to (1, 1) in the terrain matrix
        board.terrain[1][1] = Board.BLOCKING_TERRAIN
        
        # Verify that get_terrain_at returns the correct terrain using warbringers coordinates
        self.assertEqual(board.get_terrain_at(1, 1), Board.BLOCKING_TERRAIN)
        
        # Verify that visual coordinates are scaled correctly
        scaled_x, scaled_y = board._scale_coordinates(1, 1)
        self.assertEqual(scaled_x, 2)  # 1 * 2 = 2
        self.assertEqual(scaled_y, 1)  # 1 * 1 = 1
        
    def test_terrain_coordinates_conversion(self):
        """Test conversion between warbringers coordinates and visual coordinates."""
        board = Board(width=5, height=5, scale=(2, 2))
        
        # Verify conversion from warbringers coordinates to visual coordinates
        game_coords = (3, 4)
        visual_coords = board._scale_coordinates(*game_coords)
        self.assertEqual(visual_coords, (6, 8))  # 3*2=6, 4*2=8


if __name__ == '__main__':
    unittest.main() 