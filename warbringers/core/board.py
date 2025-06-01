import json
import math
import random

from colorama import Style

from warbringers.core.unit import Unit
from warbringers.utils.game_logger import GameLogger, LogCategory
from warbringers.utils.utils import Utils, ColorManager
from warbringers.visualization.board_renderer import BoardRenderer


class DeploymentArea:
    """Class to represent a deployment zone."""

    def __init__(self, size: tuple[int, int], center: tuple[int, int], orientation: tuple[int, int]):
        """
        Initialize a deployment area.
        
        Args:
            size: Dimensions (width, height) of the deployment area
            center: Central coordinates (x, y) of the deployment area
            orientation: Direction vector (dx, dy) indicating the facing of units
        """
        self.size = size
        self.center = center
        self.orientation = orientation

    def draw_deployment(self, board):
        """
        Draws the deployment area on the board. Used for debugging.
        
        Args:
            board: Board instance to draw on
        """
        half_width = self.size[0] // 2
        half_height = self.size[1] // 2

        min_x = max(self.center[0] - half_width, 0)
        max_x = min(self.center[0] + half_width - 1, board.width - 1)
        min_y = max(self.center[1] - half_height, 0)
        max_y = min(self.center[1] + half_height - 1, board.height - 1)

        for x in range(min_x, max_x + 1):
            for y in range(min_y, max_y + 1):
                # Draw marker for visualization
                board.place_marker((x, y), ":", 7)

    def generate_random_positions(self, num_positions: int, board: "Board"):
        """
        Generates unique random positions within the deployment area.
        
        Args:
            num_positions: Number of positions to generate
            board: Board instance for area visualization
            
        Returns:
            List of unique position tuples (x, y)
        """
        half_width = self.size[0] // 2
        half_height = self.size[1] // 2

        # Limit positions within the area
        min_x = max(self.center[0] - half_width, 0)
        max_x = min(self.center[0] + half_width - 1, board.width - 1)
        min_y = max(self.center[1] - half_height, 0)
        max_y = min(self.center[1] + half_height - 1, board.height - 1)

        # Generate all positions in the area
        all_positions = []
        for x in range(min_x, max_x + 1):
            for y in range(min_y, max_y + 1):
                all_positions.append((x, y))

        # Select unique random positions
        return random.sample(all_positions, min(num_positions, len(all_positions)))

    def generate_equidistant_positions(self, num_positions: int, board: "Board"):
        """
        Deploys player units equitably in a line within the deployment area.
        
        Args:
            num_positions: Number of positions to generate
            board: Board instance for deployment visualization
            
        Returns:
            List of equidistant position tuples (x, y)
        """
        half_width = self.size[0] // 2
        half_height = self.size[1] // 2

        # Area coordinates
        min_x = max(self.center[0] - half_width, 0)
        max_x = min(self.center[0] + half_width - 1, board.width - 1)
        min_y = max(self.center[1] - half_height, 0)
        max_y = min(self.center[1] + half_height - 1, board.height - 1)

        # Orientation
        orientation = self.orientation

        if orientation == (0, 1) or orientation == (0, -1):  # Deployment along X axis
            positions = [
                (int(min_x + i * (max_x - min_x) / (num_positions + 1)), self.center[1])
                for i in range(1, num_positions + 1)
            ]
        elif orientation == (1, 0) or orientation == (-1, 0):  # Deployment along Y axis
            positions = [
                (self.center[0], int(min_y + i * (max_y - min_y) / (num_positions + 1)))
                for i in range(1, num_positions + 1)
            ]
        else:
            raise ValueError(f"Invalid orientation: {orientation}")

        if orientation in [(0, -1), (-1, 0)]:
            positions = positions[::-1]

        return positions

    def __repr__(self):
        return (
            f"DeploymentArea(size={self.size}, "
            f"center={self.center}, orientation={self.orientation})"
        )


class TerrainMatrix:
    """
    Class that emulates a two-dimensional matrix but uses a dictionary internally.
    This allows maintaining compatibility with existing code that expects a matrix,
    while internally using a dictionary for greater memory efficiency.
    """

    def __init__(self, width, height, default_value):
        """
        Initialize a terrain matrix.
        
        Args:
            width: Width of the matrix
            height: Height of the matrix
            default_value: Default value for empty cells
        """
        self.width = width
        self.height = height
        self.default_value = default_value
        self.data = {}  # (x, y) -> value

    def __getitem__(self, y):
        """
        Allows access as matrix[y][x]
        
        Args:
            y: Y coordinate (row index)
            
        Returns:
            A TerrainMatrixRow object that handles the x indexing
        """
        return TerrainMatrixRow(self, y)

    def get(self, x, y):
        """
        Gets the value at position (x, y)
        
        Args:
            x: X coordinate
            y: Y coordinate
            
        Returns:
            The value at the position or the default value if not set
        """
        return self.data.get((x, y), self.default_value)

    def set(self, x, y, value):
        """
        Sets the value at position (x, y)
        
        Args:
            x: X coordinate
            y: Y coordinate
            value: Value to set
        """
        if value == self.default_value:
            # If the value is the default, remove the entry to save memory
            if (x, y) in self.data:
                del self.data[(x, y)]
        else:
            self.data[(x, y)] = value


class TerrainMatrixRow:
    """Helper class to emulate a row in the matrix"""

    def __init__(self, matrix, y):
        """
        Initialize a matrix row.
        
        Args:
            matrix: Parent TerrainMatrix
            y: Y coordinate (row index)
        """
        self.matrix = matrix
        self.y = y

    def __getitem__(self, x):
        """
        Allows access as matrix[y][x]
        
        Args:
            x: X coordinate (column index)
            
        Returns:
            The value at position (x, y)
        """
        return self.matrix.get(x, self.y)

    def __setitem__(self, x, value):
        """
        Allows assignment as matrix[y][x] = value
        
        Args:
            x: X coordinate (column index)
            value: Value to set
        """
        self.matrix.set(x, self.y, value)


class Board:
    """Class to represent and manage a warbringers board optimized using dictionaries"""
    OPEN_TERRAIN = 0
    BLOCKING_TERRAIN = 1
    DIFFICULT_TERRAIN = 2

    # Default value (blank space) used when there is no content
    DEFAULT_CELL = " "

    def __init__(self, width: int = 72, height: int = 48, scale: tuple[float, float] = (2, 0.5),
                 renderer: BoardRenderer = None):
        """
        Initialize a warbringers board.
        
        Args:
            width: Width of the board in warbringers units
            height: Height of the board in warbringers units
            scale: Scaling factors (x_scale, y_scale) for display
            renderer: Optional renderer to visualize the board
        """
        self.width = width
        self.height = height
        self.scale = scale
        self.renderer = renderer

        # Scaled dimensions only for visual representation
        self.scaled_width = int(width * scale[0])
        self.scaled_height = int(height * scale[1])

        # Dictionary to track units at each position
        self.unit_positions = {}

        # Deployment areas
        self.deployment_areas = []

        # Instead of matrices, we use dictionaries to store only non-empty cells
        # Where the key is (x, y) and the value is the character/string to display
        self.terrain_visual = {}  # Immutable after initialization
        self.temp_visual = {}  # Mutable, for temporary elements

        # For terrain we use the TerrainMatrix class that emulates a matrix but uses a dictionary
        self.terrain = TerrainMatrix(width, height, self.OPEN_TERRAIN)

    def is_within_bounds(self, x: int, y: int, scaled: bool = False) -> bool:
        """
        Checks if coordinates are within the board boundaries.
        
        Args:
            x: X coordinate
            y: Y coordinate
            scaled: Whether the coordinates are in display space (True) or warbringers space (False)
            
        Returns:
            True if coordinates are within bounds, False otherwise
        """
        if scaled:
            return 0 <= x < self.scaled_width and 0 <= y < self.scaled_height
        return 0 <= x < self.width and 0 <= y < self.height

    def _scale_coordinates(self, x: int, y: int) -> tuple[int, int]:
        """
        Converts warbringers coordinates to display coordinates.
        This is a one-way operation, used only for drawing.
        
        Args:
            x: X coordinate in warbringers space
            y: Y coordinate in warbringers space
            
        Returns:
            Tuple with scaled coordinates (x, y) in display space
        """
        return Utils.round_to_nearest(x * self.scale[0]), Utils.round_to_nearest(y * self.scale[1])

    def place_unit(self, unit: Unit):
        """
        Places a unit on the board.
        
        Args:
            unit: Unit to place
            
        Raises:
            ValueError: If the position is outside the board boundaries
        """
        position = Board.normalize_position(unit.position)
        x, y = position

        if not self.is_within_bounds(x, y):
            # Fix to continue execution, this happens very rarely due to rounding problems
            if x < 0: x = 0
            if y < 0: y = 0
            if x > self.width: x = self.width - 1
            if y > self.height: y = self.height - 1

            # raise ValueError(f"Coordinates outside the board boundaries: ({x}, {y})")
            GameLogger.error(f"Coordinates outside the board boundaries: ({x}, {y})", LogCategory.MOVEMENT)

        # Register the unit at the position
        if position not in self.unit_positions:
            self.unit_positions[position] = []

        # Avoid duplicates
        if unit not in self.unit_positions[position]:
            self.unit_positions[position].append(unit)

        # Update unit visualization
        self._update_unit_visualization(position)

    def _update_unit_visualization(self, position):
        """
        Updates the visualization of units at a position.
        
        Args:
            position: Position tuple (x, y) to update
        """
        if position not in self.unit_positions:
            return

        units_at_position = self.unit_positions[position]
        scaled_pos = self._scale_coordinates(*position)

        if len(units_at_position) == 1:
            # If there's only one unit, show its normal marker
            unit = units_at_position[0]
            color_code = ColorManager.get_team_color(unit.team)
            self.temp_visual[scaled_pos] = f"{color_code}{unit.marker}{Style.RESET_ALL}"
        else:
            # If there are multiple units, show the number of units
            # Determine color based on whether they're from the same team or not
            teams = set(u.team for u in units_at_position)
            if len(teams) == 1:
                # All units are from the same team
                color = units_at_position[0].team
            else:
                # Units from different teams - use LIGHTMAGENTA_EX (code 10)
                color = 10

            # Show the number of units
            color_code = ColorManager.get_team_color(color)
            self.temp_visual[scaled_pos] = f"{color_code}{len(units_at_position)}{Style.RESET_ALL}"

    def place_marker(self, position: tuple[int, int], marker: str, color: int):
        """
        Places a marker at the specified position.
        
        Args:
            position: Position (x, y) where to place the marker
            marker: Character to use as marker
            color: Color code for the marker
        """
        x, y = position
        scaled_pos = self._scale_coordinates(x, y)

        # Check that coordinates are within the board
        if not self.is_within_bounds(scaled_x := scaled_pos[0], scaled_y := scaled_pos[1], scaled=True):
            return

        # Get the corresponding color
        color_code = ColorManager.get_team_color(color)

        # Place the marker on the board using the dictionary
        self.temp_visual[scaled_pos] = f"{color_code}{marker}{Style.RESET_ALL}"

    def place_forest(self, center: tuple[int, int], radius: int):
        """
        Places a forest on the board.
        
        Args:
            center: Center of the forest (x, y)
            radius: Radius of the forest
        """
        center_x, center_y = center

        for y in range(center_y - radius, center_y + radius + 1):
            for x in range(center_x - radius, center_x + radius + 1):
                # Check if the point is within the circle
                if (x - center_x) ** 2 + (y - center_y) ** 2 <= radius ** 2:
                    # Check that coordinates are within the board
                    if self.is_within_bounds(x, y):
                        # Place difficult terrain
                        self.place_terrain((x, y), self.DIFFICULT_TERRAIN)

                        # Visualize the forest
                        scaled_pos = self._scale_coordinates(x, y)
                        self.terrain_visual[
                            scaled_pos] = f"{ColorManager.TERRAIN_COLORS['difficult']}@{Style.RESET_ALL}"

    def place_terrain(self, position: tuple[int, int], terrain_type: int):
        """
        Places a terrain type at the warbringers coordinates.
        
        Args:
            position: Position (x, y) where to place the terrain
            terrain_type: Type of terrain to place
            
        Raises:
            ValueError: If the coordinates are outside the board boundaries
        """
        x, y = position
        if self.is_within_bounds(x, y):
            # Use the emulated matrix to maintain compatibility
            self.terrain[int(y)][int(x)] = terrain_type
        else:
            raise ValueError(f"Coordinates outside the board boundaries: ({x}, {y})")

    def place_building(self, center: tuple[int, int], width: int, height: int, angle: float):
        """
        Places a building on the board as a rectangular blocking terrain area  with an optional rotation.

        Args:
            center (tuple[int, int]): Center coordinates of the building (x, y).
            width (int): Width of the building.
            height (int): Height of the building.
            angle (float): Rotation angle in degrees.
        """
        center_x, center_y = center

        angle_rad = math.radians(angle)

        half_width = width / 2
        half_height = height / 2

        # Rectangle corners relative to the center
        points = [
            (-half_width, -half_height),
            (half_width, -half_height),
            (half_width, half_height),
            (-half_width, half_height)
        ]

        # Rotate points
        cos_angle = math.cos(angle_rad)
        sin_angle = math.sin(angle_rad)
        rotated_points = []

        for x, y in points:
            rotated_x = x * cos_angle - y * sin_angle
            rotated_y = x * sin_angle + y * cos_angle
            rotated_points.append((rotated_x, rotated_y))

        # Find bounds of the rotated rectangle
        min_x = min(point[0] for point in rotated_points)
        max_x = max(point[0] for point in rotated_points)
        min_y = min(point[1] for point in rotated_points)
        max_y = max(point[1] for point in rotated_points)

        # Check each point within the rectangle's bounding box
        for y in range(int(center_y + min_y), int(center_y + max_y) + 1):
            for x in range(int(center_x + min_x), int(center_x + max_x) + 1):
                rel_x = x - center_x
                rel_y = y - center_y

                # Check if the point is inside the rotated rectangle (ray casting algorithm)
                inside = False
                j = len(rotated_points) - 1
                for i in range(len(rotated_points)):
                    if ((rotated_points[i][1] > rel_y) != (rotated_points[j][1] > rel_y)) and \
                            (rel_x < rotated_points[i][0] + (rotated_points[j][0] - rotated_points[i][0]) *
                             (rel_y - rotated_points[i][1]) / (rotated_points[j][1] - rotated_points[i][1])):
                        inside = not inside
                    j = i

                if inside and self.is_within_bounds(x, y):
                    # Place blocking terrain
                    self.place_terrain((x, y), self.BLOCKING_TERRAIN)

                    # Update visualization
                    scaled_pos = self._scale_coordinates(x, y)
                    self.terrain_visual[scaled_pos] = f"{ColorManager.TERRAIN_COLORS['blocking']}#{Style.RESET_ALL}"

    def calculate_path(self, start: tuple[float, float], end: tuple[float, float]) -> list[int]:
        """
        Calculates the path between two points and returns a list of the terrain types along it.
        Works with warbringers coordinates (unscaled).
        
        Args:
            start: Starting position (x, y)
            end: Ending position (x, y)
            
        Returns:
            List of terrain types along the path
        """
        x1, y1 = start
        x2, y2 = end

        # Normalize coordinates
        x1 = Utils.round_to_nearest(x1)
        y1 = Utils.round_to_nearest(y1)
        x2 = Utils.round_to_nearest(x2)
        y2 = Utils.round_to_nearest(y2)

        terrain_path = []

        # Bresenham's algorithm for line rasterization
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        sx = 1 if x2 > x1 else -1
        sy = 1 if y2 > y1 else -1
        err = dx - dy

        x, y = int(x1), int(y1)

        while True:
            if not self.is_within_bounds(x, y):
                break

            # Register the terrain in the path
            terrain_type = self.get_terrain_at(x, y)
            terrain_path.append(terrain_type)

            # If we find blocking terrain and it's not the end point, stop the path
            if terrain_type == self.BLOCKING_TERRAIN and (x, y) != (int(x2), int(y2)):
                break

            if (x, y) == (int(x2), int(y2)):
                break

            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy

        return terrain_path

    def draw_path(self, start_pos: tuple, end_pos: tuple, marker: str = "x", color: int = 7):
        """
        Draws a straight line from start_pos to end_pos using Bresenham's algorithm.
        
        Args:
            start_pos: Starting position (x1, y1)
            end_pos: Ending position (x2, y2)
            marker: Marker to use for drawing the line
            color: Color of the marker
        """
        # Ensure positions are within bounds
        if not (self.is_within_bounds(start_pos[0], start_pos[1]) and
                self.is_within_bounds(end_pos[0], end_pos[1])):
            # If any position is out of bounds, don't draw the line
            return

        # Ensure coordinates are integers
        x1, y1 = Utils.round_to_nearest(start_pos[0]), Utils.round_to_nearest(start_pos[1])
        x2, y2 = Utils.round_to_nearest(end_pos[0]), Utils.round_to_nearest(end_pos[1])

        # Bresenham's algorithm implementation
        dx = abs(x2 - x1)
        dy = -abs(y2 - y1)
        sx = 1 if x1 < x2 else -1
        sy = 1 if y1 < y2 else -1
        err = dx + dy

        while True:
            # Check that coordinates are within bounds before scaling and drawing
            if self.is_within_bounds(x1, y1):
                scaled_pos = self._scale_coordinates(x1, y1)
                # Only draw if the scaled position is not already occupied
                if scaled_pos not in self.temp_visual:
                    self.place_marker((x1, y1), marker, color)

            # Exit when destination is reached
            if (x1, y1) == (x2, y2):
                break

            e2 = 2 * err
            if e2 > dy:
                if x1 == x2:
                    break
                err += dy
                x1 += sx
            if e2 < dx:
                if y1 == y2:
                    break
                err += dx
                y1 += sy

    def contains_blocking_terrain(self, terrain_path: list[int]) -> bool:
        """
        Determines if there is blocking terrain in the path.
        
        Args:
            terrain_path: List of terrain types in the path
            
        Returns:
            True if there is blocking terrain, False otherwise
        """
        return self.BLOCKING_TERRAIN in terrain_path

    def contains_difficult_terrain(self, terrain_path: list[int]) -> bool:
        """
        Determines if there is difficult terrain in the path.
        
        Args:
            terrain_path: List of terrain types in the path
            
        Returns:
            True if there is difficult terrain, False otherwise
        """
        return self.DIFFICULT_TERRAIN in terrain_path

    @staticmethod
    def load_from_json(file_path: str, renderer: BoardRenderer = None) -> "Board":
        """
        Loads a map from a JSON file and returns a Board instance.
        
        Args:
            file_path: Path to the JSON file
            renderer: Board renderer to use
            
        Returns:
            A new Board instance loaded from the file
        """
        with open(file_path, "r") as file:
            data = json.load(file)

        # Crear el tablero
        size = data["size"]
        board = Board(width=size["x"], height=size["y"], renderer=renderer)

        # Cargar las zonas de despliegue
        for deploy in data["deploy_zones"]:
            deploy_area = DeploymentArea(
                size=(deploy["size"]["x"], deploy["size"]["y"]),
                center=(deploy["center"]["x"], deploy["center"]["y"]),
                orientation=(deploy["orientation"]["x"], deploy["orientation"]["y"])
            )
            board.deployment_areas.append(deploy_area)

        # Cargar el terreno
        for item in data["terrain"]:
            if item["type"] == "building":
                params = item["params"]
                board.place_building(
                    center=(params["center"]["x"], params["center"]["y"]),
                    width=params["width"],
                    height=params["height"],
                    angle=params["angle"]
                )
            elif item["type"] == "forest":
                params = item["params"]
                board.place_forest(
                    center=(params["center"]["x"], params["center"]["y"]),
                    radius=params["radius"]
                )

        return board

    def display(self):
        """Draws the frame dynamically and displays the board."""
        if self.renderer:
            self.renderer.render_board(self)
        else:
            GameLogger.detail("No renderer available for board display.", LogCategory.SYSTEM)

    def display_terrain(self):
        """Shows only the board's terrain, without units or temporary elements."""
        if self.renderer:
            self.renderer.render_terrain(self)
        else:
            GameLogger.detail("No renderer available for terrain display.", LogCategory.SYSTEM)

    def clear_unit(self, unit: Unit):
        """
        Removes a unit from the board.
        
        Args:
            unit: Unit to remove
        """
        position = Board.normalize_position(unit.position)
        # Remove the position from the unit positions dictionary
        if position in self.unit_positions:
            # Filter the unit with the matching ID
            self.unit_positions[position] = [
                pos_unit for pos_unit in self.unit_positions[position]
                if pos_unit.id != unit.id
            ]

            # If no units remain at this position, remove the entry
            if len(self.unit_positions[position]) == 0:
                del self.unit_positions[position]
                # Also remove temporary visualization if it exists
                scaled_pos = self._scale_coordinates(*position)
                if scaled_pos in self.temp_visual:
                    del self.temp_visual[scaled_pos]

    def update_unit_position(self, unit: Unit, old_position: tuple[int, int]):
        """
        Updates a unit's position on the board.
        
        Args:
            unit: Unit to update
            old_position: Previous position of the unit
        """
        old_position = Board.normalize_position(old_position)
        new_position = Board.normalize_position(unit.position)
        old_scaled_pos = self._scale_coordinates(*old_position)

        # Remove the unit from its previous position
        if old_position in self.unit_positions and unit in self.unit_positions[old_position]:
            self.unit_positions[old_position].remove(unit)

            # Update the visualization of the previous position
            if not self.unit_positions[old_position]:
                del self.unit_positions[old_position]
                # Remove the visual marker if it exists
                if old_scaled_pos in self.temp_visual:
                    del self.temp_visual[old_scaled_pos]
            else:
                # If other units remain, update the marker
                self._update_unit_visualization(old_position)

        # Place the unit in its new position
        if new_position not in self.unit_positions:
            self.unit_positions[new_position] = []

        # Avoid duplicates
        if unit not in self.unit_positions[new_position]:
            self.unit_positions[new_position].append(unit)

        # Update the visualization of the new position
        self._update_unit_visualization(new_position)

    def clear_temp_visual(self):
        """Clears temporary visual elements but maintains unit position records."""
        # Clear the temporary visualization dictionary
        self.temp_visual = {}

        # Place all units back on the visual board
        for position, units in list(self.unit_positions.items()):
            if units:  # Check that the list is not empty
                self._update_unit_visualization(position)
            else:
                # If the list is empty, remove the entry
                del self.unit_positions[position]

    def refresh_unit_visualizations(self):
        """Updates all unit visualizations."""
        # Place all units back on the visual board
        for position, units in list(self.unit_positions.items()):
            if units:  # Check that the list is not empty
                self._update_unit_visualization(position)
            else:
                # If the list is empty, remove the entry
                del self.unit_positions[position]

    @staticmethod
    def normalize_position(position: tuple[float, float]) -> tuple[int, int]:
        """
        Normalizes a position to integer coordinates.
        
        Args:
            position: Position to normalize
            
        Returns:
            Tuple with normalized integer coordinates (x, y)
        """
        x = Utils.round_to_nearest(position[0])
        y = Utils.round_to_nearest(position[1])
        return x, y

    def get_terrain_at(self, x: int, y: int) -> int:
        """
        Returns the terrain type at a warbringers coordinate.
        
        Args:
            x: X coordinate
            y: Y coordinate
            
        Returns:
            Terrain type at position (x, y)
        """
        if self.is_within_bounds(x, y):
            # Use the emulated matrix to maintain compatibility
            return self.terrain[int(y)][int(x)]
        else:
            GameLogger.warning(f"Coordinates outside the board boundaries: ({x}, {y})", LogCategory.WARNING)
            return self.OPEN_TERRAIN

    def get_units_in_path(self, path: list[tuple[int, int]]) -> list[Unit]:
        """
        Returns a list of units that are in the specified path.
        
        Args:
            path: List of positions (x, y) that make up the path
            
        Returns:
            List of units in the path
        """
        units = []
        for position in path:
            if position in self.unit_positions:
                units.extend(self.unit_positions[position])
        return units

    def flip_deployment(self):
        """
        Performs a complete flip (horizontal and vertical) of the deployment areas.
        This method flips the deployment areas to simulate a completely inverted board,
        without affecting units or terrain.
        
        Returns:
            self: Returns the board instance to allow chaining
        """
        # Flip deployment areas
        for deploy_area in self.deployment_areas:
            # Invert horizontally (change x)
            x, y = deploy_area.center
            deploy_area.center = (self.width - x, y)

            # Invert the horizontal component of the orientation
            orient_x, orient_y = deploy_area.orientation
            deploy_area.orientation = (-orient_x if orient_x != 0 else orient_x, orient_y)

            # Invert vertically (change y)
            x, y = deploy_area.center
            deploy_area.center = (x, self.height - y)

            # Invert the vertical component of the orientation
            orient_x, orient_y = deploy_area.orientation
            deploy_area.orientation = (orient_x, -orient_y if orient_y != 0 else orient_y)

        return self

    def _inverse_scale_coordinates(self, x: int, y: int) -> tuple[float, float]:
        """
        Converts display coordinates to warbringers coordinates.
        This is the inverse operation to _scale_coordinates.
        
        Args:
            x: X coordinate in display space
            y: Y coordinate in display space
            
        Returns:
            Coordinates (x, y) in warbringers space
        """
        return x / self.scale[0], y / self.scale[1]

    def __copy__(self):
        """
        Implements an efficient copy of the board.
        
        Immutable elements are shared by reference, while
        mutable elements are copied or recreated empty.
        
        Returns:
            A new Board instance that shares references to immutable elements
        """
        board_copy = Board(width=self.width, height=self.height,
                           scale=self.scale, renderer=self.renderer)

        # Copy immutables by reference
        board_copy.terrain = self.terrain  # Terrain is immutable in the simulation
        board_copy.terrain_visual = self.terrain_visual  # Also immutable
        board_copy.deployment_areas = self.deployment_areas  # Deployment areas don't change

        # Mutable elements are replaced with empty structures
        board_copy.temp_visual = {}  # Reset temporary visualization
        board_copy.unit_positions = {}  # Each copy has its own units

        return board_copy

    def is_valid_position(self, position: tuple[int, int]) -> bool:
        """
        Checks if a position is valid for moving or placing a unit.
        A position is valid if:
        1. It is within the board boundaries
        2. It does not have blocking terrain
        
        Args:
            position: Coordinates (x, y) to check
            
        Returns:
            True if the position is valid, False otherwise
        """
        x, y = position
        # Check that it's within bounds
        if not self.is_within_bounds(x, y):
            return False

        # Check that there is no blocking terrain
        if self.get_terrain_at(x, y) == self.BLOCKING_TERRAIN:
            return False

        return True
