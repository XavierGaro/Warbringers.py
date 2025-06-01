from typing import override

from colorama import Style

from warbringers.core.board import Board
from warbringers.utils.game_logger import GameLogger, LogCategory
from warbringers.utils.utils import ColorManager
from warbringers.visualization.board_renderer import BoardRenderer


class BoardRendererAscii(BoardRenderer):
    """
    Implementation of BoardRenderer that uses ASCII characters to visualize the board in the console.

    This is the most basic and portable implementation, ideal for environments without a graphical interface
    or for simulations where full visualization is not necessary.

    Future alternatives could include:
   - BoardRendererPIL: Image generation using the PIL/Pillow library
   - BoardRendererPygame: Interactive visualization with Pygame
   - BoardRendererWeb: HTML/CSS generation for web interfaces
    """

    def get_terrain_symbol(self, terrain_type: int) -> str:
        """
        Returns the symbol corresponding to the terrain type.

        Args:
            terrain_type: Type of terrain (OPEN_TERRAIN, BLOCKING_TERRAIN, DIFFICULT_TERRAIN)

        Returns:
            A string character representing the terrain type
        """

        terrain_symbols = {
            Board.OPEN_TERRAIN: " ",  # Space for open terrain
            Board.BLOCKING_TERRAIN: "#",  # Hash for blocking terrain
            Board.DIFFICULT_TERRAIN: "@"  # At sign for difficult terrain
        }

        return terrain_symbols.get(terrain_type, "?")

    def get_terrain_color(self, terrain_type: int) -> str:
        """
        Returns the color corresponding to the terrain type.

        Args:
            terrain_type: Type of terrain (OPEN_TERRAIN, BLOCKING_TERRAIN, DIFFICULT_TERRAIN)

        Returns:
            A colorama style code for the terrain type
        """

        terrain_colors = {
            Board.OPEN_TERRAIN: Style.RESET_ALL,
            Board.BLOCKING_TERRAIN: ColorManager.TERRAIN_COLORS['blocking'],
            Board.DIFFICULT_TERRAIN: ColorManager.TERRAIN_COLORS['difficult']
        }

        return terrain_colors.get(terrain_type, Style.RESET_ALL)

    @override
    def render_board(self, board) -> None:
        """
        Renders the complete board in ASCII, including units and terrain.

        Args:
            board: Instance of the board to render

        Returns:
            None. Output is sent to the warbringers logger.
        """

        # Refresh units to ensure they are drawn on top
        board.refresh_unit_visualizations()

        # Build the display matrix from dictionaries
        visual_matrix = []
        for y in range(board.scaled_height):
            row = []
            for x in range(board.scaled_width):
                pos = (x, y)
                # Priority: temp visual > terrain visual > empty space
                if pos in board.temp_visual:
                    row.append(board.temp_visual[pos])
                elif pos in board.terrain_visual:
                    row.append(board.terrain_visual[pos])
                else:
                    row.append(board.DEFAULT_CELL)
            visual_matrix.append(row)

        # Build the board from the matrix
        top_border = "+" + "-" * board.scaled_width + "+"
        output_lines = [top_border]

        for y in range(board.scaled_height):
            row = "|"
            for x in range(board.scaled_width):
                row += visual_matrix[y][x]
            row += "|"
            output_lines.append(row)

        output_lines.append(top_border)

        # Show the basic legend
        legend = ColorManager.get_legend()

        # Add active teams information
        active_teams = set()
        for position, units in board.unit_positions.items():
            for unit in units:
                active_teams.add(unit.team)

        if active_teams:
            legend += " | Teams: "
            team_legends = []
            for team_id in sorted(active_teams):
                team_legends.append(f"{ColorManager.get_team_color(team_id)}■{Style.RESET_ALL} = {team_id}")
            legend += ", ".join(team_legends)

        # Join all lines
        board_output = "\n".join(output_lines)

        # Show the board and legend
        GameLogger.info(board_output, LogCategory.SYSTEM)
        GameLogger.info(legend, LogCategory.SYSTEM)

    @override
    def render_terrain(self, board, show_grid: bool = False) -> None:
        """
        Renders the board's terrain in ASCII.

        Args:
            board: Instance of the board to render
            show_grid: If True, shows a grid to facilitate visualization

        Returns:
            None. Output is sent to the warbringers logger.
        """

        output_lines = ["=== Board Terrain ==="]

        # Draw upper frame
        top_border = "+" + "-" * board.scaled_width + "+"
        output_lines.append(top_border)

        # Build display matrix for terrain
        for y in range(board.scaled_height):
            row = "|"
            for x in range(board.scaled_width):
                # Get corresponding warbringers coordinates
                game_x, game_y = board._inverse_scale_coordinates(x, y)

                # Get terrain type
                if board.is_within_bounds(game_x, game_y):
                    terrain_type = board.get_terrain_at(game_x, game_y)

                    # Get terrain symbol and color
                    symbol = self.get_terrain_symbol(terrain_type)
                    color = self.get_terrain_color(terrain_type)

                    # Show terrain
                    row += f"{color}{symbol}{Style.RESET_ALL}"
                else:
                    row += " "
            row += "|"
            output_lines.append(row)

        # Draw lower frame
        output_lines.append(top_border)

        # Show legend
        output_lines.append("Legend:")
        output_lines.append(f"  {Style.RESET_ALL} {Style.RESET_ALL} = Open terrain")
        output_lines.append(f"  {ColorManager.TERRAIN_COLORS['blocking']}#{Style.RESET_ALL} = Blocking terrain")
        output_lines.append(f"  {ColorManager.TERRAIN_COLORS['difficult']}@{Style.RESET_ALL} = Difficult terrain")
        output_lines.append("=======================")

        # Show result
        terrain_output = "\n".join(output_lines)
        GameLogger.info(terrain_output, LogCategory.SETUP)
