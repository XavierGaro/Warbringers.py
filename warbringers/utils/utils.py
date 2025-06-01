import math

from colorama import Fore, Style


class ColorManager:
    """Class for managing colors for teams and other visual elements."""

    # Dictionary of colors for teams
    TEAM_COLORS = {
        0: Fore.RED,
        1: Fore.BLUE,
        2: Fore.YELLOW,
        7: Fore.CYAN,
        8: Fore.LIGHTWHITE_EX,
        9: Fore.LIGHTGREEN_EX,
        10: Fore.LIGHTMAGENTA_EX
    }

    # Colors for terrain elements
    TERRAIN_COLORS = {
        'difficult': Fore.LIGHTGREEN_EX,
        'blocking': Fore.LIGHTWHITE_EX
    }

    # Symbols for movements and actions
    MOVEMENT_SYMBOLS = {
        'move': '·',
        'march': '»',
        'charge': '→',
        'shoot': '⚡'
    }

    @classmethod
    def get_team_color(cls, team_id: int) -> str:
        """
        Gets the color corresponding to a team.

        Args:
            team_id: Team ID

        Returns:
            ANSI color code
        """
        return cls.TEAM_COLORS.get(team_id, Fore.WHITE)

    @classmethod
    def colored_text(cls, text: str, team_id: int) -> str:
        """
        Returns text colored according to the team.

        Args:
            text: Text to color
            team_id: Team ID

        Returns:
            Colored text with reset at the end
        """
        color = cls.get_team_color(team_id)
        return f"{color}{text}{Style.RESET_ALL}"

    @classmethod
    def get_legend(cls) -> str:
        """
        Generates a legend with the symbols used on the board.
        
        Returns:
            Formatted text with the legend
        """
        legend = "LEGEND: "
        
        # Movement symbols (without melee)
        movement_symbols = {k: v for k, v in cls.MOVEMENT_SYMBOLS.items()}
        legend += "Movements: "
        legend += ", ".join([f"{symbol} = {name.capitalize()}" for name, symbol in movement_symbols.items()])
        
        # Terrain
        legend += " | Terrain: "
        legend += f"{cls.TERRAIN_COLORS['difficult']}@{Style.RESET_ALL} = Difficult, "
        legend += f"{cls.TERRAIN_COLORS['blocking']}#{Style.RESET_ALL} = Blocking, "
        legend += "' ' = Open"
        
        return legend


class Utils:
    """Class of utilities for common functions."""
    
    @staticmethod
    def round_to_nearest(n: float) -> int:
        """
        Rounds a number to the nearest integer, rounding up in case of .5
        
        Args:
            n: Number to round
            
        Returns:
            Rounded integer
        """
        return math.floor(n + 0.5)

    @staticmethod
    def calculate_distance(pos1: tuple[float, float], pos2: tuple[float, float]) -> float:
        """
        Calculates the Euclidean distance between two positions.
        
        Args:
            pos1: First position as (x, y)
            pos2: Second position as (x, y)
            
        Returns:
            Euclidean distance
        """
        dx = pos1[0] - pos2[0]
        dy = pos1[1] - pos2[1]
        return (dx * dx + dy * dy) ** 0.5

    @staticmethod
    def calculate_distance_sq(pos1: tuple[float, float], pos2: tuple[float, float]) -> float:
        """
        Calculates the squared Euclidean distance between two positions.
        
        Args:
            pos1: First position as (x, y)
            pos2: Second position as (x, y)
            
        Returns:
            Squared Euclidean distance
        """
        dx = pos1[0] - pos2[0]
        dy = pos1[1] - pos2[1]
        return dx * dx + dy * dy