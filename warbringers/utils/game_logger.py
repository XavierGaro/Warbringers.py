import os
import re
from enum import Enum, auto

from colorama import Fore, Style

from warbringers.utils.utils import ColorManager


class LogLevel(Enum):
    """Available log levels"""
    SILENT = 0  # No output
    MINIMAL = 1  # Only critical information
    NORMAL = 2  # Standard warbringers information
    VERBOSE = 3  # Detailed information
    DEBUG = 4  # Debug information


class LogCategory(Enum):
    """Log categories for applying colors and filters"""
    SYSTEM = auto()  # System messages
    SETUP = auto()  # Game setup
    TURN = auto()  # Turn information
    ACTION = auto()  # Unit actions
    COMBAT = auto()  # Combat results
    MOVEMENT = auto()  # Movements
    RESULT = auto()  # Roll results
    WARNING = auto()  # Warnings
    ERROR = auto()  # Errors
    SCORE = auto()  # Score
    SUCCESS = auto()  # Successes/victories
    PERFORMANCE = auto()  # Processing times
    AI = auto()  # Agents

    ALL = auto()  # All categories


class Colors:
    """ANSI codes for terminal colors"""
    RESET = Style.RESET_ALL
    BLACK = Fore.BLACK
    RED = Fore.RED
    GREEN = Fore.GREEN
    YELLOW = Fore.YELLOW
    BLUE = Fore.BLUE
    MAGENTA = Fore.MAGENTA
    CYAN = Fore.CYAN
    WHITE = Fore.WHITE
    BRIGHT_BLACK = Fore.LIGHTBLACK_EX
    BRIGHT_RED = Fore.LIGHTRED_EX
    BRIGHT_GREEN = Fore.LIGHTGREEN_EX
    BRIGHT_YELLOW = Fore.LIGHTYELLOW_EX
    BRIGHT_BLUE = Fore.LIGHTBLUE_EX
    BRIGHT_MAGENTA = Fore.LIGHTMAGENTA_EX
    BRIGHT_CYAN = Fore.LIGHTCYAN_EX
    BRIGHT_WHITE = Fore.LIGHTWHITE_EX

    # Team colors (using the same IDs as ColorManager)
    TEAM_COLORS = {
        0: RED,
        1: BLUE,
        2: YELLOW,
        3: GREEN,
        4: MAGENTA,
        5: CYAN,
        6: WHITE,
        7: CYAN,
        8: BRIGHT_WHITE,
        9: BRIGHT_GREEN,
        10: BRIGHT_MAGENTA
    }


class GameLogger:
    """
    Centralized logging system. Handles message display, colors, and saving to file.
    """

    # Default configuration
    _log_level = LogLevel.NORMAL
    _log_file = None
    _timestamp_format = "%Y-%m-%d %H:%M:%S"
    _enabled = True  # To completely disable logs
    _log_category = LogCategory.ALL  # By default, all categories
    _silent_mode = False  # Silent mode for batch simulations
    _disabled = False  # Ignores entries and registration

    # Regular expression to remove ANSI codes
    _ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')

    # Category to color mapping
    _category_colors = {
        LogCategory.SYSTEM: Colors.CYAN,
        LogCategory.SETUP: Colors.BRIGHT_BLUE,
        LogCategory.TURN: Colors.BRIGHT_WHITE,
        LogCategory.ACTION: Colors.YELLOW,
        LogCategory.COMBAT: Colors.MAGENTA,
        LogCategory.MOVEMENT: Colors.GREEN,
        LogCategory.RESULT: Colors.BRIGHT_CYAN,
        LogCategory.WARNING: Colors.BRIGHT_YELLOW,
        LogCategory.ERROR: Colors.BRIGHT_RED,
        LogCategory.SUCCESS: Colors.BRIGHT_GREEN,
        LogCategory.PERFORMANCE: Colors.BRIGHT_MAGENTA,
    }

    @classmethod
    def is_silent(cls):
        """
        Checks if the logger is in silent mode.
        
        Returns:
            True if in silent mode, False otherwise
        """
        return cls._silent_mode

    @classmethod
    def set_log_level(cls, level: LogLevel):
        """
        Sets the global log level
        
        Args:
            level: Log level to set
        """
        cls._log_level = level
        # If level is SILENT, don't show messages but keep saving to file
        cls._enabled = level != LogLevel.SILENT

    @classmethod
    def get_log_level(cls) -> LogLevel:
        """
        Gets the current log level
        
        Returns:
            Current log level
        """
        return cls._log_level

    @classmethod
    def set_log_file(cls, filename: str):
        """
        Sets a file to save logs
        
        Args:
            filename: Path to the log file
        """
        try:

            if cls._log_file and not cls._log_file.closed:
                cls._log_file.close()

            log_dir = os.path.dirname(filename)
            if log_dir and not os.path.exists(log_dir):
                os.makedirs(log_dir)

            cls._log_file = open(filename, 'a', encoding='utf-8')
            cls.info(f"Starting log in file: {filename}", LogCategory.SYSTEM)
        except Exception as e:
            cls.error(f"Could not open log file: {str(e)}", LogCategory.ERROR)
            cls._log_file = None

    @classmethod
    def close_log_file(cls):
        """Closes the log file if it's open"""
        if cls._log_file and not cls._log_file.closed:
            cls._log_file.close()
            cls._log_file = None

    @classmethod
    def _strip_ansi_codes(cls, text):
        """
        Removes ANSI codes from a text
        
        Args:
            text: Text with possible ANSI codes
            
        Returns:
            Text without ANSI codes
        """
        return cls._ansi_escape.sub('', text)

    @classmethod
    def _log(cls, message, level: LogLevel = LogLevel.NORMAL, category: LogCategory = LogCategory.ALL, team_id=None):
        """
        Internal method for logging. Checks level and category before printing.
        
        Args:
            message: Message to log
            level: Importance level of the message
            category: Category to which the message belongs
            team_id: Team ID related to the message (for coloring)
        """

        # If disabled, neither show nor register anything
        if cls._disabled:
            return

        # Check if the level is sufficient to show the message
        if level.value > cls._log_level.value:
            return

        # Check if the category is enabled
        if cls._log_category != LogCategory.ALL and category != cls._log_category:
            return

        # Color the message according to category or team
        if team_id is not None:
            colored_message = ColorManager.colored_text(message, team_id)
        elif category in cls._category_colors:
            colored_message = cls._category_colors[category] + message + Colors.RESET
        else:
            colored_message = message

        # Get message without colors for the file (removing any ANSI code)
        plain_message = cls._strip_ansi_codes(message)

        # If we're not in silent mode, print to console
        if not cls._silent_mode:
            print(colored_message)

        # If there's an open log file, write the message without color formats
        if cls._log_file and not cls._log_file.closed:
            # Message category as prefix
            category_prefix = f"[{category.name}] " if category != LogCategory.ALL else ""

            # If it's a message associated with a team, add the team ID
            team_prefix = f"[Team {team_id}] " if team_id is not None else ""

            # Write the message to the file
            try:
                cls._log_file.write(f"{category_prefix}{team_prefix}{plain_message}\n")
                cls._log_file.flush()  # Force immediate write to avoid data loss
            except Exception as e:
                # If there's an error writing, try to show it on the console even if we're in silent mode
                print(f"ERROR writing to log file: {str(e)}")

    # Convenience methods for different types of messages

    @classmethod
    def info(cls, message: str, category: LogCategory = LogCategory.SYSTEM):
        """
        Log at NORMAL level
        
        Args:
            message: Message to log
            category: Category for the message
        """
        cls._log(message, LogLevel.NORMAL, category)

    @classmethod
    def detail(cls, message: str, category: LogCategory = LogCategory.SYSTEM):
        """
        Log at VERBOSE level
        
        Args:
            message: Message to log
            category: Category for the message
        """
        cls._log(message, LogLevel.VERBOSE, category)

    @classmethod
    def debug(cls, message: str, category: LogCategory = LogCategory.SYSTEM):
        """
        Log at DEBUG level
        
        Args:
            message: Message to log
            category: Category for the message
        """
        cls._log(message, LogLevel.DEBUG, category)

    @classmethod
    def warning(cls, message: str, category: LogCategory = LogCategory.WARNING):
        """
        Log a warning message
        
        Args:
            message: Warning message to log
            category: Category for the message
        """
        cls._log(message, LogLevel.MINIMAL, category)

    @classmethod
    def error(cls, message: str, category: LogCategory = LogCategory.ERROR):
        """
        Log an error message
        
        Args:
            message: Error message to log
            category: Category for the message
        """
        cls._log(message, LogLevel.MINIMAL, category)

    @classmethod
    def action(cls, message: str, team_id: int = None):
        """
        Log an action message
        
        Args:
            message: Action message to log
            team_id: ID of the team related to the action
        """
        # Before we log, check if the message ends with a period
        if message and not message.endswith(('.', '!', '?')):
            message += '.'

        cls._log(message, LogLevel.NORMAL, LogCategory.ACTION, team_id)

    @classmethod
    def combat(cls, message: str, team_id: int = None):
        """
        Log a combat message
        
        Args:
            message: Combat message to log
            team_id: ID of the team related to the combat
        """
        # Before we log, check if the message ends with a period
        if message and not message.endswith(('.', '!', '?')):
            message += '.'

        cls._log(message, LogLevel.NORMAL, LogCategory.COMBAT, team_id)

    @classmethod
    def movement(cls, message: str, team_id: int = None):
        """
        Log a movement message
        
        Args:
            message: Movement message to log
            team_id: ID of the team related to the movement
        """
        # Before we log, check if the message ends with a period
        if message and not message.endswith(('.', '!', '?')):
            message += '.'

        cls._log(message, LogLevel.NORMAL, LogCategory.MOVEMENT, team_id)

    @classmethod
    def result(cls, message: str, team_id: int = None):
        """
        Log a result message
        
        Args:
            message: Result message to log
            team_id: ID of the team related to the result
        """
        # Before we log, check if the message ends with a period
        if message and not message.endswith(('.', '!', '?')):
            message += '.'

        cls._log(message, LogLevel.NORMAL, LogCategory.RESULT, team_id)

    @classmethod
    def success(cls, message: str):
        """
        Log a success message
        
        Args:
            message: Success message to log
        """
        cls._log(message, LogLevel.NORMAL, LogCategory.SUCCESS)

    @classmethod
    def performance(cls, message: str, team_id: int = None):
        """
        Log a performance message
        
        Args:
            message: Performance message to log
            team_id: ID of the team related to the performance
        """
        if team_id is not None:
            message = f"Team {team_id}: {message}"

        cls._log(message, LogLevel.DEBUG, LogCategory.PERFORMANCE)

    @classmethod
    def turn(cls, turn_number: int):
        """
        Log a turn number
        
        Args:
            turn_number: Current turn number
        """
        separator = "=" * 20
        message = f"\n{separator} TURN {turn_number} {separator}"
        cls._log(message, LogLevel.MINIMAL, LogCategory.TURN)

    @classmethod
    def phase(cls, phase_name: str, team_id: int = None):
        """
        Log a warbringers phase
        
        Args:
            phase_name: Name of the phase
            team_id: ID of the team if it's specific to a team
        """
        separator = "-" * 10

        if team_id is not None:
            message = f"\n{separator} {phase_name} PHASE (Team {team_id}) {separator}"
        else:
            message = f"\n{separator} {phase_name} PHASE {separator}"

        cls._log(message, LogLevel.MINIMAL, LogCategory.TURN, team_id)

    @classmethod
    def set_silent_mode(cls, silent=True):
        """
        Sets the silent mode
        
        Args:
            silent: Whether to activate silent mode
        """
        cls._silent_mode = silent

        if silent:
            cls.debug("Logger set to silent mode", LogCategory.SYSTEM)
        else:
            cls.debug("Logger set to verbose mode", LogCategory.SYSTEM)

    @classmethod
    def disable(cls):
        """Disables the logger completely"""
        cls._disabled = True

    @classmethod
    def enable(cls):
        """Enables the logger"""
        cls._disabled = False


class StyleColors:
    """Standard colors for messages"""
    RED = Fore.RED
    BLUE = Fore.BLUE
    GREEN = Fore.GREEN
    YELLOW = Fore.YELLOW
    MAGENTA = Fore.MAGENTA
    CYAN = Fore.CYAN
    WHITE = Fore.WHITE
    BRIGHTRED = Fore.LIGHTRED_EX
    BRIGHTBLUE = Fore.LIGHTBLUE_EX
    BRIGHTGREEN = Fore.LIGHTGREEN_EX
    BRIGHTYELLOW = Fore.LIGHTYELLOW_EX
    BRIGHTMAGENTA = Fore.LIGHTMAGENTA_EX
    BRIGHTCYAN = Fore.LIGHTCYAN_EX
    BRIGHTWHITE = Fore.LIGHTWHITE_EX


# Global logger instance
game_logger = GameLogger()
