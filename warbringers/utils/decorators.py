import functools
import time
from typing import Optional, Callable, Any, TypeVar

from warbringers.utils.game_logger import GameLogger, LogCategory
from warbringers.utils.game_stats import GameStats

# Type variable for the decorated function
F = TypeVar('F', bound=Callable[..., Any])

def time_simulation_step(operation_name: str) -> Callable[[F], F]:
    """
    Decorator to measure execution time of an agent instance method
    and record it using the agent's `stats_collector` instance.

    The agent instance is expected to have attributes:
    - `stats_collector`: An instance of GameStats (or None).
    - `team`: The team ID of the agent.

    Args:
        operation_name: Descriptive name of the operation ('copy', 'next', 'evaluate').
                       This name will be used as the 'phase' when recording time.

    Returns:
        A decorator function that wraps the original method with timing functionality.
    """
    # The operation_name argument MUST be provided ('copy', 'next', 'evaluate')
    if not isinstance(operation_name, str) or not operation_name:
        raise ValueError("time_simulation_step requires a non-empty 'operation_name' string argument.")

    def decorator(func: F) -> F:
        """
        The actual decorator function.
        
        Args:
            func: The function to be decorated
            
        Returns:
            The wrapped function with timing functionality
        """
        @functools.wraps(func) # Preserves metadata of the original function
        def wrapper(agent_instance, *args, **kwargs):
            """
            The wrapper function that adds timing functionality.
            
            Args:
                agent_instance: The agent instance (self)
                *args: Positional arguments to pass to the wrapped function
                **kwargs: Keyword arguments to pass to the wrapped function
                
            Returns:
                Whatever the wrapped function returns
            """
            # Get stats_collector and team_id from the agent instance 'self'
            # Use getattr with None as default to avoid AttributeError if they don't exist
            stats_collector: Optional[GameStats] = getattr(agent_instance, 'stats_collector', None)
            team_id = getattr(agent_instance, 'team', None)

            # Execute the original function WITHOUT measuring if:
            # - No stats_collector assigned, OR
            # - The assigned stats_collector is disabled, OR
            # - Could not get a team_id from the agent.
            if stats_collector is None or not stats_collector.is_enabled() or team_id is None:
                # Optional log if team_id is missing (may be useful for debugging)
                # if team_id is None and stats_collector is not None and stats_collector.is_enabled():
                #    GameLogger.debug(f"No team_id found in {agent_instance.__class__.__name__} for measuring '{operation_name}'", LogCategory.SYSTEM)
                return func(agent_instance, *args, **kwargs) # Execute original and return

            # --- Measurement Block ---
            # Use time.perf_counter() for greater precision in interval measurement.
            # TODO: apply the same treatment to other points where we measure time
            start_time = time.perf_counter()
            try:
                # Execute the original decorated function (e.g., _timed_copy_state, _timed_advance_state, _evaluate_state)
                result = func(agent_instance, *args, **kwargs)
            finally:
                # Make sure to measure time even if the function throws an exception
                end_time = time.perf_counter()
                elapsed_ms = (end_time - start_time) * 1000
            # --- End Measurement Block ---

            # Record the time using the INSTANCE method of stats_collector
            try:
                # Use operation_name directly as 'phase'
                stats_collector.record_simulation_time(team_id, operation_name, elapsed_ms)
            except AttributeError as e:
                 # Catch if stats_collector doesn't have the expected method (rare if the class is correct)
                 GameLogger.error(f"Attribute error recording time for '{operation_name}' in {agent_instance.__class__.__name__}: {e}", LogCategory.SYSTEM)
            except Exception as e:
                 # Catch other possible errors during recording
                 GameLogger.error(f"Unexpected error recording time for '{operation_name}' in {agent_instance.__class__.__name__}: {e}", LogCategory.SYSTEM)
                 # You might consider re-raising if this error is critical

            return result # Return the result of the original function
        return wrapper
    return decorator