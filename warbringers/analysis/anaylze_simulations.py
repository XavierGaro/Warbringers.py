import numpy as np

from warbringers.utils.game_logger import GameLogger, LogCategory


def analyze_simulations(stats_list):
    """
    Analyzes a set of simulation statistics and returns a summary.

    Args:
        stats_list: List of GameStats objects or dictionaries with stats

    Returns:
        dict: Summary of results (wins by team, draws, etc.)
    """
    if not stats_list:
        return {"error": "No statistics to analyze"}

    total_games = len(stats_list)
    wins = {}
    total_points = {}
    team_counts = {}
    min_points = {}
    max_points = {}
    all_scores = {}
    # For point differentials
    point_diffs = {}
    total_point_diff = {}
    avg_point_diff = {}
    min_point_diff = {}
    max_point_diff = {}
    std_point_diff = {}
    median_point_diff = {}

    # For processing time analysis
    simulation_times = {}  # {team_id: {'copy': [], 'next': [], 'evaluate'}}

    # For turn-by-turn processing time analysis
    aggregated_turn_times = {}  # {team_id: {turn: [time1, time2, ...], ...}, ...}
    max_turns_observed = 0

    # For turn-by-turn evaluations analysis by team
    aggregated_evaluations = {}  # {team_id: {turn: [count1, count2, ...], ...}, ...}

    draws = 0
    avg_turns = 0

    if len(stats_list) == 0:
        GameLogger.error("No statistics to analyze")
        return

    # For compatibility with both object and dictionary stats
    stats0 = stats_list[0]
    if isinstance(stats0, dict):
        teams = list(stats0['team_scores'].keys())
    else:
        teams = list(stats0.team_scores.keys())

    for team in teams:
        # Initialize counters for each team
        wins[team] = 0
        total_points[team] = 0
        team_counts[team] = 0
        min_points[team] = float('inf')
        max_points[team] = float('-inf')
        all_scores[team] = []
        # Initialize differentials
        point_diffs[team] = []
        total_point_diff[team] = 0
        min_point_diff[team] = float('-inf')
        max_point_diff[team] = float('-inf')

        # Initialize structure for processing times
        simulation_times[team] = {'copy': [], 'next': [], 'evaluate': []}

        # Initialize structure for agent times by turn
        aggregated_turn_times[team] = {}

        # Initialize structure for evaluations by turn
        aggregated_evaluations[team] = {}

    # To track winner of each specific warbringers
    winners = []  # List of winners by warbringers [winner_game1, winner_game2, ...]

    max_turn = 0

    for stats in stats_list:
        # Handle either GameStats objects or dictionaries
        if isinstance(stats, dict):
            st = stats
        else:
            st = {
                'winner_team': stats.winner_team,
                'is_draw': stats.is_draw,
                'team_scores': stats.team_scores,
                'game_turns': stats.game_turns,
                'simulation_times': stats.simulation_times,
                'agent_turn_times': getattr(stats, 'agent_turn_times', {}),
                'agent_evaluations': getattr(stats, 'agent_evaluations', {})
            }

        # Record winner of this warbringers
        winners.append(st['winner_team'])

        # Count wins and draws
        if st['is_draw']:
            draws += 1
        elif st['winner_team'] is not None:
            wins[st['winner_team']] = wins.get(st['winner_team'], 0) + 1

        # Sum turns to calculate average
        avg_turns += st['game_turns']
        max_turn = max(max_turn, st['game_turns'])
        max_turns_observed = max(max_turns_observed, st['game_turns'])

        # Sum scores for each team
        for team_id in teams:  # Ensure we process both teams
            score = st['team_scores'].get(team_id, 0)
            total_points[team_id] += score
            team_counts[team_id] += 1
            all_scores[team_id].append(score)

            # Update min and max
            if score < min_points[team_id]:
                min_points[team_id] = score
            if score > max_points[team_id]:
                max_points[team_id] = score

            # Calculate differential for this warbringers
            opponent_id = teams[0] if team_id == teams[1] else teams[1]
            opponent_score = st['team_scores'].get(opponent_id, 0)
            diff = score - opponent_score
            point_diffs[team_id].append(diff)
            total_point_diff[team_id] += diff

            # Update min and max of differential
            if diff < min_point_diff[team_id]:
                min_point_diff[team_id] = diff
            if diff > max_point_diff[team_id]:
                max_point_diff[team_id] = diff

            # Accumulate processing times
            if team_id in st['simulation_times']:
                for stage in ['copy', 'next', 'evaluate']:
                    if stage in st['simulation_times'][team_id]:
                        simulation_times[team_id][stage].extend(st['simulation_times'][team_id][stage])

            # Accumulate processing times by turn
            agent_turn_times = st.get('agent_turn_times', {})
            if team_id in agent_turn_times:
                for turn, times in agent_turn_times[team_id].items():
                    if turn not in aggregated_turn_times[team_id]:
                        aggregated_turn_times[team_id][turn] = []
                    aggregated_turn_times[team_id][turn].extend(times)

            # Accumulate evaluations by turn
            agent_evaluations = st.get('agent_evaluations', {})
            if team_id in agent_evaluations:
                for turn, count in agent_evaluations[team_id].items():
                    if turn not in aggregated_evaluations[team_id]:
                        aggregated_evaluations[team_id][turn] = []
                    aggregated_evaluations[team_id][turn].append(count)

    # Calculate average turns
    avg_turns = avg_turns / total_games if total_games > 0 else 0

    # Calculate average scores by team
    avg_points = {team_id: total_points[team_id] / team_counts[team_id]
                  for team_id in teams}  # Ensure we process both teams

    # Calculate average point differential by team
    avg_point_diff = {team_id: total_point_diff[team_id] / team_counts[team_id]
                      for team_id in teams}

    # Calculate median and standard deviation
    median_points = {}
    std_points = {}
    for team_id in teams:  # Ensure we process both teams
        median_points[team_id] = np.median(all_scores[team_id]) if all_scores[team_id] else 0
        std_points[team_id] = np.std(all_scores[team_id]) if all_scores[team_id] else 0

        # Calculate median and standard deviation for differentials
        median_point_diff[team_id] = np.median(point_diffs[team_id]) if point_diffs[team_id] else 0
        std_point_diff[team_id] = np.std(point_diffs[team_id]) if point_diffs[team_id] else 0

    # Calculate processing time statistics
    avg_simulation_times = {}
    for team_id in teams:
        avg_simulation_times[team_id] = {}
        for stage in ['copy', 'next', 'evaluate']:
            times = simulation_times[team_id][stage]
            avg_simulation_times[team_id][stage] = sum(times) / len(times) if times else 0

    # Calculate average times by turn
    avg_turn_times_by_team = {}
    std_turn_times_by_team = {}
    for team_id in teams:
        avg_turn_times_by_team[team_id] = {}
        std_turn_times_by_team[team_id] = {}
        for turn in range(max_turns_observed + 1):
            times = aggregated_turn_times[team_id].get(turn, [])
            avg_turn_times_by_team[team_id][turn] = np.mean(times) if times else 0
            std_turn_times_by_team[team_id][turn] = np.std(times) if len(times) > 1 else 0

    # Calculate average evaluations by turn
    avg_evaluations_by_team = {}
    std_evaluations_by_team = {}
    for team_id in teams:
        avg_evaluations_by_team[team_id] = {}
        std_evaluations_by_team[team_id] = {}
        for turn in range(max_turns_observed + 1):
            counts = aggregated_evaluations[team_id].get(turn, [])
            avg_evaluations_by_team[team_id][turn] = np.mean(counts) if counts else 0
            std_evaluations_by_team[team_id][turn] = np.std(counts) if len(counts) > 1 else 0

    # Convert team_ids to indices 0, 1 for easier use
    team_victories = [wins.get(team_id, 0) for team_id in teams]
    win_rates = [wins.get(team_id, 0) / total_games * 100 for team_id in teams]
    average_points = [avg_points.get(team_id, 0) for team_id in teams]
    points_std = [std_points.get(team_id, 0) for team_id in teams]
    median_points_list = [median_points.get(team_id, 0) for team_id in teams]
    min_points_list = [min_points.get(team_id, 0) for team_id in teams]
    max_points_list = [max_points.get(team_id, 0) for team_id in teams]
    total_points_list = [total_points.get(team_id, 0) for team_id in teams]

    # Convert differentials to lists by index
    average_point_diff = [avg_point_diff.get(team_id, 0) for team_id in teams]
    point_diff_std = [std_point_diff.get(team_id, 0) for team_id in teams]
    median_point_diff_list = [median_point_diff.get(team_id, 0) for team_id in teams]
    min_point_diff_list = [min_point_diff.get(team_id, 0) for team_id in teams]
    max_point_diff_list = [max_point_diff.get(team_id, 0) for team_id in teams]
    point_diffs_list = [point_diffs.get(team_id, []) for team_id in teams]

    # Convert winners to indices 0, 1 for compatibility
    converted_winners = []
    for winner in winners:
        if winner is None:
            converted_winners.append(None)
        else:
            try:
                index = teams.index(winner)
                converted_winners.append(index)
            except ValueError:
                converted_winners.append(None)

    # Convert all_scores to indices 0, 1
    all_scores_list = [all_scores.get(team_id, []) for team_id in teams]

    # Convert processing_times to indices 0, 1
    simulation_times_list = [simulation_times.get(team_id, {}) for team_id in teams]
    avg_simulation_times_list = [avg_simulation_times.get(team_id, {}) for team_id in teams]

    # Original dictionary
    original_result = {
        "total_games": total_games,
        "wins": wins,
        "draws": draws,
        "win_rate": {team: count / total_games for team, count in wins.items()},
        "draw_rate": draws * 100 / total_games if total_games > 0 else 0,
        "avg_turns": avg_turns,
        "avg_points": avg_points,
        "median_points": median_points,
        "std_points": std_points,
        "min_points": min_points,
        "max_points": max_points,
        "total_points": total_points,
        "team_counts": team_counts,
        "max_turn": max_turn,
        "all_scores": dict(all_scores),
        "winners": winners,
        "simulation_times": simulation_times,
        "avg_simulation_times": avg_simulation_times,
        # Add differentials
        "point_diffs": point_diffs,
        "avg_point_diff": avg_point_diff,
        "median_point_diff": median_point_diff,
        "std_point_diff": std_point_diff,
        "min_point_diff": min_point_diff,
        "max_point_diff": max_point_diff,
        # Add processing times by turn
        "avg_turn_times_by_team": avg_turn_times_by_team,
        "std_turn_times_by_team": std_turn_times_by_team,
        # Add evaluations by turn
        "avg_evaluations_by_team": avg_evaluations_by_team,
        "std_evaluations_by_team": std_evaluations_by_team
    }

    # Add versions with indices 0, 1 for compatibility
    original_result.update({
        "team_victories": team_victories,
        "win_rates": win_rates,
        "average_turns": avg_turns,
        "average_points": average_points,
        "points_std": points_std,
        "median_points": median_points_list,
        "min_points": min_points_list,
        "max_points": max_points_list,
        "total_points": total_points_list,
        "all_scores": all_scores_list,
        "winners": converted_winners,
        "simulation_times_list": simulation_times_list,
        "avg_simulation_times_list": avg_simulation_times_list,
        # Add indexed versions of differentials
        "average_point_diff": average_point_diff,
        "point_diff_std": point_diff_std,
        "median_point_diff": median_point_diff_list,
        "min_point_diff": min_point_diff_list,
        "max_point_diff": max_point_diff_list,
        "point_diffs": point_diffs_list
    })

    return original_result


def run_simulations(num_simulations, game_manager, verbose: bool, silent=True, log_dir=None, **kwargs):
    """
    Run multiple warbringers simulations using the specified warbringers manager and configuration options.

    This function orchestrates multiple simulation runs of a warbringers by utilizing a
    warbringers manager. It handles verbose logging, toggles warbringers board settings for
    balancing purposes, and collects statistics for each simulation. The function
    also ensures the warbringers environment is reset after each simulation and
    restores logging configurations after completion.

    Args:
        num_simulations: Total number of simulations to run
        game_manager: Instance of the warbringers manager responsible for controlling
            the warbringers flow during simulations
        verbose: Flag to enable or disable detailed progress output
        silent: Flag to enable or disable silent logging mode
        log_dir: Directory to save individual logs (None to not save logs)
        kwargs: Additional optional parameters that may be used for extended
            configuration

    Returns:
        List containing statistical results for all simulations
    """
    from pathlib import Path

    all_stats = []
    board_height = game_manager.board.height

    # Create log directory if it doesn't exist and was specified
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(exist_ok=True, parents=True)

    for i in range(num_simulations):
        if verbose and silent:
            GameLogger.info(f"Running simulation {i + 1}/{num_simulations}", LogCategory.SYSTEM)

        # Apply silent mode if requested
        if silent:
            GameLogger.set_silent_mode(True)

        # Set log file if a directory was specified
        if log_dir is not None:
            log_file = log_dir / f"simulation_{i + 1}.log"
            GameLogger.set_log_file(str(log_file))

        # Alternate board flipping to balance board asymmetry
        board_flipped = False
        if i % 2 == 1:  # For every second simulation, flip the board
            game_manager.switch_teams_deployment()
            board_flipped = True

        # Save flipped parameter in statistics object
        game_manager.board_flipped = board_flipped
        game_manager.board_height = board_height

        # Run the simulation
        game_manager.start_game()

        # Save current statistics
        if game_manager.stats_collector:
            stats_snapshot = game_manager.stats_collector.get_state()
            all_stats.append(stats_snapshot)
        else:
            raise Exception("No stats_collector assigned to game_manager")

        # Close log file if open
        if log_dir is not None:
            GameLogger.close_log_file()

        # Reset state for next simulation
        game_manager.reset()
        if game_manager.stats_collector:
            game_manager.stats_collector.reset()

        # Restore GameLogger to normal mode when finished
        if silent:
            GameLogger.set_silent_mode(False)

    GameLogger.debug("", LogCategory.SYSTEM)

    return all_stats
