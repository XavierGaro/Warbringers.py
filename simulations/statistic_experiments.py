# Warning! This module does not support experiment configs

import os
import sys
import time
from itertools import combinations_with_replacement
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick  # Added for percentage formatting
import numpy as np
import pandas as pd
import seaborn as sns

from warbringers.agents.rhea_agent_null import RHEAAgentNull
from warbringers.analysis.anaylze_simulations import run_simulations, analyze_simulations

# Set up project path
script_dir = Path(os.path.dirname(os.path.abspath(__file__)))
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

# Now we can import project modules
try:
    from config import DATA_DIR, EXPERIMENTS_DIR, OUTPUT_DIR
except ImportError:
    # Define default paths if config.py is not available
    print("Warning: config.py not found. Using default paths.")
    DATA_DIR = project_root / "data"
    if not DATA_DIR.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    OUTPUT_DIR = project_root / "out"
    if not OUTPUT_DIR.exists():
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Place experiments in out/experiments
    EXPERIMENTS_DIR = OUTPUT_DIR / "experiments"
    if not EXPERIMENTS_DIR.exists():
        EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)

# Import specific configurations for SFP agents
from warbringers.agents.ea_agent import EAConfig
from warbringers.agents.mcts_agent_base import MCTSConfig
from warbringers.agents.osla_agent import OSLAConfig
from warbringers.agents.osla_multi_agent import OSLAMultiConfig
from warbringers.agents.progressive_widening_mcts_agent import ProgressiveWideningMCTSConfig
from warbringers.agents.rhea_agent import RHEAConfig
from warbringers.agents.sampling_mcts_agent import SamplingMCTSConfig
# Import SFPAgent and SFPEvaluationConfig for type checking
from warbringers.agents.sfp_agent import SFPAgent, SFPEvaluationConfig
# Project imports
from warbringers.combat.deterministic_combat_manager import DeterministicCombatManager
from warbringers.core.forward_model import ForwardModel
from warbringers.utils.game_logger import GameLogger, LogLevel
from warbringers.core.game_manager import GameManager
from warbringers.utils.game_stats import GameStats
# Make game_stats functions available to avoid circular imports
from warbringers.core.player import Player


class ExperimentConfig:
    """Configuration for a battle simulation experiment."""

    def __init__(self,
                 # General experiment parameters
                 name=None,
                 num_simulations=10,
                 is_deterministic=False,
                 time_limit_ms=1000,
                 # Game configuration (required)
                 board=None,
                 army_list_1=None,
                 army_list_2=None,
                 # Agents to test (required)
                 agent_classes=None,
                 distinct_combinations=False,
                 verbose=False):
        """
        Initializes the experiment configuration.

        Args:
            name: Experiment name (default: timestamp)
            num_simulations: Number of simulations per agent combination
            is_deterministic: Whether to use deterministic combat engine
            time_limit_ms: Time limit in milliseconds for SFP agents (RHEA, EA, OSLA, MCTS...)
            board: Board instance (required)
            army_list_1: Army list for player 1 (required)
            army_list_2: Army list for player 2 (optional, if not provided army_list_1 is used)
            agent_classes: List of agent classes to test (required)
            distinct_combinations: If True, combinations of the same agent won't be used
            verbose: if True, prints the extra data for sombe functions

        Raises:
            ValueError: If required parameters are missing
        """
        # General parameters
        self.name = name
        self.num_simulations = num_simulations
        self.is_deterministic = is_deterministic
        self.distinct_combinations = distinct_combinations
        self.time_limit_ms = time_limit_ms

        # Validate and assign the board
        if board is None:
            raise ValueError("A Board instance must be provided")
        self.board = board

        # Validate and assign army lists
        if army_list_1 is None:
            raise ValueError("At least one army list must be provided (army_list_1)")
        self.army_list_1 = army_list_1

        # If army_list_2 is not provided, use the same as army_list_1
        self.army_list_2 = army_list_2 if army_list_2 is not None else ArmyManager.clone_army_list(army_list_1)

        # Validate and assign agents
        if agent_classes is None or len(agent_classes) == 0:
            raise ValueError("At least one agent class must be provided")
        self.agent_classes = agent_classes

        # Other pareameters
        self.verbose = verbose


def save_combination_results(results, p1, p2, output_dir, time_limit_ms=None):
    """
    Saves results and visualizations for an agent combination.

    Args:
        results: Simulation analysis results
        p1: Player 1
        p2: Player 2
        output_dir: Directory where to save the results
        time_limit_ms: Time limit in milliseconds used for the agents
    """
    # Save text summary
    with open(output_dir / "summary.txt", "w", encoding="utf-8") as f:
        f.write(f"Simulation Results ({p1.agent.__class__.__name__} vs {p2.agent.__class__.__name__}):\n")
        f.write(f"Total games: {results['total_games']}\n")
        f.write(f"Team 1 victories: {results['team_victories'][0]} ({p1.agent.__class__.__name__})\n")
        f.write(f"Team 2 victories: {results['team_victories'][1]} ({p2.agent.__class__.__name__})\n")
        f.write(f"Draws: {results['draws']}\n")
        f.write(f"Team 1 win rate: {results['win_rates'][0]:.2f}% ({p1.agent.__class__.__name__})\n")
        f.write(f"Team 2 win rate: {results['win_rates'][1]:.2f}% ({p2.agent.__class__.__name__})\n")
        f.write(f"Draw rate: {results['draw_rate']:.2f}%\n")
        f.write(f"Average turns: {results['average_turns']:.2f}\n\n")

        f.write("Victory Points:\n")
        f.write(
            f"Team 1 ({p1.agent.__class__.__name__}): {results['average_points'][0]:.2f} ± {results['points_std'][0]:.2f} points ")
        f.write(
            f"(median: {results['median_points'][0]:.2f}, min: {results['min_points'][0]}, max: {results['max_points'][0]}, total: {results['total_points'][0]})\n")
        f.write(
            f"Team 2 ({p2.agent.__class__.__name__}): {results['average_points'][1]:.2f} ± {results['points_std'][1]:.2f} points ")
        f.write(
            f"(median: {results['median_points'][1]:.2f}, min: {results['min_points'][1]}, max: {results['max_points'][1]}, total: {results['total_points'][1]})\n\n")

        # Add point differential information
        f.write("Point Differential (points - opponent points):\n")
        f.write(
            f"Team 1 ({p1.agent.__class__.__name__}): {results['average_point_diff'][0]:.2f} ± {results['point_diff_std'][0]:.2f} ")
        f.write(
            f"(median: {results['median_point_diff'][0]:.2f}, min: {results['min_point_diff'][0]}, max: {results['max_point_diff'][0]})\n")
        f.write(
            f"Team 2 ({p2.agent.__class__.__name__}): {results['average_point_diff'][1]:.2f} ± {results['point_diff_std'][1]:.2f} ")
        f.write(
            f"(median: {results['median_point_diff'][1]:.2f}, min: {results['min_point_diff'][1]}, max: {results['max_point_diff'][1]})\n\n")

        f.write("Efficiency (average points in winning games):\n")
        team1_wins = results['team_victories'][0]
        team2_wins = results['team_victories'][1]

        # Filter scores only for winning games
        team1_win_scores = [score for game_idx, score in enumerate(results['all_scores'][0])
                            if results['winners'][game_idx] == 0]
        team2_win_scores = [score for game_idx, score in enumerate(results['all_scores'][1])
                            if results['winners'][game_idx] == 1]

        if team1_wins > 0 and team1_win_scores:
            avg_points_per_win_team1 = sum(team1_win_scores) / len(team1_win_scores)
            f.write(f"Team 1 ({p1.agent.__class__.__name__}): {avg_points_per_win_team1:.2f} points per winning game\n")
        else:
            f.write(f"Team 1 ({p1.agent.__class__.__name__}): No victories\n")

        if team2_wins > 0 and team2_win_scores:
            avg_points_per_win_team2 = sum(team2_win_scores) / len(team2_win_scores)
            f.write(f"Team 2 ({p2.agent.__class__.__name__}): {avg_points_per_win_team2:.2f} points per winning game\n")
        else:
            f.write(f"Team 2 ({p2.agent.__class__.__name__}): No victories\n")
        
        # Add simulation time information if available
        if 'avg_simulation_times' in results and results['avg_simulation_times']:
            f.write("\nSimulation Times per call (milliseconds):\n")

            # For player 1
            if p1.team in results['avg_simulation_times']:
                f.write(f"Team 1 ({p1.agent.__class__.__name__}):\n")
                times = results['avg_simulation_times'][p1.team]

                # Get counts for each phase
                counts = {}
                if 'simulation_times' in results and p1.team in results['simulation_times']:
                    sim_times = results['simulation_times'][p1.team]
                    for phase in ['copy', 'next', 'simulate']:
                        counts[phase] = len(sim_times.get(phase, []))
                    # Total as average
                    counts['total'] = (counts.get('copy', 0) + counts.get('next', 0)) // 2

                for phase in ['copy', 'next', 'simulate']:
                    if phase in times:
                        count = counts.get(phase, 0)
                        f.write(f"  {phase.capitalize()}: {times[phase]:.2f} ms (average over {count} simulations)\n")

            # For player 2
            if p2.team in results['avg_simulation_times']:
                f.write(f"Team 2 ({p2.agent.__class__.__name__}):\n")
                times = results['avg_simulation_times'][p2.team]

                # Get counts for each phase
                counts = {}
                if 'simulation_times' in results and p2.team in results['simulation_times']:
                    sim_times = results['simulation_times'][p2.team]
                    for phase in ['copy', 'next', 'evaluate']:
                        counts[phase] = len(sim_times.get(phase, []))
                    # Total as average
                    counts['total'] = (counts.get('copy', 0) + counts.get('next', 0)) // 2

                for phase in ['copy', 'next', 'evaluate']:
                    if phase in times:
                        count = counts.get(phase, 0)
                        f.write(f"  {phase.capitalize()}: {times[phase]:.2f} ms (average over {count} simulations)\n")

    # Generate score distribution charts
    generate_victory_points_boxplot(results, p1, p2, output_dir, config)

    # Generate simulation time charts
    generate_simulation_times_chart(results, p1, p2, output_dir, config)

    # Generate turn processing time chart
    plot_avg_turn_times(results, p1, p2, output_dir, config)

    # Generate evaluations per turn chart
    plot_avg_evaluations(results, p1, p2, output_dir, config)


def generate_winrate_matrix(df, output_dir, config=None):
    """
    Generates a heatmap matrix with adjusted scores (WinRate + 0.5 * DrawRate) between agents.

    Args:
        df: DataFrame with comparison data
        output_dir: Directory where to save the matrix
        config: Optional configuration object containing time limit for SFP agents

    Returns:
        numpy.ndarray: Adjusted score matrix
    """
    # Create unique list of agents
    all_agents = sorted(list(set(df['Agent1'].tolist() + df['Agent2'].tolist())))

    # Initialize adjusted score matrix
    score_matrix = np.full((len(all_agents), len(all_agents)), np.nan)  # Initialize with NaN

    # Fill matrix
    for _, row in df.iterrows():
        i = all_agents.index(row['Agent1'])
        j = all_agents.index(row['Agent2'])
        if i != j:  # Different agent
            # Calculate adjusted score (win + 0.5 * draw)
            score_i_vs_j = row['Agent1_WinRate'] + 0.5 * row['DrawRate']
            score_j_vs_i = row['Agent2_WinRate'] + 0.5 * row['DrawRate']

            score_matrix[i][j] = score_i_vs_j
            score_matrix[j][i] = score_j_vs_i
        # Diagonal remains as NaN (no value)

    # Create a mask for NaN values
    mask = np.isnan(score_matrix)

    # Add time limit to title if available
    extra_info = f" (N={config.num_simulations}, {config.time_limit_ms} ms)" if config else ""

    # Visualize matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(score_matrix, annot=True, fmt=".1f",
                xticklabels=all_agents, yticklabels=all_agents,
                cmap="RdYlGn", vmin=0, vmax=100,
                linewidths=.5, linecolor='lightgray',
                cbar_kws={'label': 'Adjusted Score (Win% + 0.5 * Draw%)'},
                mask=mask)  # Use mask instead of na_color
    plt.title(f"Adjusted Score Matrix (Win% + 0.5 * Draw%){extra_info}")
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_dir / "adjusted_score_matrix.png")
    plt.close()


def generate_radar_chart(df, output_dir, all_results=None, config=None):
    """
    Generates a radar chart comparing all agents across various metrics.

    Args:
        df: DataFrame with comparison data
        output_dir: Directory where to save the chart
        all_results: Dictionary containing full results from analyze_simulations for all agent combinations
        config: ExperimentConfig object
    """
    # Extract unique agents
    all_agents = sorted(list(set(df['Agent1'].tolist() + df['Agent2'].tolist())))

    # 1. Define Metrics
    # (Display name, Key in results/df, Invert Normalization?)
    metrics_def = [
        ('Adj. Victory Rate', 'AdjustedScore', False),
        ('Average Point Diff', 'PointDiff', False),
        ('Average Evaluations', 'AvgEvals', False),
        ('Avg Turn Time (Log, Inverted)', 'AvgTime', True),
        # <-- Invert normalization so lower values (better) appear farther out
        ('Average Points', 'AvgPoints', False)
    ]

    # 2. Calculate Global Average Metrics by Agent
    agent_metrics_raw = {agent: {} for agent in all_agents}

    for agent in all_agents:
        # Adjusted Score (Win% + 0.5 * Draw%)
        agent1_rows = df[df['Agent1'] == agent]
        agent2_rows = df[df['Agent2'] == agent]
        adj_scores = []
        if not agent1_rows.empty:
            adj_scores.extend((agent1_rows['Agent1_WinRate'] + 0.5 * agent1_rows['DrawRate']).tolist())
        if not agent2_rows.empty:
            adj_scores.extend((agent2_rows['Agent2_WinRate'] + 0.5 * agent2_rows['DrawRate']).tolist())
        agent_metrics_raw[agent]['AdjustedScore'] = np.mean(adj_scores) if adj_scores else 0

        # Average Point Differential
        diffs = []
        if not agent1_rows.empty:
            diffs.extend(agent1_rows['Agent1_PointDiff'].tolist())
        if not agent2_rows.empty:
            diffs.extend(agent2_rows['Agent2_PointDiff'].tolist())
        agent_metrics_raw[agent]['PointDiff'] = np.mean(diffs) if diffs else 0

        # Average Points (new metric)
        points = []
        if not agent1_rows.empty:
            points.extend(agent1_rows['Agent1_AvgPoints'].tolist())
        if not agent2_rows.empty:
            points.extend(agent2_rows['Agent2_AvgPoints'].tolist())
        agent_metrics_raw[agent]['AvgPoints'] = np.mean(points) if points else 0

    # Process evaluation and time metrics from all_results
    if all_results:
        for agent in all_agents:
            all_evals = []
            all_times = []

            # Find the agent in each combination
            for combo_name, combo_results in all_results.items():
                agent_names_in_combo = combo_name.split('_vs_')
                if agent in agent_names_in_combo:
                    # Determine if agent was team 0 or team 1
                    agent_team_id = 0 if agent_names_in_combo[0] == agent else 1

                    # Extract global averages if they exist
                    if 'global_avg_evaluations' in combo_results and agent_team_id in combo_results[
                        'global_avg_evaluations']:
                        eval_val = combo_results['global_avg_evaluations'][agent_team_id]
                        if eval_val > 0:
                            all_evals.append(eval_val)

                    if 'global_avg_turn_time' in combo_results and agent_team_id in combo_results[
                        'global_avg_turn_time']:
                        time_val = combo_results['global_avg_turn_time'][agent_team_id]
                        if time_val > 0:
                            all_times.append(time_val)

                    # If no global averages, calculate them manually from turn data
                    elif 'avg_evaluations_by_team' in combo_results and agent_team_id in combo_results[
                        'avg_evaluations_by_team']:
                        turn_evals = combo_results['avg_evaluations_by_team'][agent_team_id]
                        if turn_evals:
                            avg_evals = np.mean([val for val in turn_evals.values() if val > 0])
                            if avg_evals > 0:
                                all_evals.append(avg_evals)

                    if 'avg_turn_times_by_team' in combo_results and agent_team_id in combo_results[
                        'avg_turn_times_by_team']:
                        turn_times = combo_results['avg_turn_times_by_team'][agent_team_id]
                        if turn_times:
                            avg_time = np.mean([val for val in turn_times.values() if val > 0])
                            if avg_time > 0:
                                all_times.append(avg_time)

            # Save global averages
            agent_metrics_raw[agent]['AvgEvals'] = np.mean(all_evals) if all_evals else 0
            agent_metrics_raw[agent]['AvgTime'] = np.mean(all_times) if all_times else 0

    # 3. Calculate Ranges (Min/Max) for Normalization
    if config and config.verbose:
        print(f"Radar chart data for {len(all_agents)} agents:")

    min_max_ranges = {}
    for metric_name, key, _ in metrics_def:
        # Exclude invalid or missing values
        all_vals = [agent_metrics_raw[agent][key] for agent in all_agents if key in agent_metrics_raw[agent]]

        if not all_vals:
            print(f"Warning: No values found for metric {metric_name}")
            min_max_ranges[key] = (0, 1)  # Default value
            continue

        # Special processing for time (logarithmic scale)
        if key == 'AvgTime':
            # Apply logarithm with small epsilon to avoid log(0)
            log_times = [np.log(t + 1e-9) for t in all_vals]
            min_val = min(log_times)
            max_val = max(log_times)
        elif key == 'AvgPoints':
            # For Average Points, use 0 as minimum
            min_val = 0
            max_val = max(all_vals)
        else:
            min_val = min(all_vals)
            max_val = max(all_vals)

            # For adjusted victory rate, use 0-100 as range
            if key == 'AdjustedScore':
                min_val = 0
                max_val = max(max_val, 100)  # Ensure range includes 100

        # Avoid division by zero if min_val == max_val
        if min_val == max_val:
            if min_val == 0:
                max_val = 1
            else:
                min_val = 0.9 * min_val
                max_val = 1.1 * max_val

        min_max_ranges[key] = (min_val, max_val)
        if config and config.verbose:
            print(f"  - Metric {metric_name}: Range [{min_val:.2f}, {max_val:.2f}]")

    # 4. Normalize Values
    agent_metrics_normalized = {agent: {} for agent in all_agents}

    for agent in all_agents:
        for metric_name, key, invert in metrics_def:
            # Get raw value or use 0 if missing
            value = agent_metrics_raw[agent].get(key, 0)
            min_val, max_val = min_max_ranges[key]

            # Special normalization for time (logarithmic scale)
            if key == 'AvgTime':
                log_value = np.log(value + 1e-9)  # Apply logarithm with small epsilon
                if max_val == min_val:
                    normalized = 0.5  # Neutral value if no range
                else:
                    normalized = (log_value - min_val) / (max_val - min_val)
                    # Invert so lower values (better) appear farther out
                    normalized = 1.0 - normalized
            else:
                # Normalize to [0,1] range
                if max_val == min_val:
                    normalized = 0.5  # Neutral value if no range
                else:
                    normalized = (value - min_val) / (max_val - min_val)

            # Ensure it's in [0,1] range
            normalized = max(0, min(normalized, 1))

            # Invert if metric requires (already done specifically for time)
            if invert and key != 'AvgTime':  # Don't invert time again
                normalized = 1.0 - normalized

            # Store normalized value
            agent_metrics_normalized[agent][key] = normalized

            # Print values for debug, # This message should be warbringers log debug
            if config and config.verbose:
                log_note = " (log)" if key == 'AvgTime' else ""
                print(f"  - Agent {agent}, Metric {key}: Raw={value:.2f}{log_note}, Normalized={normalized:.2f}")

    # Save data to CSV
    # Prepare data for CSV
    csv_data = []
    header = ["Agent"]

    # Add columns for each metric (raw and normalized)
    for metric_name, key, _ in metrics_def:
        header.extend([f"{key}_Raw", f"{key}_Normalized"])

    # Add data for each agent
    for agent in all_agents:
        row = [agent]
        for _, key, _ in metrics_def:
            # Raw value
            raw_value = agent_metrics_raw[agent].get(key, 0)
            # Normalized value
            norm_value = agent_metrics_normalized[agent].get(key, 0)
            row.extend([raw_value, norm_value])
        csv_data.append(row)

    # Save CSV
    csv_path = output_dir / "global_radar_metrics.csv"
    with open(csv_path, 'w', newline='') as f:
        writer = pd.DataFrame(csv_data, columns=header).to_csv(f, index=False)

    # 5. Plot Radar
    # Create figure
    fig = plt.figure(figsize=(12, 10))

    # Calculate angles for each metric
    metric_labels = [m[0] for m in metrics_def]
    angles = np.linspace(0, 2 * np.pi, len(metric_labels), endpoint=False).tolist()
    angles += angles[:1]  # Close the polygon

    # Create polar subplot
    ax = plt.subplot(111, polar=True)

    # Set the angles
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    # Set the labels for each metric
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels)

    # Set y limits and ticks (show as values from 0 to 1, not percentages)
    ax.set_ylim(0, 1)
    yticks = [0, 0.25, 0.5, 0.75, 1]
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{y:.1f}" for y in yticks])

    # Add gridlines
    ax.grid(True)

    # Use different colors for each agent
    colors = plt.cm.tab10(np.linspace(0, 1, len(all_agents)))

    # Plot each agent's radar
    for i, agent in enumerate(all_agents):
        # Convert to list for the plot
        values_to_plot = [agent_metrics_normalized[agent][key] for _, key, _ in metrics_def]
        # Add first value at the end to close the polygon
        values_to_plot.append(values_to_plot[0])

        ax.plot(angles, values_to_plot, 'o-', linewidth=2, color=colors[i], label=agent)
        ax.fill(angles, values_to_plot, color=colors[i], alpha=0.1)

    # Add the time limit and simulation count to the title if available
    extra_info = f" (N={config.num_simulations}, Time limit: {config.time_limit_ms} ms)" if config else ""

    # Add title and legend
    plt.title(f'Global Agent Performance Comparison{extra_info}', size=15)
    plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))

    # Save figure
    plt.tight_layout()
    plt.savefig(output_dir / "global_radar_comparison.png")
    plt.close()

    if config and config.verbose:
        print(f"Radar metrics data exported to: {csv_path}")


def generate_agent_charts(df, output_dir, config=None):
    """
    Generates three independent bar charts for the main metrics: 
    win/draw rates, average points, and point differential.
    Each chart includes error bars with standard deviation where appropriate.

    Args:
        df: DataFrame with comparison data
        output_dir: Directory where to save the charts
        config: Optional configuration object with time limit for SFP agents
    """
    # Extract unique agents
    all_agents = sorted(list(set(df['Agent1'].tolist() + df['Agent2'].tolist())))

    # Prepare data for the charts
    win_rates = []
    win_rates_std = []
    draw_rates = []  # Added for draw rates
    draw_rates_std = []  # Added for draw rate standard deviation
    avg_points = []
    avg_points_std = []
    point_diffs = []
    point_diffs_std = []

    for agent in all_agents:
        # Get rows where the agent appears
        agent1_rows = df[df['Agent1'] == agent]
        agent2_rows = df[df['Agent2'] == agent]

        # WIN RATE
        all_win_rates = []
        if not agent1_rows.empty:
            all_win_rates.extend(agent1_rows['Agent1_WinRate'].tolist())
        if not agent2_rows.empty:
            all_win_rates.extend(agent2_rows['Agent2_WinRate'].tolist())

        if all_win_rates:
            win_rate = sum(all_win_rates) / len(all_win_rates)
            win_rate_std = np.std(all_win_rates) if len(all_win_rates) > 1 else 0
        else:
            win_rate = 0
            win_rate_std = 0

        win_rates.append(win_rate)
        win_rates_std.append(win_rate_std)

        # DRAW RATE
        all_draw_rates = []
        if not agent1_rows.empty:
            all_draw_rates.extend(agent1_rows['DrawRate'].tolist())
        if not agent2_rows.empty:
            all_draw_rates.extend(agent2_rows['DrawRate'].tolist())

        if all_draw_rates:
            draw_rate = sum(all_draw_rates) / len(all_draw_rates)
            draw_rate_std = np.std(all_draw_rates) if len(all_draw_rates) > 1 else 0
        else:
            draw_rate = 0
            draw_rate_std = 0

        draw_rates.append(draw_rate)
        draw_rates_std.append(draw_rate_std)

        # AVERAGE POINTS
        all_points = []
        if not agent1_rows.empty:
            all_points.extend(agent1_rows['Agent1_AvgPoints'].tolist())
        if not agent2_rows.empty:
            all_points.extend(agent2_rows['Agent2_AvgPoints'].tolist())

        if all_points:
            avg_point = sum(all_points) / len(all_points)
            avg_point_std = np.std(all_points) if len(all_points) > 1 else 0
        else:
            avg_point = 0
            avg_point_std = 0

        avg_points.append(avg_point)
        avg_points_std.append(avg_point_std)

        # POINT DIFFERENTIAL
        all_diffs = []
        if not agent1_rows.empty:
            all_diffs.extend(agent1_rows['Agent1_PointDiff'].tolist())
        if not agent2_rows.empty:
            all_diffs.extend(agent2_rows['Agent2_PointDiff'].tolist())

        if all_diffs:
            avg_diff = sum(all_diffs) / len(all_diffs)
            std_diff = np.std(all_diffs) if len(all_diffs) > 1 else 0
        else:
            avg_diff = 0
            std_diff = 0

        point_diffs.append(avg_diff)
        point_diffs_std.append(std_diff)

    # Common configuration for all charts
    x = np.arange(len(all_agents))
    width = 0.35  # Width for grouped bars

    # Add time limit to title if available
    extra_info = f" (N={config.num_simulations}, Time limit: {config.time_limit_ms} ms)" if config else ""


    # Plot 1: Win & Draw Rates
    fig1, ax1 = plt.subplots(figsize=(12, 7))

    bars1 = ax1.bar(x - width / 2, win_rates, width, label='Win Rate', color='forestgreen')
    bars2 = ax1.bar(x + width / 2, draw_rates, width, label='Draw Rate', color='gold')

    ax1.set_ylabel('Rate (%)')
    ax1.set_ylim(0, 100)
    ax1.set_title(f'Win and Draw Rates by Agent{extra_info}')
    ax1.set_xticks(x)
    ax1.set_xticklabels(all_agents, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.7, axis='y')

    # Format Y axis as percentage
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter())

    # Add labels to bars
    ax1.bar_label(bars1, padding=3, fmt='%.1f%%')
    ax1.bar_label(bars2, padding=3, fmt='%.1f%%')
    plt.tight_layout()
    plt.savefig(output_dir / "win_draw_rate_chart.png")
    plt.close(fig1)

    # Plot 2: Average Points
    fig2, ax2 = plt.subplots(figsize=(12, 7))
    bars2 = ax2.bar(x, avg_points, width * 1.5, yerr=avg_points_std, capsize=5, color='indianred', alpha=0.7)
    ax2.set_ylabel('Average Points')
    ax2.set_title(f'Average Points by Agent{extra_info}')
    ax2.bar_label(bars2, padding=3, fmt='%.1f')
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.set_xlabel('Agents')
    ax2.set_xticks(x)
    ax2.set_xticklabels(all_agents, rotation=45, ha='right')

    # Add labels for standard deviation
    for i, (avg_point, std) in enumerate(zip(avg_points, avg_points_std)):
        if std > 0:
            ax2.annotate(f'σ = {std:.1f}',
                         xy=(i, max(0, avg_point - std - 15)),
                         ha='center',
                         va='top',
                         fontsize=9)

    plt.tight_layout()
    plt.savefig(output_dir / "average_points_chart.png")
    plt.close(fig2)

    # Plot 3: Point Differential
    fig3, ax3 = plt.subplots(figsize=(12, 7))

    # Stronger colors depending on whether the differential is positive or negative
    diff_colors = ['forestgreen' if diff >= 0 else 'firebrick' for diff in point_diffs]

    # Create bars WITH error bars
    bars3 = ax3.bar(x, point_diffs, width * 1.5, yerr=point_diffs_std, capsize=5, color=diff_colors, alpha=0.7)

    ax3.set_ylabel('Point Differential')
    ax3.set_title(f'Point Differential by Agent{extra_info}')  # Assuming extra_info exists or is time_info
    # We are not using bar_label
    ax3.grid(True, linestyle='--', alpha=0.7)
    ax3.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax3.set_xlabel('Agents')
    ax3.set_xticks(x)
    ax3.set_xticklabels(all_agents, rotation=45, ha='right')

    # Single label with background
    for i, (diff, std) in enumerate(zip(point_diffs, point_diffs_std)):
        # Format the label text
        label_text = f"{diff:.1f}"
        if std > 0:  # Add sigma only if relevant
            label_text += f"\nσ = {std:.1f}"  # New line for sigma

        # Determine Y base position and vertical alignment
        # Place the label slightly above/below the end of the error bar
        padding = 20  # Space between error bar and label
        if diff >= 0:
            y_pos_text = diff + std + padding
            va = 'bottom'
        else:
            y_pos_text = diff - std - padding
            va = 'top'

        # Annotate with a single label and bbox
        ax3.annotate(label_text,
                     xy=(i, diff),  # Point the annotation refers to (the bar)
                     xytext=(i, y_pos_text),  # Position of the text
                     ha='center',
                     va=va,
                     fontsize=9,
                     color=diff_colors[i],  # Main text color
                     # Define the bounding box
                     bbox=dict(boxstyle="round,pad=0.3",  # 'round' style with padding
                               fc="white",  # Background color (facecolor) white
                               ec="gray",  # Border color (edgecolor) gray
                               alpha=0.8  # Background transparency
                               )
                     )

    # Adjust Y-axis limits (may require manual padding adjustment)
    y_min, y_max = ax3.get_ylim()
    label_space_needed = 40  # Slightly increased to fit the bbox and two lines
    new_y_min = min(y_min, min(point_diffs) - max(point_diffs_std) - label_space_needed)
    new_y_max = max(y_max, max(point_diffs) + max(point_diffs_std) + label_space_needed)

    # Ensure zero is always visible if the range crosses it
    if new_y_min < 0 < new_y_max:
        pass  # Range already includes zero
    elif new_y_max < 0:
        new_y_max = min(new_y_max, 10)  # Add a bit of positive space
    elif new_y_min > 0:
        new_y_min = max(new_y_min, -10)  # Add a bit of negative space

    ax3.set_ylim(new_y_min, new_y_max)

    plt.tight_layout()
    plt.savefig(output_dir / "point_differential_chart.png")
    plt.close(fig3)


def generate_global_turn_times_chart(all_results, output_dir, config=None):
    """
    Generates a global chart comparing average turn processing times across all agents.
    This aggregate view shows how each agent's processing time varies by turn number
    across all matchups.

    Args:
        all_results: Dictionary of all simulation results (agent1_vs_agent2 -> results)
        output_dir: Directory where to save the chart
        config: Configuration object with time limit for agents
    """
    # Extract all agent names from the results
    all_agents = set()
    for combo_name in all_results.keys():
        agent_names = combo_name.split('_vs_')
        all_agents.update(agent_names)
    all_agents = sorted(list(all_agents))

    # Collect turn time data for each agent
    agent_turn_times = {agent: {} for agent in all_agents}  # {agent: {turn: [times]}}
    max_turn_observed = 0

    # Process each matchup
    for combo_name, results in all_results.items():
        agent_names = combo_name.split('_vs_')

        # Skip if this isn't a valid matchup (should have exactly 2 agent names)
        if len(agent_names) != 2:
            continue

        avg_times = results.get("avg_turn_times_by_team", {})
        if not avg_times:
            continue

        # Get number of simulations for this matchup
        num_sims = results.get("total_games", 0)

        # Map team_id to agent name using the combo_name
        # Team 0 is the first agent in combo_name, Team 1 is the second
        team_to_agent = {
            0: agent_names[0],
            1: agent_names[1]
        }

        # Update max turn
        for team_id, turns_data in avg_times.items():
            if turns_data:
                max_turn_observed = max(max_turn_observed, max(turns_data.keys()))

        # Collect data for each team/agent
        for team_id, turns_data in avg_times.items():
            agent = team_to_agent.get(team_id)
            if not agent:
                continue

            # Add to agent's turn time data
            for turn, avg_time in turns_data.items():
                if turn not in agent_turn_times[agent]:
                    agent_turn_times[agent][turn] = []
                # Add this average time, weighted by the number of simulations
                agent_turn_times[agent][turn].extend([avg_time] * num_sims)

    # Calculate global averages for each agent by turn
    global_avg_turn_times = {}
    global_std_turn_times = {}

    for agent, turns_data in agent_turn_times.items():
        global_avg_turn_times[agent] = {}
        global_std_turn_times[agent] = {}

        for turn in range(max_turn_observed + 1):
            times = turns_data.get(turn, [])
            global_avg_turn_times[agent][turn] = np.mean(times) if times else 0
            global_std_turn_times[agent][turn] = np.std(times) if len(times) > 1 else 0

    # Create the plot
    plt.figure(figsize=(14, 8))

    # Generate turn range
    turn_range = list(range(max_turn_observed))

    # Use distinct colors for each agent
    colors = plt.cm.tab10(np.linspace(0, 1, len(all_agents)))

    # Plot each agent's data
    for i, agent in enumerate(all_agents):
        avg_times = [global_avg_turn_times[agent].get(t, 0) for t in turn_range]
        stds = [global_std_turn_times[agent].get(t, 0) for t in turn_range]

        # Plot the line with markers
        plt.plot(turn_range, avg_times, marker='o', linestyle='-', label=agent, color=colors[i])

        # Add error bands (optional)
        plt.fill_between(turn_range,
                         np.array(avg_times) - np.array(stds),
                         np.array(avg_times) + np.array(stds),
                         alpha=0.1, color=colors[i])

    # Get display info for titles
    extra_info = f" (N={config.num_simulations}, Time limit: {config.time_limit_ms} ms)" if config else ""

    # Finish configuring the plot
    plt.xlabel("Turn Number")
    plt.ylabel("Average Processing Time (ms)")
    plt.title(f"Global Agent Turn Processing Time Comparison{extra_info}")
    if turn_range:  # Avoid error if empty
        # Set tick LABELS to show Turn 1, 2, 3,...
        plt.xticks(turn_range)
        tick_labels = [str(t + 1) for t in turn_range]
        plt.gca().set_xticklabels(tick_labels)  # gca() gets current axes

    plt.grid(True, linestyle='--', alpha=0.6)
    plt.ylim(bottom=0)

    # Add legend with more space
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)

    # Save with tight layout to ensure everything fits
    plt.tight_layout()
    plt.savefig(output_dir / "global_turn_processing_times.png", bbox_inches='tight')
    plt.close()


def generate_global_evaluations_chart(all_results, output_dir, config=None):
    """
    Generates a global chart comparing average evaluation counts across all agents.
    This aggregate view shows how each agent's evaluation count varies by turn number
    across all matchups.

    Args:
        all_results: Dictionary of all simulation results (agent1_vs_agent2 -> results)
        output_dir: Directory where to save the chart
        config: Configuration object with time limit for agents
    """
    # Extract all agent names from the results
    all_agents = set()
    for combo_name in all_results.keys():
        agent_names = combo_name.split('_vs_')
        all_agents.update(agent_names)
    all_agents = sorted(list(all_agents))

    # Collect evaluation data for each agent
    agent_evaluations = {agent: {} for agent in all_agents}  # {agent: {turn: [counts]}}
    max_turn_observed = 0

    # Process each matchup
    for combo_name, results in all_results.items():
        agent_names = combo_name.split('_vs_')

        # Skip if this isn't a valid matchup (should have exactly 2 agent names)
        if len(agent_names) != 2:
            continue

        avg_evals = results.get("avg_evaluations_by_team", {})
        if not avg_evals:
            continue

        # Get number of simulations for this matchup
        num_sims = results.get("total_games", 0)

        # Map team_id to agent name using the combo_name
        # Team 0 is the first agent in combo_name, Team 1 is the second
        team_to_agent = {
            0: agent_names[0],
            1: agent_names[1]
        }

        # Update max turn
        for team_id, turns_data in avg_evals.items():
            if turns_data:
                max_turn_observed = max(max_turn_observed, max(turns_data.keys()))

        # Collect data for each team/agent
        for team_id, turns_data in avg_evals.items():
            agent = team_to_agent.get(team_id)
            if not agent:
                continue

            # Add to agent's evaluation data
            for turn, avg_count in turns_data.items():
                if turn not in agent_evaluations[agent]:
                    agent_evaluations[agent][turn] = []
                # Add this average count, weighted by the number of simulations
                agent_evaluations[agent][turn].extend([avg_count] * num_sims)

    # Calculate global averages for each agent by turn
    global_avg_evaluations = {}
    global_std_evaluations = {}

    for agent, turns_data in agent_evaluations.items():
        global_avg_evaluations[agent] = {}
        global_std_evaluations[agent] = {}

        for turn in range(max_turn_observed + 1):
            counts = turns_data.get(turn, [])
            global_avg_evaluations[agent][turn] = np.mean(counts) if counts else 0
            global_std_evaluations[agent][turn] = np.std(counts) if len(counts) > 1 else 0

    # Check if we need log scale (if there's a large difference in values)
    max_eval = 0
    min_eval = float('inf')
    for agent in all_agents:
        for turn, avg_count in global_avg_evaluations[agent].items():
            if avg_count > 0:  # Ignore zero values for min calculation
                min_eval = min(min_eval, avg_count)
            max_eval = max(max_eval, avg_count)

    use_log_scale = max_eval / max(min_eval, 1) > 100  # Use log scale if range is more than 100x

    # Create the plot
    plt.figure(figsize=(14, 8))

    # Generate turn range
    turn_range = list(range(max_turn_observed))

    # Use distinct colors for each agent
    colors = plt.cm.tab10(np.linspace(0, 1, len(all_agents)))

    # Plot each agent's data
    for i, agent in enumerate(all_agents):
        avg_counts = [global_avg_evaluations[agent].get(t, 0) for t in turn_range]
        stds = [global_std_evaluations[agent].get(t, 0) for t in turn_range]

        # Plot the line with markers
        plt.plot(turn_range, avg_counts, marker='o', linestyle='-', label=agent, color=colors[i])

        # Add error bands (optional), with a low number of simulations we don't show them
        # because there's not enough variation to be useful
        if (config.num_simulations >= 10) and use_log_scale:
            plt.fill_between(turn_range,
                             np.array(avg_counts) - np.array(stds),
                             np.array(avg_counts) + np.array(stds),
                             alpha=0.1, color=colors[i])

    # Get display info for titles
    extra_info = f" (N={config.num_simulations}, Time limit: {config.time_limit_ms} ms)" if config else ""

    # Finish configuring the plot
    plt.xlabel("Turn Number")
    plt.ylabel("Average Evaluation Count")
    plt.title(f"Global Agent Evaluation Count Comparison{extra_info}")
    plt.grid(True, linestyle='--', alpha=0.6)

    # Set tick LABELS to show Turn 1, 2, 3,...
    plt.xticks(turn_range)
    tick_labels = [str(t + 1) for t in turn_range]
    plt.gca().set_xticklabels(tick_labels)  # gca() gets current axes

    # Use log scale if values have large range
    if use_log_scale:
        plt.yscale('log')
        plt.ylim(bottom=1)  # Start at 1 for log scale
    else:
        plt.ylim(bottom=0)

    # Add legend with more space
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)

    # Save with tight layout to ensure everything fits
    plt.tight_layout()
    plt.savefig(output_dir / "global_agent_evaluations.png", bbox_inches='tight')
    plt.close()

    # Export evaluation data to CSV
    # Prepare CSV data with columns: Agent, T1Value, T1Std, T2Value, T2Std, ...
    csv_data = []
    header = ["Agent"]

    # Add column headers for each turn
    for t in range(max_turn_observed):
        turn_display = t + 1  # Turn number for display (1-indexed)
        header.extend([f"T{turn_display}Value", f"T{turn_display}Std"])

    # Add data rows for each agent
    for agent in all_agents:
        row = [agent]  # Start with agent name
        for t in range(max_turn_observed):
            avg_value = global_avg_evaluations[agent].get(t, 0)
            std_value = global_std_evaluations[agent].get(t, 0)
            row.extend([avg_value, std_value])
        csv_data.append(row)

    # Save to CSV
    csv_path = output_dir / "global_agent_evaluations.csv"
    with open(csv_path, 'w', newline='') as f:
        writer = pd.DataFrame(csv_data, columns=header).to_csv(f, index=False)


def get_config_class_for_agent(agent_class):
    """
    Attempts to automatically detect the appropriate configuration class for an SFP agent.
    This function uses naming conventions to find the correct configuration.

    Args:
        agent_class: Agent class to find a configuration for
        
    Returns:
        tuple: (config_object, config_name) or (None, None) if not found
    """
    # If not an SFP agent, no specific configuration needed
    if not issubclass(agent_class, SFPAgent):
        return None, None

    agent_name = agent_class.__name__
    module = agent_class.__module__

    # List of possible configuration class names based on common conventions
    possible_config_names = [
        f"{agent_name}Config",  # Example: RHEAAgent -> RHEAConfig
        f"{agent_name.replace('Agent', '')}Config",  # Example: OSLAAgent -> OSLAConfig
    ]

    # Try to import each possible configuration class
    for config_name in possible_config_names:
        try:
            # Try to get the module where the agent class is defined
            import importlib
            module_obj = importlib.import_module(module)

            # Check if the configuration class exists in the same module
            if hasattr(module_obj, config_name):
                config_class = getattr(module_obj, config_name)
                return config_class(), config_name
        except (ImportError, AttributeError):
            continue

    # If we reached here, no specific configuration was found
    return None, None


def create_agent_with_time_limit(agent_class, time_limit, deterministic):
    """
    Creates an agent with the appropriate time limit based on its type.
    
    Args:
        agent_class: Agent class to create
        time_limit: Time limit in milliseconds
        deterministic: Whether to use deterministic mode
        
    Returns:
        Configured agent instance
    """
    if not issubclass(agent_class, SFPAgent):
        print(f"  - Creating {agent_class.__name__} (not an SFP agent, no time limit required)")
        return agent_class()

    # Create a base SFP configuration with the time limit
    eval_config = SFPEvaluationConfig(time_limit_ms=time_limit)

    # Try to automatically detect the appropriate configuration
    auto_config, auto_config_name = get_config_class_for_agent(agent_class)

    if auto_config is not None:
        # If a configuration was found automatically, use it
        agent_config = auto_config
        config_name = auto_config_name
        agent_config.evaluation_config = eval_config
        # This message should be verbose log
        print(
            f"  - Configuring {agent_class.__name__} with {config_name} (auto-detected) and time limit of {time_limit}ms")
        return agent_class(deterministic=deterministic, config=agent_config)

    # If automatic detection fails, use known specific cases
    # (maintain for backward compatibility)
    agent_config = None
    config_name = "unknown"

    # Create specific configuration based on agent type
    if agent_class.__name__ == "RHEAAgent" or agent_class.__name__ == "RHEAAgentNull":
        agent_config = RHEAConfig()
        config_name = "RHEAConfig"
    elif agent_class.__name__ == "EAAgent":
        agent_config = EAConfig()
        config_name = "EAConfig"
    elif agent_class.__name__ == "OSLAAgent" or agent_class.__name__ == "OSLAAnytimeAgent":
        agent_config = OSLAConfig()
        config_name = "OSLAConfig"
    elif agent_class.__name__ == "OSLAMultiAgent":
        agent_config = OSLAMultiConfig()
        config_name = "OSLAMultiConfig"
    elif agent_class.__name__ == "SamplingMCTSAgent":
        agent_config = SamplingMCTSConfig()
        config_name = "SamplingMCTSConfig"
    elif agent_class.__name__ == "ProgressiveWideningMCTSAgent":
        agent_config = ProgressiveWideningMCTSConfig()
        config_name = "ProgressiveWideningMCTSConfig"
    elif "MCTSAgent" in agent_class.__name__:
        # Generic configuration for other MCTS agents
        agent_config = MCTSConfig()
        config_name = "MCTSConfig"

    # If we found a specific configuration, apply time limit
    if agent_config is not None:
        agent_config.evaluation_config = eval_config
        print(f"  - Configuring {agent_class.__name__} with {config_name} and time limit of {time_limit}ms")
        return agent_class(deterministic=deterministic, config=agent_config)
    else:
        # For other generic SFPAgents, use SFPEvaluationConfig directly
        print(
            f"  - Configuring {agent_class.__name__} with basic SFPEvaluationConfig and time limit of {time_limit}ms")
        return agent_class(deterministic=deterministic, config=eval_config)


def run_simulation_battery(config):
    """
    Runs a battery of simulations with all possible agent combinations.

    Args:
        config: ExperimentConfig instance with experiment configuration

    Returns:
        tuple: (all_results, experiment_dir) - Results and directory where they were saved
    """
    # Create experiment folder
    timestamp = int(time.time())
    experiment_name = config.name or f"{timestamp}"
    experiment_dir = EXPERIMENTS_DIR / experiment_name
    experiment_dir.mkdir(exist_ok=True)

    # Initialize results structure
    all_results = {}
    comparison_data = []

    # Get references to experiment resources
    board = config.board
    army_list_1 = config.army_list_1
    army_list_2 = config.army_list_2

    # Process all agent combinations
    for agent1_class, agent2_class in combinations_with_replacement(config.agent_classes, 2):
        if config.distinct_combinations and agent1_class == agent2_class:
            continue

        # Names for reports and folders
        agent1_name = agent1_class.__name__
        agent2_name = agent2_class.__name__
        combo_name = f"{agent1_name}_vs_{agent2_name}"

        # Create directory for this combination
        combo_dir = experiment_dir / combo_name
        combo_dir.mkdir(exist_ok=True)

        # Create directory for logs
        logs_dir = combo_dir / "logs"
        logs_dir.mkdir(exist_ok=True)

        # Create directory for boxplots
        boxplots_dir = combo_dir
        boxplots_dir.mkdir(exist_ok=True)

        # Create agents with appropriate configuration based on type
        print("Creating agents...")
        agent1 = create_agent_with_time_limit(agent1_class, config.time_limit_ms, config.is_deterministic)
        agent2 = create_agent_with_time_limit(agent2_class, config.time_limit_ms, config.is_deterministic)

        p1 = Player(army_list_1, 0, agent=agent1)
        p2 = Player(army_list_2, 1, agent=agent2)

        # Create the statistics collector
        stats_collector = GameStats()

        # Configure warbringers based on mode
        if config.is_deterministic:
            forward_model = ForwardModel(combat_manager=DeterministicCombatManager())
            game = GameManager([p1, p2], board, forward_model=forward_model, stats_collector=stats_collector)
        else:
            game = GameManager([p1, p2], board, stats_collector=stats_collector)

        # This message should be normal gamelog
        print(f"Running {config.num_simulations} simulations: {combo_name}")

        GameLogger.set_log_level(LogLevel.NORMAL)

        # Run simulations with individual log saving
        stats = run_simulations(config.num_simulations, game, verbose=True, silent=True)  # without logs
        # stats = run_simulations(config.num_simulations, game, verbose=True, silent=True, log_dir=logs_dir)

        # Export order logs for each simulation
        for i, stat in enumerate(stats):
            orders_log_file = logs_dir / f"orders_log_{i + 1}.txt"
            # Use GameStats to export orders log from the collected state
            stats_collector.export_orders_log(orders_log_file, game, stat['orders_log'])

        results = analyze_simulations(stats)
        results['stats_list'] = stats
        all_results[combo_name] = results

        # Save results for this combination
        save_combination_results(results, p1, p2, combo_dir, config.time_limit_ms)

        # Collect data for comparison
        comparison_data.append({
            'Agent1': agent1_name,
            'Agent2': agent2_name,
            'Agent1_WinRate': results['win_rates'][0],
            'Agent2_WinRate': results['win_rates'][1],
            'DrawRate': results['draw_rate'],
            'AvgTurns': results['average_turns'],
            'Agent1_AvgPoints': results['average_points'][0],
            'Agent2_AvgPoints': results['average_points'][1],
            'Agent1_PointDiff': results['average_point_diff'][0],
            'Agent2_PointDiff': results['average_point_diff'][1]
        })

    # Generate final comparative report
    generate_comparison_report(comparison_data, all_results, experiment_dir, config)

    return all_results, experiment_dir


def plot_avg_turn_times(results, p1, p2, output_dir, config=None):
    """
    Generates a line graph showing the average processing time per turn per agent.
    
    Args:
        results: Simulation results
        p1: Player 1
        p2: Player 2
        output_dir: Directory to save the graph
        config: Configuration object with time limit for agents
    """
    avg_times_data = results.get("avg_turn_times_by_team", {})
    std_times_data = results.get("std_turn_times_by_team", {})

    if not avg_times_data:
        print("No turn time data available for plotting.")
        return

    plt.figure(figsize=(12, 7))

    max_turn = 0
    all_turns = set()  # To find the complete range of turns

    # First pass to find the maximum turn
    for team_id, turns_data in avg_times_data.items():
        if turns_data:
            # Filter keys where value is 0
            valid_turns = {turn: value for turn, value in turns_data.items() if value != 0}

            if valid_turns:  # If there are valid turns after filtering
                max_turn = max(max_turn, max(valid_turns.keys()))
                all_turns.update(valid_turns.keys())

    turn_range = sorted(list(all_turns))
    if not turn_range:  # If no turns were recorded
        turn_range = list(range(max_turn))

    # Configure colors by team
    colors = {0: 'blue', 1: 'red'}
    agents = {0: p1.agent.__class__.__name__, 1: p2.agent.__class__.__name__}

    # Get the total number of simulations from results
    num_simulations = results.get("total_games", 0)

    # Iterate over teams/agents for plotting
    for team_id in [0, 1]:
        if team_id not in avg_times_data:
            continue

        turns_data = avg_times_data[team_id]
        agent_name = agents.get(team_id, f"Team {team_id}")

        # Get average times and std dev for the complete range of turns
        avg_times = [turns_data.get(t, 0) for t in turn_range]
        stds = [std_times_data.get(team_id, {}).get(t, 0) for t in turn_range]

        # Plot the line for this agent
        plt.plot(turn_range, avg_times, marker='o', linestyle='-',
                 label=f"{agent_name}", color=colors.get(team_id))

        # Error bars
        if std_times_data and team_id in std_times_data:
            plt.fill_between(turn_range,
                             np.array(avg_times) - np.array(stds),
                             np.array(avg_times) + np.array(stds),
                             alpha=0.2, color=colors.get(team_id))

    # Graph configuration
    plt.xlabel("Turn Number")
    plt.ylabel("Average Processing Time (ms)")

    # Add time limit and number of simulations to the title
    extra_info = f" (N={config.num_simulations}, Time limit: {config.time_limit_ms} ms)" if config else ""
    plt.title(f"Agent Turn Processing Time{extra_info}")

    if turn_range:  # Avoid error if empty
        # Set tick LABELS to show Turn 1, 2, 3,...
        plt.xticks(turn_range)
        tick_labels = [str(t + 1) for t in turn_range]
        plt.gca().set_xticklabels(tick_labels)  # gca() gets current axes

    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.ylim(bottom=0)

    plt.tight_layout()
    plt.savefig(output_dir / "agent_turn_processing_time.png")
    plt.close()


def plot_avg_evaluations(results, p1, p2, output_dir, config=None):
    """
    Generates a line graph showing the average number of evaluations per turn per agent.
    
    Args:
        results: Simulation results
        p1: Player 1
        p2: Player 2
        output_dir: Directory to save the graph
        config: Configuration object with time limit for agents
    """
    avg_evals_data = results.get("avg_evaluations_by_team", {})
    std_evals_data = results.get("std_evaluations_by_team", {})

    if not avg_evals_data:
        print("No evaluation data available for plotting.")
        return

    plt.figure(figsize=(12, 7))

    max_turn = 0
    all_turns = set()  # To find the complete range of turns

    # First pass to find the maximum turn
    for team_id, turns_data in avg_evals_data.items():
        if turns_data:
            # Filter keys where value is 0
            valid_turns = {turn: value for turn, value in turns_data.items() if value != 0}

            if valid_turns:  # If there are valid turns after filtering
                max_turn = max(max_turn, max(valid_turns.keys()))
                all_turns.update(valid_turns.keys())

    turn_range = sorted(list(all_turns))
    if not turn_range:  # If no turns were recorded
        turn_range = list(range(max_turn))

    # Configure colors by team
    colors = {0: 'blue', 1: 'red'}
    agents = {0: p1.agent.__class__.__name__, 1: p2.agent.__class__.__name__}

    # Check if we need log scale (if there's a large difference in values)
    max_eval = 0
    min_eval = float('inf')
    for team_id in [0, 1]:
        if team_id not in avg_evals_data:
            continue
        for turn, count in avg_evals_data[team_id].items():
            if count > 0:  # Ignore zero values for min calculation
                min_eval = min(min_eval, count)
            max_eval = max(max_eval, count)

    use_log_scale = max_eval / max(min_eval, 1) > 100  # Use log scale if range is more than 100x

    # Iterate over teams/agents for plotting
    for team_id in [0, 1]:
        if team_id not in avg_evals_data:
            continue

        turns_data = avg_evals_data[team_id]
        agent_name = agents.get(team_id, f"Team {team_id}")

        # Get average evaluations and std dev for the complete range of turns
        avg_evals = [turns_data.get(t, 0) for t in turn_range]
        stds = [std_evals_data.get(team_id, {}).get(t, 0) for t in turn_range]

        # Plot the line for this agent
        plt.plot(turn_range, avg_evals, marker='o', linestyle='-',
                 label=f"{agent_name}", color=colors.get(team_id))

        # Error bands
        if std_evals_data and team_id in std_evals_data:
            plt.fill_between(turn_range,
                             np.array(avg_evals) - np.array(stds),
                             np.array(avg_evals) + np.array(stds),
                             alpha=0.2, color=colors.get(team_id))

    # Graph configuration
    plt.xlabel("Turn Number")
    plt.ylabel("Average Evaluations per Turn")

    # Add time limit and number of simulations to the title
    extra_info = f" (N={config.num_simulations}, Time limit: {config.time_limit_ms} ms)" if config else ""
    plt.title(f"Average Agent Evaluations per Turn{extra_info}")

    if turn_range:  # Avoid error if empty
        # Set tick LABELS to show Turn 1, 2, 3,...
        plt.xticks(turn_range)
        tick_labels = [str(t + 1) for t in turn_range]
        plt.gca().set_xticklabels(tick_labels)  # gca() gets current axes

    # Use log scale if values have large range
    if use_log_scale:
        plt.yscale('log')

    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.ylim(bottom=1 if use_log_scale else 0)  # Start at 1 for log scale 

    plt.tight_layout()
    plt.savefig(output_dir / "agent_evaluations_per_turn.png")
    plt.close()


def generate_comparison_report(comparison_data, all_results, output_dir, config=None):
    """
    Generates comparative visualizations across all agent combinations.

    Args:
        comparison_data: List of dictionaries with comparison data
        all_results: Dictionary of all simulation results by matchup
        output_dir: Directory where to save the reports
        config: Configuration object with experiment parameters (optional)
    """
    # Get time limit from config if available
    time_limit_ms = config.time_limit_ms if config else None

    # Convert to DataFrame for easier visualization
    df = pd.DataFrame(comparison_data)

    # Add columns for point differential if they don't exist
    if 'Agent1_PointDiff' not in df.columns:
        # Calculate differential as the difference between own points and opponent points
        df['Agent1_PointDiff'] = df['Agent1_AvgPoints'] - df['Agent2_AvgPoints']
        df['Agent2_PointDiff'] = df['Agent2_AvgPoints'] - df['Agent1_AvgPoints']

    # Ensure we have TotalGames column or estimate it
    if 'TotalGames' not in df.columns:
        df['TotalGames'] = 1  # Default value, adjust if possible

    # Adjusted victory rate matrix
    generate_winrate_matrix(df, output_dir, config)

    # Radar chart for multidimensional comparison
    generate_radar_chart(df, output_dir, all_results, config)

    # Individual bar charts
    generate_agent_charts(df, output_dir, config)

    # Global turn processing time chart
    generate_global_turn_times_chart(all_results, output_dir, config)

    # Global evaluations per turn chart
    generate_global_evaluations_chart(all_results, output_dir, config)

    # Comparative table in CSV format
    df.to_csv(output_dir / "comparison_summary.csv", index=False)


def generate_victory_points_boxplot(results, p1, p2, output_dir, config=None):
    """
    Generates boxplots to visualize the victory points distribution.

    Args:
        results: Simulation analysis results
        p1: Player 1
        p2: Player 2
        output_dir: Directory where to save the charts
        config: Configuration object with time limit for agents
    """
    # Use scores provided by the analysis
    team1_scores = results['all_scores'][0]
    team2_scores = results['all_scores'][1]

    # Create boxplot figure with greater height
    fig, ax = plt.subplots(figsize=(10, 8), facecolor='white')

    # Prepare data for boxplot
    data = [team1_scores, team2_scores]
    labels = [
        f"Team 1\n({p1.agent.__class__.__name__})",
        f"Team 2\n({p2.agent.__class__.__name__})"
    ]
    colors = ['#3498db', '#e74c3c']  # Blue for Team 1, Red for Team 2

    # Create boxplot
    boxplot = ax.boxplot(data, tick_labels=labels, patch_artist=True)

    # Customize boxplot colors
    for i, box in enumerate(boxplot['boxes']):
        box.set(facecolor=colors[i], alpha=0.7)
        boxplot['medians'][i].set(color='black', linewidth=2)

    # Add points to show actual values (with small jitter for better visibility)
    for i, d in enumerate(data):
        # Add slight horizontal jitter for better visibility
        x = np.random.normal(i + 1, 0.04, size=len(d))
        ax.scatter(x, d, color=colors[i], alpha=0.4, s=20)

    # Add labels and title
    extra_info = f"(N={config.num_simulations}.Time limit {config.time_limit_ms} ms)" if config else ""

    ax.set_title(f"Victory Points Distribution by Team.{extra_info}", fontsize=14)
    ax.set_ylabel('Victory Points', fontsize=12)

    # Add grid for better readability
    ax.grid(True, linestyle='--', alpha=0.7)

    # Calculate Y-axis limits handling the special case
    y_min = min(min(team1_scores), min(team2_scores))
    y_max = max(max(team1_scores), max(team2_scores))

    # Handle case where all values are equal
    if y_min == y_max:
        if y_min == 0:
            y_min = -1
            y_max = 1
        else:
            # If not zero, add 10% above and below
            y_min = y_min * 0.9
            y_max = y_max * 1.1

    # Calculate padding based on current range
    padding = (y_max - y_min) * 0.2
    # Ensure minimum padding
    if padding < 1:
        padding = 1

    # Set limits with padding
    ax.set_ylim(y_min - padding, y_max + padding)

    # Add statistical annotations within visible area
    for i in range(2):
        stats_text = (
            f"Mean: {results['average_points'][i]:.2f}\n"
            f"Median: {results['median_points'][i]:.2f}\n"
            f"Std Dev: {results['points_std'][i]:.2f}\n"
            f"Min: {results['min_points'][i]}\n"
            f"Max: {results['max_points'][i]}"
        )
        # Position annotations more appropriately
        ax.annotate(
            stats_text,
            xy=(i + 1, results['min_points'][i]),
            xytext=(i + 1, y_min - padding * 0.7),
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8),
            ha='center'
        )

    # Add win rate information within visible area
    for i in range(2):
        win_rate = results['win_rates'][i]
        ax.annotate(
            f"Win Rate: {win_rate:.1f}%",
            xy=(i + 1, results['max_points'][i]),
            xytext=(i + 1, y_max + padding * 0.5),
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8),
            ha='center'
        )

    # Use subplots_adjust instead of tight_layout for more control
    plt.subplots_adjust(left=0.1, right=0.9, top=0.88, bottom=0.2)

    # Save the figure
    plt.savefig(output_dir / "victory_points_boxplot.png", facecolor='white')
    plt.close()


def generate_simulation_times_chart(results, p1, p2, output_dir, config=None):
    """
    Generates a bar chart showing simulation times by phase and agent.

    Args:
        results: Simulation analysis results
        p1: Player 1
        p2: Player 2
        output_dir: Directory where to save the chart
        config: Configuration object with time limit for agents
    """
    # Check if we have simulation time data
    if 'avg_simulation_times' not in results or not results['avg_simulation_times']:
        return  # No time data, can't generate chart

    # Extract time data
    agent1_name = p1.agent.__class__.__name__
    agent2_name = p2.agent.__class__.__name__

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 6), facecolor='white')

    # Chart: Simulation times (if they exist)
    if 'avg_simulation_times' in results and results['avg_simulation_times']:
        sim_phases = ['copy', 'next', 'evaluate']

        # Prepare data for simulation
        agent1_sim_times = results['avg_simulation_times'].get(p1.team, {})
        agent2_sim_times = results['avg_simulation_times'].get(p2.team, {})

        # Count number of simulations for each agent and phase
        sim_counts1 = {}
        sim_counts2 = {}

        if 'simulation_times' in results:
            sim_times1 = results['simulation_times'].get(p1.team, {})
            sim_times2 = results['simulation_times'].get(p2.team, {})

            for phase in ['copy', 'next', 'evaluate']:
                sim_counts1[phase] = len(sim_times1.get(phase, []))
                sim_counts2[phase] = len(sim_times2.get(phase, []))

            # Total as average
            sim_counts1['total'] = (sim_counts1.get('copy', 0) + sim_counts1.get('next', 0) + sim_counts1.get(
                'evaluate', 0)) // 3
            sim_counts2['total'] = (sim_counts2.get('copy', 0) + sim_counts2.get('next', 0) + sim_counts2.get(
                'evaluate', 0)) // 3
        else:
            # Default values if no counts
            for phase in sim_phases:
                sim_counts1[phase] = 0
                sim_counts2[phase] = 0

        agent1_sim_data = [agent1_sim_times.get(phase, 0) for phase in sim_phases]
        agent2_sim_data = [agent2_sim_times.get(phase, 0) for phase in sim_phases]

        # Configure bar positions
        x_sim = np.arange(len(sim_phases))
        width = 0.35

        # Create bars for simulation times
        bars1 = ax.bar(x_sim - width / 2, agent1_sim_data, width, label=agent1_name, color='#3498db')
        bars2 = ax.bar(x_sim + width / 2, agent2_sim_data, width, label=agent2_name, color='#e74c3c')

        # Add labels and title for simulation times
        extra_info = f", N={config.num_simulations}.Time limit {config.time_limit_ms} ms)" if config else ""

        ax.set_xlabel('Action')
        ax.set_ylabel('Processing Time (ms)')
        ax.set_title(f"Processing Times by Key Actions (Average{extra_info})")
        ax.set_xticks(x_sim)
        ax.set_xticklabels([p.capitalize() for p in sim_phases])
        ax.legend()

        # Add labels with values and counts on bars
        def add_sim_labels(bars, counts):
            for i, bar in enumerate(bars):
                height = bar.get_height()
                phase = sim_phases[i]
                count = counts[phase]

                ax.annotate(f'{height:.3f} ms\n(n={count})',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha='center', va='bottom')

        add_sim_labels(bars1, sim_counts1)
        add_sim_labels(bars2, sim_counts2)

        # Add grid for better readability
        ax.grid(True, linestyle='--', alpha=0.7, axis='y')

    # Adjust layout and save
    plt.tight_layout()
    plt.savefig(output_dir / "simulation_times_chart.png", facecolor='white')
    plt.close()


if __name__ == "__main__":
    import argparse
    from warbringers.core.board import Board
    from warbringers.rules.army_manager import ArmyManager
    from warbringers.agents.uniform_random_agent import UniformRandomAgent
    from warbringers.agents.biased_random_agent import BiasedRandomAgent
    from warbringers.agents.greedy_agent import GreedyAgent
    from warbringers.agents.osla_agent import OSLAAgent
    from warbringers.agents.osla_multi_agent import OSLAMultiAgent
    from warbringers.agents.osla_anytime_agent import OSLAAnytimeAgent
    from warbringers.agents.ea_agent import EAAgent
    from warbringers.agents.rhea_agent import RHEAAgent
    from warbringers.agents.sampling_mcts_agent import SamplingMCTSAgent
    from warbringers.agents.progressive_widening_mcts_agent import ProgressiveWideningMCTSAgent

    print("Warbringers - Simulation Experiments")
    print("========================================")

    # Configure command line arguments
    parser = argparse.ArgumentParser(description="Run battle simulation experiments.")
    parser.add_argument('--experiment_name', type=str, default=None,
                        help="Custom name for the experiment (default: timestamp with configuration info)")
    parser.add_argument('--num_simulations', type=int, default=10,
                        help="Number of simulations per agent combination")
    parser.add_argument('--time_limit_ms', type=int, default=100,
                        help="Time limit in milliseconds for SFP agents")
    parser.add_argument('--deterministic', action='store_true', default=False,
                        help="Use deterministic combat engine")
    parser.add_argument('--board', type=str, default="board_symmetrical.json",
                        help="Board JSON file (relative to data/)")
    parser.add_argument('--army_list_1', type=str, default="army_small_leader.json",
                        help="Army list 1 JSON file (relative to data/)")
    parser.add_argument('--army_list_2', type=str, default=None,
                        help="Army list 2 JSON file (relative to data/), if not specified army_list_1 is used")
    parser.add_argument('--agents', type=str, nargs='+',
                        default=[
                            "UniformRandomAgent",
                            "BiasedRandomAgent",
                            "GreedyAgent",
                            "OSLAAgent",
                            #"OSLAMultiAgent", # Default has no max number of combinations, ignores time limit
                            "OSLAAnytimeAgent",
                            "EAAgent",
                            "RHEAAgent",
                            #"RHEAAgentNull", # RHEAAGent witn no-opponent-policy
                            "SamplingMCTSAgent",
                            "ProgressiveWideningMCTSAgent"
                        ],
                        choices=["UniformRandomAgent", "BiasedRandomAgent", "GreedyAgent",
                                 "OSLAAgent", "OSLAMultiAgent", "OSLAAnytimeAgent",
                                 "EAAgent", "RHEAAgent", "SamplingMCTSAgent",
                                 "ProgressiveWideningMCTSAgent"],
                        help="List of agents to test")
    parser.add_argument('--same_agents', action='store_true',
                        help="Test agents against themselves (default: False)")

    # Parse arguments
    args = parser.parse_args()

    # Map agent names to classes
    agent_class_map = {
        "UniformRandomAgent": UniformRandomAgent,
        "BiasedRandomAgent": BiasedRandomAgent,
        "GreedyAgent": GreedyAgent,
        "OSLAAgent": OSLAAgent,
        "OSLAMultiAgent": OSLAMultiAgent,
        "OSLAAnytimeAgent": OSLAAnytimeAgent,
        "EAAgent": EAAgent,
        "RHEAAgent": RHEAAgent,
        "RHEAAgentNull": RHEAAgentNull,
        "SamplingMCTSAgent": SamplingMCTSAgent,
        "ProgressiveWideningMCTSAgent": ProgressiveWideningMCTSAgent
    }

    # Convert agent names to classes
    agent_classes = [agent_class_map[name] for name in args.agents]

    # Load common resources
    print("Loading resources...")
    army_manager = ArmyManager()
    factions = ["army_index_elves.json", "army_index_humans.json", "army_index_orcs.json", "army_index_undead.json"]
    for faction in factions:
        army_manager.load_faction_units_from_json(DATA_DIR / faction)


    # Configure the board
    board = Board.load_from_json(DATA_DIR / args.board)

    # Load army lists
    army_list_1 = army_manager.load_army_list_from_json(DATA_DIR / args.army_list_1)
    if args.army_list_2:
        army_list_2 = army_manager.load_army_list_from_json(DATA_DIR / args.army_list_2)
    else:
        army_list_2 = None  # Will use cloned army_list_1

    # Build experiment name if not provided
    if args.experiment_name:
        experiment_name = args.experiment_name
    else:
        # Include configuration information in the name
        agent_names = "_".join([cls.__name__ for cls in agent_classes])
        experiment_name = f"{int(time.time())}_{agent_names}_{args.num_simulations}sims_{args.time_limit_ms}ms"
        if args.deterministic:
            experiment_name += "_deterministic"

    # Configure the experiment
    config = ExperimentConfig(
        name=experiment_name,
        num_simulations=args.num_simulations,
        is_deterministic=args.deterministic,
        board=board,
        army_list_1=army_list_1,
        army_list_2=army_list_2,
        time_limit_ms=args.time_limit_ms,
        agent_classes=agent_classes,
        distinct_combinations=not args.same_agents
    )

    # Show configuration information
    print("\nExperiment configuration:")
    print(f"  - Name: {config.name}")
    print(f"  - Simulations per combination: {config.num_simulations}")
    print(f"  - Deterministic mode: {config.is_deterministic}")
    print(f"  - Time limit for SFP agents: {config.time_limit_ms} ms")
    print(f"  - Agents: {', '.join(agent_class.__name__ for agent_class in config.agent_classes)}")
    print(f"  - Distinct combinations: {config.distinct_combinations}")

    # Run simulation battery
    print(f"\nStarting experiment: {config.name}")
    results, output_dir = run_simulation_battery(config)

    print(f"\nExperiment completed. Results saved in: {output_dir}")
