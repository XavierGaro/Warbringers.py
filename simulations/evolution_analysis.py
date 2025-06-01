# Warning! This module does not support experiment configs
"""
RHEA Evolution Analysis Script

Runs multiple simulations for a specific RHEA configuration against a fixed
opponent. Analyzes and visualizes:
1. Average fitness evolution curves for Turn 0.
2. Global distribution: Generation where best fitness was found (Histogram).
3. Global distribution: Number of generations completed per turn (Histogram).
4. Distribution of final best fitness per turn (Boxplot).
5. Distribution of generation where best fitness was found per turn (Boxplot).
6. Distribution of number of generations executed per turn (Boxplot).
7. Average generations executed vs. turn number (Line plot with error bars).
8. Average generation where best fitness was found vs. turn (Line plot with error bars).
9. Aggregated warbringers results (win rates, scores).
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns

from warbringers.agents import GreedyAgent, UniformRandomAgent

# Project Imports
script_dir = Path(os.path.dirname(os.path.abspath(__file__)))
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

# Import warbringers modules after setting up the path
from warbringers.agents.ea_agent import EAAgent
from warbringers.agents.rhea_agent import RHEAAgent, RHEAConfig
from warbringers.agents.osla_agent import OSLAAgent  # Example opponent
from warbringers.agents.sfp_agent import SFPEvaluationConfig
from warbringers.rules.army_manager import ArmyManager
from warbringers.core.board import Board
from warbringers.utils.game_logger import GameLogger, LogLevel
from warbringers.core.game_manager import GameManager
from warbringers.core.player import Player
from warbringers.utils.game_stats import GameStats  # Class for holding stats of ONE simulation
from warbringers.combat import DeterministicCombatManager  # Or non-deterministic
from warbringers.core.forward_model import ForwardModel

# Make sure these imports work after setting the path
try:
    # Define project structure relative paths if config.py doesn't exist or is elsewhere
    if 'config' not in sys.modules:
        DATA_DIR = project_root / "data"
        if not DATA_DIR.exists(): DATA_DIR.mkdir()
    else:
        from config import DATA_DIR

    # Import the standalone analysis function
    from simulations.statistic_experiments import analyze_simulations
except ImportError as e:
    print(f"Error importing project modules: {e}")
    print(f"Ensure the project root ({project_root}) is correctly added to sys.path and all modules exist.")
    sys.exit(1)
except NameError as e:
    print(f"Error: DATA_DIR or EXPERIMENTS_DIR not defined. Check config.py or define them.")
    sys.exit(1)


# Helper Functions
def save_to_json(data, filepath):
    """
    Saves data to a JSON file, converting numpy types.
    
    Args:
        data: Data to save
        filepath: Path to save the file
        
    Returns:
        bool: True if save was successful, False otherwise
    """
    try:
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray): return obj.tolist()
            if isinstance(obj, (np.int_, np.intc, np.intp, np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16,
                                np.uint32, np.uint64)): return int(obj)
            if isinstance(obj, (np.float16, np.float32, np.float64)): return float(obj)
            if isinstance(obj, (np.bool_)): return bool(obj)
            if obj is None: return None
            try:
                return str(obj)
            except:
                return None

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2, default=convert_numpy)
        return True
    except Exception as e:
        print(f"Error saving data to {filepath}: {e}")
        return False


# Data Aggregation
def aggregate_evolution_data(all_sim_evo_data: list, max_generations: int = 10) -> dict:
    """
    Aggregates evolution data from multiple simulations.
    Calculates averages/distributions for Turn 0 and global stats,
    and collects per-turn data for boxplots and trend lines.
    
    Args:
        all_sim_evo_data: List of dictionaries with evolution data from each simulation
        max_generations: Maximum number of generations configured for the agent
        
    Returns:
        dict: Aggregated data including turn 0 analysis, global stats, and per-turn distributions
    """
    if not all_sim_evo_data:
        return {}

    aggregated = {'turn_0_analysis': {}, 'global_stats': {}, 'per_turn_distributions': {}}
    all_final_best_fitness_global = []
    all_best_gen_found_global = []
    all_generations_run_global = []
    all_convergence_reached_global = []

    # Determine the maximum turn number across all simulations
    max_turn = -1
    turn_keys_found = set()
    for sim_data in all_sim_evo_data:
        turn_dict = sim_data.get('turns', sim_data)
        # Ensure keys are treated as strings initially as they might come from JSON
        current_keys = {int(k) for k in turn_dict.keys() if
                        isinstance(k, (str, int)) and str(k).isdigit() and turn_dict[k]}
        turn_keys_found.update(current_keys)
        if current_keys:
            max_turn = max(max_turn, max(current_keys))

    if max_turn == -1: return {}  # No valid turn data found

    # Initialize per-turn distribution storage
    turns_list = sorted(list(turn_keys_found))  # Use only turns with data
    per_turn_distributions = {
        'turns': turns_list,
        'final_best_fitness': [[] for _ in turns_list],
        'best_gen_found': [[] for _ in turns_list],
        'generations_run': [[] for _ in turns_list],
        'convergence_reached': [[] for _ in turns_list]
    }

    # Process data turn by turn
    for turn_idx, turn in enumerate(turns_list):
        turn_str = str(turn)  # Use string key for lookup
        turn_data_list_for_turn = []

        for sim_data in all_sim_evo_data:
            turn_dict = sim_data.get('turns', sim_data)
            if turn_str in turn_dict and turn_dict[turn_str]:
                td = turn_dict[turn_str]
                turn_data_list_for_turn.append(td)
                # Collect global data
                all_final_best_fitness_global.append(td.get('overall_best_fitness', float('-inf')))
                all_best_gen_found_global.append(td.get('overall_best_gen', -1))
                all_generations_run_global.append(td.get('total_generations', 0))
                all_convergence_reached_global.append(td.get('convergence_reached', False))
                # Collect data for per-turn analysis
                per_turn_distributions['final_best_fitness'][turn_idx].append(
                    td.get('overall_best_fitness', float('-inf')))
                per_turn_distributions['best_gen_found'][turn_idx].append(td.get('overall_best_gen', -1))
                per_turn_distributions['generations_run'][turn_idx].append(td.get('total_generations', 0))
                per_turn_distributions['convergence_reached'][turn_idx].append(td.get('convergence_reached', False))

        # Process Turn 0 Specifically for Line Plot
        if turn == 0 and turn_data_list_for_turn:
            # Find min generations ensuring list is not empty
            gen_lengths = [len(td.get('best_fitness_per_gen', [])) for td in turn_data_list_for_turn]
            valid_gen_lengths = [l for l in gen_lengths if l > 0]
            if not valid_gen_lengths: continue  # Skip if no valid data for turn 0

            min_gens_t0 = min(valid_gen_lengths)

            if min_gens_t0 > 0:
                # Filter data lists based on min_gens_t0 BEFORE calculating mean/std
                best_fitness_matrix_t0 = [td['best_fitness_per_gen'][:min_gens_t0] for td in turn_data_list_for_turn if
                                          len(td.get('best_fitness_per_gen', [])) >= min_gens_t0]
                avg_fitness_matrix_t0 = [td['avg_fitness_per_gen'][:min_gens_t0] for td in turn_data_list_for_turn
                                         if 'avg_fitness_per_gen' in td and len(
                        td.get('avg_fitness_per_gen', [])) >= min_gens_t0]

                # Ensure matrices are not empty after filtering
                if not best_fitness_matrix_t0: continue

                avg_best_curve_t0 = np.mean(best_fitness_matrix_t0, axis=0).tolist()
                std_best_curve_t0 = np.std(best_fitness_matrix_t0, axis=0).tolist()
                avg_avg_curve_t0 = np.mean(avg_fitness_matrix_t0, axis=0).tolist() if avg_fitness_matrix_t0 else []
                std_avg_curve_t0 = np.std(avg_fitness_matrix_t0, axis=0).tolist() if avg_fitness_matrix_t0 else []

                # Extract raw values already collected for T0
                final_best_fitness_t0 = [f for f in per_turn_distributions['final_best_fitness'][turn_idx] if
                                         f != float('-inf')]
                best_gen_found_t0 = [g for g in per_turn_distributions['best_gen_found'][turn_idx] if g != -1]
                generations_run_t0 = per_turn_distributions['generations_run'][turn_idx]
                convergence_reached_t0 = per_turn_distributions['convergence_reached'][turn_idx]

                aggregated['turn_0_analysis'] = {
                    'num_sims_with_data': len(turn_data_list_for_turn),
                    'min_generations_analyzed': min_gens_t0,
                    'avg_best_fitness_curve': avg_best_curve_t0,
                    'avg_avg_fitness_curve': avg_avg_curve_t0,
                    'final_best_fitness_values': final_best_fitness_t0,
                    'best_gen_found_values': best_gen_found_t0,
                    'generations_run_values': generations_run_t0,
                    'convergence_reached_values': convergence_reached_t0,
                    # Include std dev between sims for T0 if needed elsewhere
                    'std_best_fitness_curve': std_best_curve_t0,
                    'std_avg_fitness_curve': std_avg_curve_t0
                }

    # Calculate and store per-turn summary statistics (Averages and Std Devs BETWEEN simulations)
    per_turn_summary = {
        'turns': turns_list,
        'avg_gens_run': [], 'std_gens_run': [],
        'avg_best_gen_found': [], 'std_best_gen_found': [],
        'avg_final_fitness': [], 'std_final_fitness': [],
        'avg_convergence_rate': [],
        'avg_timeout_rate': []  # New statistic for timeout rate
    }
    for i, turn in enumerate(turns_list):
        gens_run = [g for g in per_turn_distributions['generations_run'][i] if g > 0]
        best_gen = [g for g in per_turn_distributions['best_gen_found'][i] if g >= 0]
        final_fit = [f for f in per_turn_distributions['final_best_fitness'][i] if f != float('-inf')]
        converged = per_turn_distributions['convergence_reached'][i]

        per_turn_summary['avg_gens_run'].append(np.mean(gens_run) if gens_run else 0)
        per_turn_summary['std_gens_run'].append(np.std(gens_run) if len(gens_run) > 1 else 0)
        per_turn_summary['avg_best_gen_found'].append(np.mean(best_gen) if best_gen else -1)
        per_turn_summary['std_best_gen_found'].append(np.std(best_gen) if len(best_gen) > 1 else 0)
        per_turn_summary['avg_final_fitness'].append(np.mean(final_fit) if final_fit else float('-inf'))
        per_turn_summary['std_final_fitness'].append(np.std(final_fit) if len(final_fit) > 1 else 0)

        # Calculate convergence rate as before
        per_turn_summary['avg_convergence_rate'].append(
            (sum(1 for c in converged if c is True) / len(converged) * 100) if converged else 0)

        # Calculate timeout rate: converged=False AND gens_run < max_generations
        # Try to determine max generations from data
        # If not available, use default value (10)
        timeout_count = 0
        if converged and gens_run and len(converged) == len(gens_run):
            for j in range(len(converged)):
                if not converged[j] and gens_run[j] < max_generations:
                    timeout_count += 1

            timeout_rate = (timeout_count / len(converged) * 100) if converged else 0
        else:
            timeout_rate = 0

        per_turn_summary['avg_timeout_rate'].append(timeout_rate)

    aggregated['per_turn_summary'] = per_turn_summary

    # Store global stats
    aggregated['global_stats'] = {
        'final_best_fitness_all': all_final_best_fitness_global,
        'best_gen_found_all': all_best_gen_found_global,
        'generations_run_all': all_generations_run_global,
        'convergence_reached_all': all_convergence_reached_global,
        'avg_final_best_fitness': np.mean([f for f in all_final_best_fitness_global if f != float('-inf')]) if any(
            f != float('-inf') for f in all_final_best_fitness_global) else 0,
        'avg_best_gen_found': np.mean([g for g in all_best_gen_found_global if g >= 0]) if any(
            g >= 0 for g in all_best_gen_found_global) else 0,
        'avg_generations_run': np.mean(all_generations_run_global) if all_generations_run_global else 0,
        'global_convergence_rate': (sum(1 for c in all_convergence_reached_global if c is True) / len(
            all_convergence_reached_global) * 100) if all_convergence_reached_global else 0
    }

    # Make sure to add the distributions to the returned dictionary
    aggregated['per_turn_distributions'] = per_turn_distributions

    return aggregated


def plot_evolution_analysis(aggregated_data: dict, output_dir: Path, agent_config=None, num_sims="N/A", time_limit_ms="N/A"):
    """
    Generates key plots from aggregated evolution data:
    1. Average fitness curves for Turn 0.
    2. Global distribution of the generation where best fitness was found.
    3. Global distribution of the number of generations completed per turn.
    4. Average generations executed vs. turn number (line plot with error bars).
    5. Average generation where best fitness was found vs. turn (line plot with error bars).
    6. Distribution of final best fitness vs. turn (boxplot).
    7. Distribution of generations executed vs. turn (boxplot).
    8. Distribution of best generation found vs. turn (boxplot).

    Args:
        aggregated_data: Dictionary with aggregated evolution data.
        output_dir: Directory to save the plots.
        agent_config: Configuration of the agent (RHEAConfig or EAConfig) for parameter display.
        num_sims: Number of simulations run.
    """
    if not aggregated_data:
        print("Warning: No aggregated data available for visualization.")
        return

    print(f"Generating evolution analysis plots in: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine if it's RHEA or EA agent by checking for horizon attribute
    agent_type = "RHEA" if hasattr(agent_config, 'horizon') else "EA"
    agent_title_prefix = f"{agent_type}. "

    # Format number of simulations for title
    extra_info = f" (N={num_sims}, Time limit: {time_limit_ms} ms)"

    # Generate parameter text for the graphs
    param_text_row1 = ""
    param_text_row2 = ""
    if agent_config:
        # Create two rows of parameter items
        row1_items = []
        row2_items = []

        # First row: Core algorithm parameters
        if hasattr(agent_config, 'population_size'):
            row1_items.append(f"Pop size: {agent_config.population_size}")
        if hasattr(agent_config, 'generations'):
            row1_items.append(f"Generations: {agent_config.generations}")
        if hasattr(agent_config, 'tournament_size'):
            row1_items.append(f"Tournament: {agent_config.tournament_size}")
        if hasattr(agent_config, 'elitism'):
            row1_items.append(f"Elitism: {agent_config.elitism}")
        if hasattr(agent_config, 'time_limit_ms'):
            row1_items.append(f"Time limit: {agent_config.time_limit_ms}ms")
        elif hasattr(agent_config, 'evaluation_config') and hasattr(agent_config.evaluation_config, 'time_limit_ms'):
            row1_items.append(f"Time limit: {agent_config.evaluation_config.time_limit_ms}ms")

        # Second row: Operator and specific parameters
        if hasattr(agent_config, 'crossover_rate'):
            row2_items.append(f"Crossover rate: {agent_config.crossover_rate}")
        if hasattr(agent_config, 'mutation_rate'):
            row2_items.append(f"Mutation rate: {agent_config.mutation_rate}")
        if hasattr(agent_config, 'crossover_operator'):
            row2_items.append(f"Crossover: {agent_config.crossover_operator}")
        # Only show horizon for RHEA
        if agent_type == "RHEA" and hasattr(agent_config, 'horizon'):
            row2_items.append(f"Horizon: {agent_config.horizon}")
        if hasattr(agent_config, 'sampling_bias'):
            row2_items.append(f"Sampling bias: {agent_config.sampling_bias}")
        if hasattr(agent_config, 'diversity_factor'):
            row2_items.append(f"Diversity: {agent_config.diversity_factor}")

        param_text_row1 = ", ".join(row1_items)
        param_text_row2 = ", ".join(row2_items)

    # Helper function to add parameter text below the plot in two rows
    def add_param_text(fig, agent_params):
        if param_text_row1 or param_text_row2:
            # Create a combined text with a line break
            combined_text = param_text_row1
            if param_text_row1 and param_text_row2:
                combined_text += "\n" + param_text_row2
            elif param_text_row2:  # Only row2 has content
                combined_text = param_text_row2

            # Add some space at the bottom for the parameter box
            plt.subplots_adjust(bottom=0.13)

            # Add the combined parameter text in a single box
            fig.text(0.5, 0.02, combined_text, ha='center', fontsize=8,
                     style='italic', bbox=dict(facecolor='lightgrey', alpha=0.5, boxstyle='round,pad=0.5'),
                     verticalalignment='center')

    # Plot 1: Average Fitness Curves for Turn 0 ONLY
    turn_0_data = aggregated_data.get('turn_0_analysis', {})
    if turn_0_data:
        min_gens_analyzed = turn_0_data.get('min_generations_analyzed', 0)
        generations_axis = range(min_gens_analyzed)
        avg_best = turn_0_data.get('avg_best_fitness_curve', [])
        avg_avg = turn_0_data.get('avg_avg_fitness_curve', [])

        if avg_best:
            fig, ax = plt.subplots(figsize=(10, 6))

            # Plot average best fitness curve
            ax.plot(generations_axis, avg_best, 'b-', marker='o', markersize=5, linewidth=2,
                    label='Average Best Fitness (Turn 0)')

            # Plot average population fitness curve (if available)
            if avg_avg and len(avg_avg) == min_gens_analyzed:
                ax.plot(generations_axis, avg_avg, 'g--', marker='^', markersize=5, linewidth=1.5,
                        label='Average Population Fitness (Turn 0)')

            # Add horizontal line for the best fitness averaged across simulations for Turn 0
            # Make it more visible with thicker red dashed line
            avg_best_final_t0 = np.mean(turn_0_data.get('final_best_fitness_values', [np.nan]))
            if not np.isnan(avg_best_final_t0):
                ax.axhline(y=avg_best_final_t0, color='red', linestyle='--', linewidth=2,
                           label=f'Avg. Final Best Fitness (T0): {avg_best_final_t0:.2f}')

            # Add vertical line for the average generation where best fitness was found in Turn 0
            # Use a different color than red for better distinction
            best_gen_values_t0 = [g for g in turn_0_data.get('best_gen_found_values', [-1]) if g >= 0]
            if best_gen_values_t0:
                avg_best_gen_t0 = np.mean(best_gen_values_t0)
                best_gen_marker_t0 = int(round(avg_best_gen_t0))
                if best_gen_marker_t0 >= 0 and best_gen_marker_t0 < min_gens_analyzed:
                    ax.axvline(x=best_gen_marker_t0, color='purple', linestyle='--', linewidth=2,
                               label=f'Avg. Best Found Gen (T0): {best_gen_marker_t0}')

            # Determine completion status specifically for Turn 0 runs
            completion_status_t0 = ""
            gens_run_values_t0 = turn_0_data.get('generations_run_values', [])
            gens_run_t0_avg = np.mean(turn_0_data.get('generations_run_values', [0]))
            gens_run_t0_str = f"{gens_run_t0_avg:.1f}"  # Mostrar promedio

            convergence_values_t0 = turn_0_data.get('convergence_reached_values', [])
            if gens_run_values_t0 and agent_config.generations > 0:
                avg_gens_run_t0 = np.mean(gens_run_values_t0)
                if avg_gens_run_t0 >= agent_config.generations * 0.99:
                    completion_status_t0 = "(Completed All Gens)"
                elif convergence_values_t0 and (
                        sum(1 for c in convergence_values_t0 if c is True) / len(convergence_values_t0) >= 0.5):
                    completion_status_t0 = "(Often Converged Early)"
                else:
                    completion_status_t0 = "(Often Stopped Early/Timeout)"

            # Title and Labels
            num_sims = turn_0_data.get("num_sims_with_data", "?")
            gens_config_str = str(agent_config.generations) if agent_config.generations > 0 else 'N/A'
            ax.set_title(f'{agent_title_prefix}Average Fitness Evolution - Turn 0\n'
                         f'(N={num_sims}, Time limit={time_limit_ms} ms, Gens Plotted: {min_gens_analyzed - 1}, Avg Gens Run: {gens_run_t0_str}/{gens_config_str}) {completion_status_t0}')
            ax.set_xlabel('Generation (Index Base 0)')
            ax.set_ylabel('Average Fitness Value')
            ax.legend(loc='best')
            ax.grid(True, linestyle=':', alpha=0.6)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))  # Integer ticks

            # Add parameter text below the plot
            add_param_text(fig, agent_config)

            # Save
            filename = output_dir / "avg_evolution_turn_0.png"
            try:
                plt.savefig(filename, dpi=150, bbox_inches='tight')
            except Exception as e:
                print(f"Error saving plot {filename}: {e}")
            plt.close(fig)
        else:
            print("Info: No 'avg_best_fitness_curve' data found for Turn 0 in aggregated results.")
    else:
        print("Warning: No analysis data found for Turn 0 in aggregated results.")

    # Plot 2: Global Distribution - Generation Best Fitness Found
    global_stats = aggregated_data.get('global_stats', {})
    best_gen_data = global_stats.get('best_gen_found_all', [])
    if best_gen_data:
        valid_best_gen_data = [g for g in best_gen_data if g >= 0]
        if valid_best_gen_data:
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.histplot(valid_best_gen_data, kde=False, ax=ax, discrete=True)
            ax.set_title(f'{agent_title_prefix}Global Distribution: Generation Best Fitness Found\n{extra_info}')
            ax.set_xlabel('Generation Index (Base 0)')
            ax.set_ylabel('Frequency (Total Occurrences across all Sims/Turns)')
            ax.grid(True, linestyle=':', alpha=0.6)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

            # Add parameter text below the plot
            add_param_text(fig, agent_config)

            filename = output_dir / "global_best_gen_found_distribution.png"
            try:
                plt.savefig(filename, dpi=150, bbox_inches='tight')
            except Exception as e:
                print(f"Error saving plot {filename}: {e}")
            plt.close(fig)
        else:
            print("Info: No valid global data for 'best_gen_found_all'.")

    # Plot 3: Global Distribution - Generations Completed
    generations_run_data = global_stats.get('generations_run_all', [])
    if generations_run_data:
        valid_gens_run_data = [g for g in generations_run_data if g > 0]
        if valid_gens_run_data:
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.histplot(valid_gens_run_data, kde=False, ax=ax, discrete=True)
            ax.set_title(
                f'{agent_title_prefix}Global Distribution: Number of Generations Completed per Turn\n{extra_info}')
            ax.set_xlabel('Number of Generations Executed')
            ax.set_ylabel('Frequency (Total Occurrences across all Sims/Turns)')
            ax.grid(True, linestyle=':', alpha=0.6)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

            # Add parameter text below the plot
            add_param_text(fig, agent_config)

            filename = output_dir / "global_generations_run_distribution.png"
            try:
                plt.savefig(filename, dpi=150, bbox_inches='tight')
            except Exception as e:
                print(f"Error saving plot {filename}: {e}")
            plt.close(fig)
        else:
            print("Info: No valid global data for 'generations_run_all'.")

    # Plot 4: Average Generations Executed vs. Turn (Line Plot)
    per_turn_summary = aggregated_data.get('per_turn_summary', {})
    if per_turn_summary and per_turn_summary.get('turns') and per_turn_summary.get('avg_gens_run'):
        turns_axis = per_turn_summary['turns']
        avg_gens_run = per_turn_summary['avg_gens_run']
        std_gens_run = per_turn_summary.get('std_gens_run', [])

        # including avg_gens_run==0, this indicates timeout during population initiali
        valid_indices = [i for i, avg in enumerate(avg_gens_run)]
        if valid_indices:
            valid_turns = [turns_axis[i] for i in valid_indices]
            # Add 1 to turns to display them starting from 1
            valid_turns_display = [t + 1 for t in valid_turns]
            valid_avg_gens = [avg_gens_run[i] for i in valid_indices]
            valid_std_gens = [std_gens_run[i] for i in valid_indices] if std_gens_run else []

            fig, ax = plt.subplots(figsize=(10, 6))

            # Plot with error bars if std dev available
            if valid_std_gens and len(valid_std_gens) == len(valid_avg_gens):
                ax.errorbar(valid_turns_display, valid_avg_gens, yerr=valid_std_gens,
                            fmt='o-', capsize=5, label='Avg. Generations Executed per Turn')
            else:
                ax.plot(valid_turns_display, valid_avg_gens, 'o-', label='Avg. Generations Executed per Turn')

            # Add reference line for configured generations
            if agent_config.generations > 0:
                ax.axhline(y=agent_config.generations, color='red', linestyle='--', linewidth=2,
                           label=f'Configured Max Generations: {agent_config.generations}')

            ax.set_title(f'{agent_title_prefix}Average Generations Executed per Turn\n{extra_info}')
            ax.set_xlabel('Turn Number')
            ax.set_ylabel('Average Generations Executed')
            ax.legend(loc='best')
            ax.grid(True, linestyle=':', alpha=0.6)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

            # Add parameter text below the plot
            add_param_text(fig, agent_config)

            filename = output_dir / "avg_generations_executed_vs_turn_line.png"
            try:
                plt.savefig(filename, dpi=150, bbox_inches='tight')
            except Exception as e:
                print(f"Error saving plot {filename}: {e}")
            plt.close(fig)

    # Plot 5: Average Generation where Best Fitness Found vs. Turn (Line Plot)
    if per_turn_summary and per_turn_summary.get('turns') and per_turn_summary.get('avg_best_gen_found'):
        turns_axis = per_turn_summary['turns']
        avg_best_gen = per_turn_summary['avg_best_gen_found']
        std_best_gen = per_turn_summary.get('std_best_gen_found', [])

        # including avg_gens_run==0, this indicates timeout during population initialization
        valid_indices = [i for i, avg in enumerate(avg_best_gen)]
        if valid_indices:
            valid_turns = [turns_axis[i] for i in valid_indices]
            # Add 1 to turns to display them starting from 1
            valid_turns_display = [t + 1 for t in valid_turns]
            valid_avg_best_gen = [avg_best_gen[i] for i in valid_indices]
            valid_std_best_gen = [std_best_gen[i] for i in valid_indices] if std_best_gen else []

            fig, ax = plt.subplots(figsize=(10, 6))

            # Plot with error bars if std dev available
            if valid_std_best_gen and len(valid_std_best_gen) == len(valid_avg_best_gen):
                ax.errorbar(valid_turns_display, valid_avg_best_gen, yerr=valid_std_best_gen,
                            fmt='o-', capsize=5, label='Avg. Generation where Best Fitness Found')
            else:
                ax.plot(valid_turns_display, valid_avg_best_gen, 'o-', label='Avg. Generation where Best Fitness Found')

            ax.set_title(f'{agent_title_prefix}When Best Fitness is Found per Turn\n{extra_info}')
            ax.set_xlabel('Turn Number')
            ax.set_ylabel('Average Generation Index (Base 0)')
            ax.legend(loc='best')
            ax.grid(True, linestyle=':', alpha=0.6)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
            ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))

            # Add parameter text below the plot
            add_param_text(fig, agent_config)

            filename = output_dir / "avg_best_gen_found_vs_turn_line.png"
            try:
                plt.savefig(filename, dpi=150, bbox_inches='tight')
            except Exception as e:
                print(f"Error saving plot {filename}: {e}")
            plt.close(fig)

    # Termination Analysis by Turn
    if per_turn_summary and per_turn_summary.get('turns') and per_turn_summary.get('avg_convergence_rate'):
        turns_axis = per_turn_summary['turns']
        avg_conv_rate = per_turn_summary['avg_convergence_rate']
        avg_timeout_rate = per_turn_summary.get('avg_timeout_rate', [0] * len(turns_axis))  # Get timeout rate

        if turns_axis and avg_conv_rate:  # Ensure there's data
            fig_conv, ax_conv = plt.subplots(
                figsize=(10, 6))  # Increase height to give more space for parameter box

            # Calculate completion rate (reached max_generations) as the remainder (100% - convergence - timeout)
            completion_rate = [100 - conv - timeout for conv, timeout in zip(avg_conv_rate, avg_timeout_rate)]

            # Define lighter colors for better visibility
            colors = ['#90EE90', '#FFB3B3', '#B3B3FF']  # Light green, Light red, Light purple
            labels = ["Completed all generations", "Stopped early - timeout", "Stopped early - convergence"]

            # Use stackplot for stacked areas
            ax_conv.stackplot(turns_axis,
                              completion_rate,
                              avg_timeout_rate,
                              avg_conv_rate,
                              labels=labels,
                              colors=colors,
                              alpha=0.7)  # Moderate transparency

            # Add border lines to better define areas
            # Calculate Y positions for borders
            y0 = np.zeros(len(turns_axis))
            y1 = np.array(completion_rate)
            y2 = y1 + np.array(avg_timeout_rate)
            y3 = y2 + np.array(avg_conv_rate)  # Should always be 100

            # Draw border lines with darker colors
            ax_conv.plot(turns_axis, y1, color='darkgreen', linewidth=1, linestyle='-')
            ax_conv.plot(turns_axis, y2, color='darkred', linewidth=1, linestyle='-')
            ax_conv.plot(turns_axis, y3, color='darkblue', linewidth=1, linestyle='-')

            ax_conv.set_title(f'{agent_title_prefix}Algorithm Termination Analysis by Turn\n{extra_info}')
            ax_conv.set_xlabel('Turn Number')
            ax_conv.set_ylabel('Percentage (%)')
            ax_conv.set_ylim(0, 100)  # Y axis exactly from 0 to 100%
            ax_conv.yaxis.set_major_formatter(ticker.PercentFormatter(100))  # Percentage format

            # Place legend inside the plot in the upper right corner
            ax_conv.legend(loc='upper right', title='Termination Reason',
                           frameon=True, framealpha=0.9)  # Slightly transparent background

            # Show horizontal grid to help read values
            ax_conv.grid(True, linestyle=':', alpha=0.6, axis='y')
            ax_conv.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))  # Integer ticks for turns

            # plt.subplots_adjust(left=0.1, right=0.95, bottom=0.13, top=0.9)

            # Add parameter text below the plot
            add_param_text(fig_conv, agent_config)

            filename_conv = output_dir / "termination_analysis_by_turn.png"
            try:
                plt.savefig(filename_conv, dpi=150, bbox_inches='tight', pad_inches=0.3)
            except Exception as e:
                print(f"Error saving plot {filename_conv}: {e}")
            plt.close(fig_conv)
        else:
            print("Info: No data available for termination analysis plot.")

    # Plot 6: Final Best Fitness vs. Turn (Boxplot)
    per_turn_distributions = aggregated_data.get('per_turn_distributions', {})
    per_turn_summary = aggregated_data.get('per_turn_summary', {})

    # Create data for final best fitness boxplot
    if per_turn_summary and per_turn_summary.get('turns') and per_turn_distributions:
        turns_data = []
        fitness_data = []

        # Access turns and corresponding fitness values directly from distributions
        turns_list = per_turn_distributions.get('turns', [])
        fitness_values_list = per_turn_distributions.get('final_best_fitness', [])

        # Make sure both lists exist and have the same length
        if turns_list and fitness_values_list and len(turns_list) == len(fitness_values_list):
            for idx, turn in enumerate(turns_list):
                # Get all fitness values for this turn
                turn_fitness_values = fitness_values_list[idx]
                # Add each value to our data lists
                for value in turn_fitness_values:
                    if value != float('-inf'):
                        # Sumar 1 al turno para que empiece desde 1
                        turns_data.append(turn + 1)  # Add 1 to start from Turn 1
                        fitness_data.append(value)

        if turns_data and fitness_data:
            # Create DataFrame for seaborn
            df_fitness = pd.DataFrame({
                'Turn': turns_data,
                'Final Best Fitness': fitness_data
            })

            # Create boxplot
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.boxplot(x='Turn', y='Final Best Fitness', data=df_fitness, ax=ax, showfliers=False, width=0.25)

            ax.set_title(f'{agent_title_prefix}Distribution of Final Best Fitness per Turn\n{extra_info}')
            ax.set_xlabel('Turn Number')
            ax.set_ylabel('Final Best Fitness')
            ax.grid(True, linestyle=':', alpha=0.6)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

            # Add parameter text below the plot
            add_param_text(fig, agent_config)

            filename = output_dir / "final_best_fitness_vs_turn_boxplot.png"
            try:
                plt.savefig(filename, dpi=150, bbox_inches='tight')
            except Exception as e:
                print(f"Error saving plot {filename}: {e}")
            plt.close(fig)

    # Plot 7: Generations Executed vs. Turn (Boxplot)
    if per_turn_summary and per_turn_summary.get('turns') and per_turn_distributions:
        turns_data = []
        gens_run_data = []

        # Access turns and corresponding generations run values directly from distributions
        turns_list = per_turn_distributions.get('turns', [])
        gens_values_list = per_turn_distributions.get('generations_run', [])

        # Make sure both lists exist and have the same length
        if turns_list and gens_values_list and len(turns_list) == len(gens_values_list):
            for idx, turn in enumerate(turns_list):
                # Get all generations run values for this turn
                turn_gens_values = gens_values_list[idx]
                # Add each value to our data lists
                for value in turn_gens_values:
                    # Including all values
                    # Sumar 1 al turno para que empiece desde 1
                    turns_data.append(turn + 1)  # Add 1 to start from Turn 1
                    gens_run_data.append(value)

        if turns_data and gens_run_data:
            # Create DataFrame for seaborn
            df_gens = pd.DataFrame({
                'Turn': turns_data,
                'Generations Executed': gens_run_data
            })

            # Create boxplot
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.boxplot(x='Turn', y='Generations Executed', data=df_gens, ax=ax, showfliers=False, width=0.25)

            # Add reference line for configured generations
            if agent_config.generations > 0:
                ax.axhline(y=agent_config.generations, color='red', linestyle='--', linewidth=2,
                           label=f'Configured Max Generations: {agent_config.generations}')
                ax.legend(loc='best')

            ax.set_title(f'{agent_title_prefix}Distribution of Generations Executed per Turn\n{extra_info}')
            ax.set_xlabel('Turn Number')
            ax.set_ylabel('Generations Executed')
            ax.grid(True, linestyle=':', alpha=0.6)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
            ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))

            # Add parameter text below the plot
            add_param_text(fig, agent_config)

            filename = output_dir / "generations_run_vs_turn_boxplot.png"
            try:
                plt.savefig(filename, dpi=150, bbox_inches='tight')
            except Exception as e:
                print(f"Error saving plot {filename}: {e}")
            plt.close(fig)

    # Plot 8: Best Generation Found vs. Turn (Boxplot)
    if per_turn_summary and per_turn_summary.get('turns') and per_turn_distributions:
        turns_data = []
        best_gen_data = []

        # Access turns and corresponding best gen found values directly from distributions
        turns_list = per_turn_distributions.get('turns', [])
        best_gen_values_list = per_turn_distributions.get('best_gen_found', [])

        # Make sure both lists exist and have the same length
        if turns_list and best_gen_values_list and len(turns_list) == len(best_gen_values_list):
            for idx, turn in enumerate(turns_list):
                # Get all best gen found values for this turn
                turn_best_gen_values = best_gen_values_list[idx]
                # Add each value to our data lists
                for value in turn_best_gen_values:
                    if value >= 0:  # Filter invalid values
                        turns_data.append(turn + 1)  # Add 1 to start from Turn 1
                        best_gen_data.append(value)

        if turns_data and best_gen_data:
            # Create DataFrame for seaborn
            df_best_gen = pd.DataFrame({
                'Turn': turns_data,
                'Best Generation Found': best_gen_data
            })

            # Create boxplot
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.boxplot(x='Turn', y='Best Generation Found', data=df_best_gen, ax=ax, showfliers=False, width=0.25)

            ax.set_title(
                f'{agent_title_prefix}Distribution of Generation where Best Fitness Found per Turn\n{extra_info}')
            ax.set_xlabel('Turn Number')
            ax.set_ylabel('Best Generation Found (Index Base 0)')
            ax.grid(True, linestyle=':', alpha=0.6)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
            ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))

            # Add parameter text below the plot
            add_param_text(fig, agent_config)

            filename = output_dir / "best_gen_found_vs_turn_boxplot.png"
            try:
                plt.savefig(filename, dpi=150, bbox_inches='tight')
            except Exception as e:
                print(f"Error saving plot {filename}: {e}")
            plt.close(fig)

    print(f"Evolution analysis plots saved (if data available) in: {output_dir}")


# Main function
def main(args_dict):
    """
    Main function to run the evolution analysis based on provided arguments.
    
    Args:
        args_dict: Dictionary containing command-line arguments
        
    Returns:
        None
    """
    # Directory Setup
    # Create output directory at project root/out instead of relative
    output_dir = project_root / "out"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Add agent name, army and board to experiment name
    agent_name = args_dict['agent_class']  # Assuming agent class name passed
    army1_name = Path(args_dict['army_list_1']).stem
    army2_name = Path(args_dict['army_list_2']).stem
    board_name = Path(args_dict['board']).stem

    if args_dict['experiment_name']:
        experiment_name = f"{args_dict['experiment_name']}_{agent_name}_{army1_name}_vs_{army2_name}_{board_name}"
    else:
        current_time = int(time.time())
        experiment_name = f"{current_time}_{agent_name}_evolution_{army1_name}_vs_{army2_name}_{board_name}"

    # Use a consistent base directory, create specific experiment folder inside
    base_output_dir = output_dir / "evolution_analysis"  # Base directory
    output_base_dir = base_output_dir / experiment_name  # Specific experiment folder
    output_base_dir.mkdir(parents=True, exist_ok=True)

    evo_data_dir = output_base_dir / "evolution_data_raw"
    evo_data_dir.mkdir(exist_ok=True)
    plots_dir = output_base_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    logs_dir = output_base_dir / "logs"
    logs_dir.mkdir(exist_ok=True)
    results_dir = output_base_dir / "results"
    results_dir.mkdir(exist_ok=True)

    # General Setup
    num_simulations = args_dict['num_simulations']
    deterministic = args_dict['deterministic']
    opponent_agent_type = args_dict['opponent']
    time_limit_ms = args_dict['time_limit_ms']

    # Select Agent Class
    # (Need to import all possible agent classes)
    agent_classes_map = {"RHEAAgent": RHEAAgent, "EAAgent": EAAgent}  # Map names to classes
    agent_to_analyze_class = agent_classes_map.get(args_dict['agent_class'])
    if not agent_to_analyze_class:
        print(f"Unknown agent '{args_dict['agent_class']}'. Options: {list(agent_classes_map.keys())}")
        sys.exit(1)

    # Select Opponent Agent
    opponent_agent_class = OSLAAgent  # Default
    if args_dict['opponent'] == "GreedyAgent":
        opponent_agent_class = GreedyAgent
    elif args_dict['opponent'] == "RandomAgent":
        opponent_agent_class = UniformRandomAgent
    print(f"Analyzing Agent: {agent_to_analyze_class.__name__}")
    print(f"Opponent Agent: {opponent_agent_class.__name__}")

    # Agent Configuration
    eval_config = SFPEvaluationConfig(time_limit_ms=time_limit_ms)
    agent_config = None
    if agent_to_analyze_class == RHEAAgent:
        agent_config = RHEAConfig(
            population_size=args_dict['population_size'],
            generations=args_dict['generations'],
            horizon=args_dict['horizon'],
            evaluation_config=eval_config,
            # other relevant defaults for RHEAConfig
            tournament_size=3, elitism=10, crossover_rate=0.7, mutation_rate=0.1,
            crossover_operator='uniform', sampling_bias=0.8, diversity_factor=0.01,
            opponent_agent=opponent_agent_class()
        )
        print(f"RHEA Config: Pop={agent_config.population_size}, Gens={agent_config.generations}, "
              f"Horizon={agent_config.horizon}, TimeLimit={time_limit_ms}ms")
    elif agent_to_analyze_class == EAAgent:
        from warbringers.agents.ea_agent import EAConfig
        agent_config = EAConfig(
            population_size=args_dict['population_size'],
            generations=args_dict['generations'],
            evaluation_config=eval_config,
            # other relevant defaults for EAConfig
            tournament_size=3, elitism=5, crossover_rate=0.7, mutation_rate=0.1,
            crossover_operator='uniform', sampling_bias=0.8, diversity_factor=0.01
        )
        print(f"EA Config: Pop={agent_config.population_size}, Gens={agent_config.generations}, "
              f"TimeLimit={time_limit_ms}ms")
    else:
        print(f"Evolution analysis not configured for agent type {agent_to_analyze_class.__name__}")

    # Load Game Resources
    print("Loading warbringers resources...")
    army_manager = ArmyManager()
    try:
        # Define project structure relative paths if config.py doesn't exist or is elsewhere
        if 'config' not in sys.modules:
            local_data_dir = project_root / "data"
        else:
            local_data_dir = DATA_DIR

        factions = ["army_index_elves.json", "army_index_humans.json", "army_index_orcs.json", "army_index_undead.json"]

        for faction in factions:
            faction_file = local_data_dir / faction
            if not faction_file.exists(): raise FileNotFoundError(f"Faction file not found: {faction_file}")
            army_manager.load_faction_units_from_json(faction_file)

        army_list_1_file = local_data_dir / args_dict['army_list_1']
        army_list_2_file = local_data_dir / args_dict['army_list_2']

        if not army_list_1_file.exists(): raise FileNotFoundError(f"Army list 1 not found: {army_list_1_file}")
        if not army_list_2_file.exists(): raise FileNotFoundError(f"Army list 2 not found: {army_list_2_file}")


        army_list_1 = army_manager.load_army_list_from_json(army_list_1_file)
        # Clone army list 2 to ensure independence if using the same file
        if army_list_1_file == army_list_2_file:
            army_list_2 = army_manager.clone_army_list(army_list_1)
        else:
            army_list_2 = army_manager.load_army_list_from_json(army_list_2_file)


    except FileNotFoundError as e:
        print(f"Error loading resources: {e}. Please check paths.")
        return
    except Exception as e:
        print(f"Unexpected error loading resources: {e}")
        return

    # Simulation Loop
    all_sim_evo_data = []
    all_sim_game_stats = []

    for i in range(num_simulations):
        print(f"\n--- Starting Simulation {i + 1}/{num_simulations}")
        start_sim_time = time.time()

        # Create NEW agents and players for this simulation
        # Important: Pass the specific config object
        sim_agent_to_analyze = agent_to_analyze_class(deterministic=deterministic, config=copy.deepcopy(agent_config))
        sim_opponent_agent = opponent_agent_class()  # Create fresh opponent

        # Crucial: Deep copy army lists for true independence between simulations
        current_army_list_1 = army_manager.clone_army_list(army_list_1)
        current_army_list_2 = army_manager.clone_army_list(army_list_2)

        # To assess the agent's tactical responsiveness, experiments were configured with the EA/RHEA agent acting as
        # the second player, thereby encountering a fitness landscape shaped by the opponent's preceding turn
        p1 = Player(current_army_list_1, 0, agent=sim_opponent_agent)
        p2 = Player(current_army_list_2, 1, agent=sim_agent_to_analyze)


        current_stats = GameStats()
        fm = ForwardModel(combat_manager=DeterministicCombatManager()) if deterministic else ForwardModel()

        board_file = local_data_dir / args_dict['board']
        if not board_file.exists(): raise FileNotFoundError(f"Board file not found: {board_file}")
        current_board = Board.load_from_json(board_file)  # Reload board for clean state

        game_manager = GameManager([p1, p2], current_board, forward_model=fm, stats_collector=current_stats)

        # Configure Logging
        GameLogger.set_log_level(LogLevel.NORMAL)  # Reduce verbosity unless debugging
        log_file = logs_dir / f"game_sim_{i + 1}.log"
        GameLogger.set_log_file(str(log_file))
        GameLogger.set_silent_mode(True)

        # Run Simulation
        try:
            # Record final warbringers state info AFTER warbringers ends
            results = game_manager.play_game()
            winner = game_manager.get_player_by_team(results['winner'])

            scores = results['scores']
            current_stats.record_winner(winner.team if winner else None)

            for team, score in scores.items():
                current_stats.record_scores(team, score)
            current_stats.record_turn_count(game_manager.game_state.turn)


        except Exception as e:
            print(f"ERROR during simulation {i + 1}: {e}")
            import traceback
            traceback.print_exc()
            # Optionally: Save partial stats or skip this sim's data

        GameLogger.set_silent_mode(False)
        GameLogger.close_log_file()

        # Post-Simulation Data Collection
        if hasattr(sim_agent_to_analyze, 'get_evolution_data'):
            evo_data = sim_agent_to_analyze.get_evolution_data()
            if evo_data:
                all_sim_evo_data.append(evo_data)  # Append the dict directly
                evo_file = evo_data_dir / f"evo_data_sim_{i + 1}.json"
                if save_to_json(evo_data, evo_file):
                    print(f"Evolution data for Sim {i + 1} saved to {evo_file}")
            else:
                print(f"No evolution data retrieved for Sim {i + 1}")

        # Export orders log from the instance
        orders_log_file = logs_dir / f"orders_log_sim_{i + 1}.txt"

        # Pass game_manager to provide context for unit names if needed by export_orders_log
        current_stats.export_orders_log(str(orders_log_file), game_manager)

        # Get and store warbringers stats dict
        sim_stats_dict = current_stats.get_state()
        all_sim_game_stats.append(sim_stats_dict)

        # Save individual stats dict
        stats_file = logs_dir / f"stats_sim_{i + 1}.json"
        save_to_json(sim_stats_dict, stats_file)

        print(f"--- Simulation {i + 1} completed in {time.time() - start_sim_time:.2f}s")

    # AGGREGATED ANALYSIS AND VISUALIZATION
    print("\n--- Aggregated Evolution Analysis")
    if all_sim_evo_data:
        aggregated_evo_results = aggregate_evolution_data(all_sim_evo_data, agent_config.generations)
        agg_evo_file = results_dir / "aggregated_evolution_analysis.json"
        if save_to_json(aggregated_evo_results, agg_evo_file):
            print(f"Aggregated evolution analysis saved to {agg_evo_file}")

        # Generate plots (passing agent config)
        plot_evolution_analysis(aggregated_evo_results, plots_dir, agent_config, num_simulations, time_limit_ms)
        print(f"Evolution analysis plots saved to {plots_dir}")
    else:
        print("No evolution data collected to aggregate or plot.")

    # Aggregated Game Results Analysis
    print("\n--- Aggregated Game Results Analysis")
    if all_sim_game_stats:
        game_results = analyze_simulations(all_sim_game_stats)  # Use standalone function
        print("Aggregated Game Results:")
        if game_results and 'win_rates' in game_results and len(game_results['win_rates']) > 1:
            print(f"  Win Rate ({opponent_agent_class.__name__}): {game_results['win_rates'][0]:.2f}%")
            print(f"  Win Rate ({agent_to_analyze_class.__name__}): {game_results['win_rates'][1]:.2f}%")
            print(f"  Draw Rate: {game_results.get('draw_rate', 0):.2f}%")
            print(f"  Avg Turns: {game_results.get('average_turns', 0):.1f}")
            print(f"  Avg Points ({opponent_agent_class.__name__}): {game_results['average_points'][0]:.2f} +/- {game_results['points_std'][0]:.2f}")
            print(f"  Avg Points ({agent_to_analyze_class.__name__}): {game_results['average_points'][1]:.2f} +/- {game_results['points_std'][1]:.2f}")
        else:
            print("  Could not calculate aggregated warbringers results properly.")

        # Save aggregated warbringers results
        agg_game_results_file = results_dir / "aggregated_game_results.json"
        if save_to_json(game_results, agg_game_results_file):
            print(f"Aggregated warbringers results saved to {agg_game_results_file}")
    else:
        print("No warbringers stats collected to analyze.")

    print(f"\nAnalysis complete. Outputs in: {output_base_dir}")


# Entry Point
if __name__ == "__main__":
    # Define Argument Parser
    parser = argparse.ArgumentParser(description="Run RHEA/EA evolution analysis experiments.")
    parser.add_argument('--experiment_name', type=str, default="",
                        help="Name for the experiment folder (can be empty).")
    #parser.add_argument('--agent_class', type=str, default="EAAgent", choices=["RHEAAgent", "EAAgent"], help="Agent class to analyze.")
    parser.add_argument('--agent_class', type=str, default="RHEAAgent", choices=["RHEAAgent", "EAAgent"], help="Agent class to analyze.")
    parser.add_argument('--num_simulations', type=int, default=10, help="Number of simulations to run.")
    parser.add_argument('--population_size', type=int, default=100, help="Population size for the evolutionary agent.")
    parser.add_argument('--generations', type=int, default=20,
                        help="Maximum generations per turn for the evolutionary agent.")
    parser.add_argument('--horizon', type=int, default=2, help="Planning horizon (RHEA only).")
    parser.add_argument('--time_limit_ms', type=int, default=10000,
                        help="Time limit per agent decision in milliseconds.")
    parser.add_argument('--deterministic', action='store_true', default=False,
                        help="Use deterministic combat simulation.")
    parser.add_argument('--opponent', type=str, default="OSLAAgent",
                        choices=["OSLAAgent", "GreedyAgent", "RandomAgent"], help="Opponent agent type.")
    parser.add_argument('--army_list_1', type=str, default="army_list_elves1.json",
                        help="Agent's army list JSON file (relative to data dir).")
    parser.add_argument('--army_list_2', type=str, default="army_list_elves1.json",
                        help="Opponent's army list JSON file (relative to data dir).")
    parser.add_argument('--board', type=str, default="board1.json", help="Board JSON file (relative to data dir).")

    # Parse arguments
    args = parser.parse_args()

    # Run main function with parsed arguments as a dictionary
    main(vars(args))
