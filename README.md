# Warbringers.py

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Warbringers.py** is a Python-based wargame simulation framework designed for analyzing and comparing Artificial Intelligence (AI) strategies in multi-action, stochastic, adversarial scenarios. This project was developed as part of a Master's Thesis in Computational Engineering and Mathematics at the Universitat Oberta de Catalunya (UOC).

The framework simulates tactical battles where multiple units concurrently perform actions such as moving, fighting, or shooting, influenced by terrain modifiers and positional advantages. It provides a platform for evaluating the effectiveness and trade-offs of various AI algorithms, particularly Statistical Forward Planning (SFP) methods, under constraints characteristic of complex wargames, such as large action spaces and limited decision time.

## Features

*   **Turn-Based Wargame Simulator:** Core engine simulating 2-player tactical battles with key mechanics inspired by tabletop wargames like Kings of War and Warhammer.
*   **Multi-Action System:** Units can perform multiple atomic actions (move, shoot, charge, halt) within a single turn, leading to a rich combinatorial action space.
*   **Stochastic Elements:** Incorporates dice rolls for combat resolution and morale (nerve) tests.
*   **Deterministic Mode:** Supports deterministic combat resolution for testing and certain AI simulation needs.
*   **Diverse AI Agents Implemented:**
    *   Baseline Agents: Uniform Random, Biased Random, Greedy.
    *   One-Step Lookahead (OSLA): Simple, Multi-Action, Anytime variants.
    *   Monte Carlo Tree Search (MCTS): Sampling MCTS, Progressive Widening MCTS.
    *   Evolutionary Algorithms: Evolutionary Algorithm (EA/OEP), Rolling Horizon Evolutionary Algorithm (RHEA).
*   **Modular Evaluation Strategies:** Pluggable heuristic functions (`DomainEvaluationStrategy`, `TacticalAdvantageEvaluationStrategy`) to assess game states.
*   **Configurable Scenarios:** JSON-based map definitions and army lists.
*   **Experimentation & Analysis Tools:**
    *   Scripts for running head-to-head agent matchups (`simulations/agent_vs_agent.py`).
    *   Scripts for comprehensive statistical experiments and round-robin tournaments (`simulations/statistic_experiments.py`).
    *   Scripts for detailed analysis of evolutionary agent performance (`simulations/evolution_analysis.py`).
    *   Data logging (`GameLogger`) and statistics collection (`GameStats`).
*   **ASCII Visualization:** Simple console-based rendering for observing game flow and debugging.

## Project Structure

```
warbringers/
├── data/                    # JSON files for army indexes, army lists, and board configurations
├── game/                    # Core game logic
│   ├── agents/              # AI agent implementations and evaluation strategies
│   ├── combat/              # Combat resolution mechanics
│   ├── core/                # Core game components (Board, GameState, Unit, Player, etc.)
│   ├── rules/               # Game rules, army management, special rules
│   ├── utils/               # Utility classes (Logger, Stats, ColorManager)
│   └── visualization/       # Visualization components
├── simulations/             # Scripts for running experiments and analysis
├── tests/                   # Unit tests (not included in provided files but good practice)
├── out/                     # Default output directory for experiment results and logs
├── config.py                # Project-level configuration (paths)
├── requirements.txt         # Python dependencies
├── README.md                # This file
└── LICENSE                  # MIT License file
```
*(Note: `minimal.py` has been moved to an `examples/` directory in this suggested structure for clarity. If it's elsewhere, adjust the path below.)*

## Getting Started

### Prerequisites

*   Python 3.12 or higher
*   `pip` for installing dependencies

### Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/XavierGaro/Warbringers.py.git
    cd Warbringers.py
    ```
2.  Install the required Python packages:
    ```bash
    pip install -r requirements.txt
    ```
    The `config.py` script automatically sets up necessary paths when imported.

## Usage

The primary way to interact with Warbringers.py for research is through the provided simulation scripts located in the `simulations/` directory.

### 1. Single Game Simulation (`agent_vs_agent.py`)

This script allows you to run a single game between two specified agents with detailed console output.

**Example:**
```bash
python simulations/agent_vs_agent.py --agent1 GreedyAgent --agent2 RHEAAgent --board data/board_symmetrical.json --army_list1 data/army_list_elves1.json --time_limit_ms 1000 --log_level NORMAL
```

*   Use `python simulations/agent_vs_agent.py --help` to see all available options, including agent configuration via YAML files.
*   Agent configurations allow fine-tuning parameters for SFP agents (see `Appendix E` in the thesis or example YAMLs).

### 2. Statistical Experiments (`statistic_experiments.py`)

This script is designed for running batch simulations (e.g., round-robin tournaments) between multiple agents to gather performance statistics. It's typically configured directly within the script for complex setups.

**To run:**
```bash
python simulations/statistic_experiments.py
```
*   Modify the script to define the agents, maps, army lists, number of simulations, and time limits for your experiment.
*   Outputs (summaries, logs, plots) will be saved to a subdirectory within `out/experiments/`.

### 3. Evolution Analysis (`evolution_analysis.py`)

This script is tailored for in-depth analysis of the internal evolutionary dynamics of EA and RHEA agents.

**Example:**
```bash
python simulations/evolution_analysis.py --agent_class RHEAAgent --num_simulations 10 --time_limit_ms 1000 --opponent GreedyAgent --board data/board_symmetrical.json --army_list_1 data/army_list_elves1.json --army_list_2 data/army_list_elves1.json
```
*   Use `python simulations/evolution_analysis.py --help` for all options.
*   Outputs related to fitness evolution, convergence, etc., will be saved to a subdirectory within `out/evolution_analysis/`.

### Minimal Programmatic Example

For a basic example of how to set up and run a game programmatically using the core library components, please refer to the `examples/minimal.py` script. It demonstrates:
*   Loading a board and army lists.
*   Instantiating players with simple agents (e.g., `BiasedRandomAgent`, `GreedyAgent`).
*   Setting up the `GameManager`.
*   Running a single game and printing a summary.

## Implemented AI Agents

*   `UniformRandomAgent`: Selects actions uniformly at random.
*   `BiasedRandomAgent`: Random selection with heuristic bias for movement.
*   `GreedyAgent`: Myopic, deterministic rule-based selection.
*   `OSLAAgent`: Simple One-Step Lookahead evaluating atomic actions.
*   `OSLAMultiAgent`: OSLA evaluating all valid full turn-plans (can be exhaustive).
*   `OSLAAnytimeAgent`: OSLA that samples/evaluates turn-plans within a time limit.
*   `EAAgent`: Evolutionary Algorithm optimizing a single turn-plan (Online Evolutionary Planning).
*   `RHEAAgent`: Rolling Horizon Evolutionary Algorithm planning over a multi-turn horizon.
*   `SamplingMCTSAgent`: Monte Carlo Tree Search with fixed sampling at expansion.
*   `ProgressiveWideningMCTSAgent`: MCTS with Progressive Widening for dynamic action exploration.

## Evaluation Strategies

*   `DomainEvaluationStrategy`: Faster, higher-level heuristic focusing on material and broad spatial control.
*   `TacticalAdvantageEvaluationStrategy`: More detailed, rule-aware heuristic considering charge potential, LoS, cover, unit status, etc.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

The accompanying Master's Thesis document is licensed under a Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License.

## Author

Xavier Garcia Rodríguez (xgarciarod@uoc.edu)

## Acknowledgments

*   Universitat Oberta de Catalunya (UOC)
*   Tutor: Raúl Montoliu Colás
*   Professor: Joan M. Núñez