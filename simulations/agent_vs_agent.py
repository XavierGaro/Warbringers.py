import argparse
import os
import sys
from pathlib import Path

import yaml

from warbringers.visualization.board_renderer_ascii import BoardRendererAscii

# Add project root to path
script_dir = Path(os.path.dirname(os.path.abspath(__file__)))
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

# Import all warbringers modules after adding project root to path
from warbringers.combat.combat_manager import CombatManager
from warbringers.agents.EvaluationStrategies.DomainEvaluationStrategy import DomainEvaluationStrategy
from warbringers.agents.EvaluationStrategies.TacticalAdvantageEvaluationStrategy import TacticalAdvantageEvaluationStrategy
from warbringers.agents.uniform_random_agent import UniformRandomAgent
from warbringers.agents.biased_random_agent import BiasedRandomAgent
from warbringers.agents.greedy_agent import GreedyAgent
from warbringers.agents.osla_agent import OSLAAgent, OSLAConfig
from warbringers.agents.osla_multi_agent import OSLAMultiAgent, OSLAMultiConfig
from warbringers.agents.osla_anytime_agent import OSLAAnytimeAgent, OSLAAnytimeConfig
from warbringers.agents.ea_agent import EAAgent, EAConfig
from warbringers.agents.rhea_agent import RHEAAgent, RHEAConfig
from warbringers.agents.sampling_mcts_agent import SamplingMCTSAgent, SamplingMCTSConfig
from warbringers.agents.progressive_widening_mcts_agent import ProgressiveWideningMCTSAgent, ProgressiveWideningMCTSConfig
from warbringers.agents.sfp_agent import SFPAgent, SFPEvaluationConfig

# Import evaluation strategy classes directly

from warbringers.combat import DeterministicCombatManager
from warbringers.core.forward_model import ForwardModel
from warbringers.utils.game_stats import GameStats

from warbringers.rules.army_manager import ArmyManager
from warbringers.core.board import Board
from warbringers.utils.game_logger import GameLogger, LogLevel
from warbringers.core.player import Player
from warbringers.core.game_manager import GameManager

# Mapping of evaluation strategy names to actual classes
EVALUATION_STRATEGY_MAP = {
    "DomainEvaluationStrategy": DomainEvaluationStrategy,
    "TacticalAdvantageEvaluationStrategy": TacticalAdvantageEvaluationStrategy
}

def get_agent_class(agent_name):
    """
    Get agent class from string name.
    
    Args:
        agent_name: String identifier for the agent
        
    Returns:
        Class reference to the agent
        
    Raises:
        ValueError: If agent name is not recognized
    """
    # Define mapping of agent names to classes
    agent_classes = {
        "random": UniformRandomAgent,
        "biased_random": BiasedRandomAgent,
        "greedy": GreedyAgent,
        "osla": OSLAAgent,
        "osla_multi": OSLAMultiAgent,
        "osla_anytime": OSLAAnytimeAgent,
        "ea": EAAgent,
        "rhea": RHEAAgent,
        "mcts": SamplingMCTSAgent,
        "pw_mcts": ProgressiveWideningMCTSAgent
    }
    
    # Add full class names (to support configs specifying the exact class name)
    agent_classes.update({
        "UniformRandomAgent": UniformRandomAgent,
        "BiasedRandomAgent": BiasedRandomAgent,
        "GreedyAgent": GreedyAgent,
        "OSLAAgent": OSLAAgent,
        "OSLAMultiAgent": OSLAMultiAgent,
        "OSLAAnytimeAgent": OSLAAnytimeAgent,
        "EAAgent": EAAgent,
        "RHEAAgent": RHEAAgent,
        "SamplingMCTSAgent": SamplingMCTSAgent,
        "ProgressiveWideningMCTSAgent": ProgressiveWideningMCTSAgent
    })
    
    # Try exact match first
    if agent_name in agent_classes:
        return agent_classes[agent_name]
    
    # Try case-insensitive match next
    agent_name_lower = agent_name.lower()
    for name, agent_class in agent_classes.items():
        if name.lower() == agent_name_lower:
            return agent_class
            
    # If no match found, raise error
    raise ValueError(f"Unknown agent: {agent_name}. Available agents: {', '.join(sorted(set(agent_classes.keys())))}")


def create_config_instance(agent_class, loaded_config_dict, time_limit_ms):
    """Creates the specific config instance for an agent, merging YAML data.

    Args:
        agent_class: The class of the agent.
        loaded_config_dict: Dictionary loaded from YAML (can be empty).
        time_limit_ms: Time limit from command line.

    Returns:
        The final configuration object (e.g., RHEAConfig, SFPEvaluationConfig, None).
    """
    
    ConfigClass = None
    is_sfp_based = issubclass(agent_class, SFPAgent)

    # 1. Determine the specific Config Class
    if agent_class is EAAgent: ConfigClass = EAConfig
    elif agent_class is RHEAAgent: ConfigClass = RHEAConfig
    elif agent_class is SamplingMCTSAgent: ConfigClass = SamplingMCTSConfig
    elif agent_class is ProgressiveWideningMCTSAgent: ConfigClass = ProgressiveWideningMCTSConfig
    elif agent_class is OSLAAgent: ConfigClass = OSLAConfig
    elif agent_class is OSLAMultiAgent: ConfigClass = OSLAMultiConfig
    elif agent_class is OSLAAnytimeAgent: ConfigClass = OSLAAnytimeConfig
    elif is_sfp_based:
         ConfigClass = SFPEvaluationConfig
    else:
         return None

    # Handle random agents with different config structure
    if agent_class in [UniformRandomAgent, BiasedRandomAgent]:
        config_key = 'uniform_random_config' if agent_class is UniformRandomAgent else 'biased_random_config'
        seed = None
        
        # Extract seed from config if it exists
        if loaded_config_dict and config_key in loaded_config_dict:
            seed = loaded_config_dict[config_key].get('seed')
        
        return seed  # Just return the seed value for these agents
    
    # 2. Create Default Configuration Instance
    try:
        default_config = ConfigClass()
    except Exception as e:
        print(f"Error creating default config instance for {ConfigClass.__name__}: {e}")
        if is_sfp_based:
             print("Falling back to default SFPEvaluationConfig.")
             default_config = SFPEvaluationConfig()
        else:
             return None
    
    # Debug: Show the loaded config dict
    #print(f"Loaded config for {agent_class.__name__}:", loaded_config_dict)
    
    # Skip merging if no custom config provided
    if not loaded_config_dict:
        # Special handling for config objects that need an evaluation_strategy
        if hasattr(default_config, 'evaluation_strategy_name'):
            strategy_name = getattr(default_config, 'evaluation_strategy_name', 'DomainEvaluationStrategy')
            strategy_class = EVALUATION_STRATEGY_MAP.get(strategy_name, DomainEvaluationStrategy)
            setattr(default_config, 'evaluation_strategy', strategy_class())
            
        # Always ensure time_limit_ms is set
        _set_time_limit(default_config, time_limit_ms)
        return default_config
        
    # Fix RHEA special case - needs evaluation_strategy object
    if agent_class is RHEAAgent:
        # Direct creation with evaluation_strategy properly set
        eval_strategy_name = loaded_config_dict.get('rhea_config', {}).get('evaluation_strategy_name', 'DomainEvaluationStrategy')
        strategy_class = EVALUATION_STRATEGY_MAP.get(eval_strategy_name, DomainEvaluationStrategy)
        
        # Create a config instance with defaults
        config = RHEAConfig()
        
        # Update with values from loaded_config_dict
        if 'rhea_config' in loaded_config_dict:
            rhea_config = loaded_config_dict['rhea_config']
            for key, value in rhea_config.items():
                if hasattr(config, key) and key != 'evaluation_strategy_name':
                    # Copy simple values directly
                    if not isinstance(value, dict):
                        setattr(config, key, value)
                    
        # Always set evaluation_strategy object and time_limit
        config.evaluation_strategy = strategy_class()
        
        # Set time limit in the SFP config or evaluation_config
        _set_time_limit(config, time_limit_ms)
        return config
    
    # Fix MCTS special case (similar to RHEA)
    if agent_class in [SamplingMCTSAgent, ProgressiveWideningMCTSAgent]:
        # Which config class to use
        if agent_class is SamplingMCTSAgent:
            config = SamplingMCTSConfig()
        else:
            config = ProgressiveWideningMCTSConfig()
            
        # Get eval strategy from config
        eval_strategy_name = loaded_config_dict.get('mcts_config', {}).get('evaluation_strategy_name', 'DomainEvaluationStrategy')
        strategy_class = EVALUATION_STRATEGY_MAP.get(eval_strategy_name, DomainEvaluationStrategy)
        
        # Update with values from loaded_config_dict
        if 'mcts_config' in loaded_config_dict:
            mcts_config = loaded_config_dict['mcts_config']
            for key, value in mcts_config.items():
                if hasattr(config, key) and key != 'evaluation_strategy_name':
                    # Copy simple values directly
                    if not isinstance(value, dict):
                        setattr(config, key, value)
                    # Handle SFP config if it's a dict
                    elif key == 'sfp_config' and hasattr(config, key):
                        sfp_config = getattr(config, key)
                        for sfp_key, sfp_value in value.items():
                            if hasattr(sfp_config, sfp_key):
                                setattr(sfp_config, sfp_key, sfp_value)
        
        # Always set evaluation_strategy object
        config.evaluation_strategy = strategy_class()
        
        # Set time limit in the SFP config
        _set_time_limit(config, time_limit_ms)
        return config
        
    # For EA agent - similar to above
    if agent_class is EAAgent:
        config = EAConfig()
        
        # Get eval strategy from config
        eval_strategy_name = loaded_config_dict.get('ea_config', {}).get('evaluation_strategy_name', 'DomainEvaluationStrategy')
        strategy_class = EVALUATION_STRATEGY_MAP.get(eval_strategy_name, DomainEvaluationStrategy)
        
        # Update with values from loaded_config_dict
        if 'ea_config' in loaded_config_dict:
            ea_config = loaded_config_dict['ea_config']
            for key, value in ea_config.items():
                if hasattr(config, key) and key != 'evaluation_strategy_name':
                    # Copy simple values directly
                    if not isinstance(value, dict):
                        setattr(config, key, value)
                    # Handle SFP config if it's a dict
                    elif key == 'sfp_config' and hasattr(config, key):
                        sfp_config = getattr(config, key)
                        for sfp_key, sfp_value in value.items():
                            if hasattr(sfp_config, sfp_key):
                                setattr(sfp_config, sfp_key, sfp_value)
                                
        # Set evaluation_strategy object
        config.evaluation_strategy = strategy_class()
        
        # Set time limit
        _set_time_limit(config, time_limit_ms)
        return config
        
    # For OSLA variants - create the appropriate config with SFPEvaluationConfig inside
    if agent_class in [OSLAAgent, OSLAMultiAgent, OSLAAnytimeAgent]:
        # Create an SFPEvaluationConfig first
        sfp_config = SFPEvaluationConfig()
        
        # Update from loaded config if available
        if 'sfp_config' in loaded_config_dict:
            loaded_sfp_config = loaded_config_dict['sfp_config']
            for key, value in loaded_sfp_config.items():
                if hasattr(sfp_config, key):
                    setattr(sfp_config, key, value)
        
        # Set time limit in the SFPEvaluationConfig
        sfp_config.time_limit_ms = time_limit_ms
        
        # Create the appropriate OSLA config with the SFPEvaluationConfig
        if agent_class is OSLAAgent:
            config = OSLAConfig(evaluation_config=sfp_config)
        elif agent_class is OSLAMultiAgent:
            config = OSLAMultiConfig(evaluation_config=sfp_config)
            
            # Update OSLAMulti specific parameters if provided
            if 'osla_multi_config' in loaded_config_dict:
                multi_config = loaded_config_dict['osla_multi_config']
                for key, value in multi_config.items():
                    if hasattr(config, key):
                        setattr(config, key, value)
        else:  # OSLAAnytimeAgent
            config = OSLAAnytimeConfig(evaluation_config=sfp_config)
            
            # Update OSLAAnytime specific parameters if provided
            if 'osla_anytime_config' in loaded_config_dict:
                anytime_config = loaded_config_dict['osla_anytime_config']
                for key, value in anytime_config.items():
                    if hasattr(config, key):
                        setattr(config, key, value)
        
        return config
    
    # Default case - we shouldn't normally get here with our agent coverage
    print("Using default configuration for unrecognized agent class:", agent_class.__name__)
    if is_sfp_based:
        config = SFPEvaluationConfig(time_limit_ms=time_limit_ms)
        return config
    return None


def _set_time_limit(config_obj, time_limit_ms):
    """Helper to set time_limit_ms in the right place based on config structure"""
    if isinstance(config_obj, SFPEvaluationConfig):
        config_obj.time_limit_ms = time_limit_ms
    elif hasattr(config_obj, 'evaluation_config') and isinstance(getattr(config_obj, 'evaluation_config', None), SFPEvaluationConfig):
        config_obj.evaluation_config.time_limit_ms = time_limit_ms
    elif hasattr(config_obj, 'sfp_config') and isinstance(getattr(config_obj, 'sfp_config', None), SFPEvaluationConfig):
        config_obj.sfp_config.time_limit_ms = time_limit_ms


def load_config_from_yaml(yaml_path):
    """Loads agent type and config dict from a YAML file.

    Args:
        yaml_path: Path to the YAML configuration file.

    Returns:
        tuple: (agent_type_str, config_dict) or (None, None) if not specified.
    
    Raises:
        FileNotFoundError: If the specified YAML file doesn't exist.
        yaml.YAMLError: If the YAML file is invalid.
    """
    if not yaml_path:
        return None, None
    
    # Check multiple locations for the config file
    # 1. First try the exact path as specified (might be absolute)
    # 2. Try in the current directory
    # 3. Try in the project root
    potential_paths = [
        Path(yaml_path),  # Exact path as specified
        Path.cwd() / yaml_path,  # Current working directory
        project_root / yaml_path  # Project root
    ]
    
    found_path = None
    for path in potential_paths:
        if path.exists():
            found_path = path
            break
    
    if not found_path:
        raise FileNotFoundError(f"Config file not found: {yaml_path}. Checked in current directory and project root.")

    try:
        with open(found_path, 'r') as f:
            loaded_data = yaml.safe_load(f)
            if not isinstance(loaded_data, dict):
                raise ValueError(f"Error: YAML file {found_path} does not contain a dictionary.")

            agent_type_str = loaded_data.get('agent_type')
            if not agent_type_str:
                raise ValueError(f"Error: 'agent_type' key missing in config file {found_path}.")

            # Find the main config key (e.g., 'rhea_config', 'ea_config')
            # Assumes only one such key exists besides 'agent_type'
            config_dict = None
            for key, value in loaded_data.items():
                if key != 'agent_type' and isinstance(value, dict):
                    config_dict = value
                    break # Use the first config dictionary found
            
            if config_dict is None:
                 config_dict = {} # Allow empty config if only agent_type is present

            return agent_type_str, config_dict

    except FileNotFoundError:
        raise FileNotFoundError(f"Config file not found: {found_path}")
    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"Error parsing YAML file {found_path}: {e}")
    except Exception as e:
        raise Exception(f"Error loading config file {found_path}: {e}")


def run_simulation(agent1_name, agent2_name, board_file, army_list1_file, army_list2_file=None,
                   time_limit_ms=100, deterministic=False, log_level:LogLevel=LogLevel.NORMAL,
                   config1_path=None, config2_path=None):
    """
    Run a single battle simulation between two agents.
    
    Args:
        agent1_name: Name of the first agent (fallback)
        agent2_name: Name of the second agent (fallback)
        board_file: Path to board JSON file
        army_list1_file: Path to army list 1 JSON file
        army_list2_file: Path to army list 2 JSON file (optional)
        time_limit_ms: Time limit for agents in milliseconds
        deterministic: Whether to use deterministic combat
        log_level: Logging level
        config1_path: Path to YAML config for agent 1 (optional)
        config2_path: Path to YAML config for agent 2 (optional)
    
    Returns:
        GameStats: Statistics from the simulation
        
    Raises:
        FileNotFoundError: If a specified configuration file, board file or army list is not found
        ValueError: If agent type is invalid or configuration is improper
    """
    
    try:
        # Determine agent types and load initial config dicts
        agent1_type_str_from_config, config1_dict = load_config_from_yaml(config1_path)
        agent2_type_str_from_config, config2_dict = load_config_from_yaml(config2_path)
    except (FileNotFoundError, yaml.YAMLError, ValueError) as e:
        print(f"Error loading configuration: {e}")
        raise

    # Use agent type from config if available, otherwise use command-line fallback
    final_agent1_name = agent1_type_str_from_config if agent1_type_str_from_config else agent1_name
    final_agent2_name = agent2_type_str_from_config if agent2_type_str_from_config else agent2_name

    print(f"Starting simulation: {final_agent1_name} vs {final_agent2_name}")
    if config1_path:
        print(f"  Loading config for Agent 1 from: {config1_path}")
        if config1_dict:
            print(f"  Config contents: {config1_dict.keys()}")
    if config2_path:
        print(f"  Loading config for Agent 2 from: {config2_path}")
        if config2_dict:
            print(f"  Config contents: {config2_dict.keys()}")
            
    # Debug: Print what agents we're going to create
    print(f"Resolving agent types: '{final_agent1_name}' and '{final_agent2_name}'")

    # Create ArmyManager and load faction
    army_manager = ArmyManager()
    try:
        factions = ["army_index_elves.json", "army_index_humans.json", "army_index_orcs.json", "army_index_undead.json"]
        for faction in factions:
            army_manager.load_faction_units_from_json(str(project_root / f"data/{faction}"))

    except FileNotFoundError as e:
        print(f"Error loading army faction data: {e}")
        raise
    
    # Load board
    renderer = BoardRendererAscii()
    try:
        board = Board.load_from_json(str(project_root / board_file), renderer=renderer)
    except FileNotFoundError as e:
        print(f"Error loading board file: {e}")
        raise
    
    # Load army lists
    try:
        army_list_1 = army_manager.load_army_list_from_json(str(project_root / army_list1_file))
        
        if army_list2_file:
            army_list_2 = army_manager.load_army_list_from_json(str(project_root / army_list2_file))
        else:
            army_list_2 = ArmyManager.clone_army_list(army_list_1)
    except FileNotFoundError as e:
        print(f"Error loading army list file: {e}")
        raise
    
    # Get agent classes
    try:
        agent1_class = get_agent_class(final_agent1_name)
        agent2_class = get_agent_class(final_agent2_name)
    except ValueError as e:
        print(f"Error: {e}")
        raise

    # Create final config instances
    final_config1 = create_config_instance(agent1_class, config1_dict, time_limit_ms)
    final_config2 = create_config_instance(agent2_class, config2_dict, time_limit_ms)

    # Debug: Print config types
    if final_config1:
        print(f"Created config for agent1 ({agent1_class.__name__}): {type(final_config1).__name__}")
    if final_config2:
        print(f"Created config for agent2 ({agent2_class.__name__}): {type(final_config2).__name__}")

    # Create agent instances with final configurations
    try:
        # Instantiate Agent 1
        if agent1_class in [UniformRandomAgent, BiasedRandomAgent]:
            # Random agents take a seed parameter
            agent1 = agent1_class(seed=final_config1)
        elif issubclass(agent1_class, (SFPAgent)) or agent1_class in [EAAgent, RHEAAgent, SamplingMCTSAgent, ProgressiveWideningMCTSAgent]:
            # Agents expecting config and deterministic
            if final_config1 is not None:
                 agent1 = agent1_class(deterministic=deterministic, config=final_config1)
            else:
                 print(f"Warning: Config expected for {agent1_class.__name__} but not generated. Using agent defaults.")
                 agent1 = agent1_class(deterministic=deterministic)
        else:
            # Simpler agents (Greedy) - assume they don't take config or deterministic
             agent1 = agent1_class()

        # Instantiate Agent 2 (similar logic)
        if agent2_class in [UniformRandomAgent, BiasedRandomAgent]:
            # Random agents take a seed parameter
            agent2 = agent2_class(seed=final_config2)
        elif issubclass(agent2_class, (SFPAgent)) or agent2_class in [EAAgent, RHEAAgent, SamplingMCTSAgent, ProgressiveWideningMCTSAgent]:
            # Agents expecting config and deterministic
            if final_config2 is not None:
                 agent2 = agent2_class(deterministic=deterministic, config=final_config2)
            else:
                 print(f"Warning: Config expected for {agent2_class.__name__} but not generated. Using agent defaults.")
                 agent2 = agent2_class(deterministic=deterministic)
        else:
            # Simpler agents
            agent2 = agent2_class()

    except Exception as e:
        print(f"Error instantiating agents: {e}. Check agent constructors and configurations.")
        import traceback
        traceback.print_exc() # Print full stack trace to see where it failed
        return None

    # Create players with agents
    p1 = Player(army_list_1, 0, agent=agent1)
    p2 = Player(army_list_2, 1, agent=agent2)
    
    # Create warbringers components
    stats_collector = GameStats()
    
    if deterministic:
        combat_manager = DeterministicCombatManager()
    else:
        combat_manager = CombatManager()
    
    forward_model = ForwardModel(combat_manager=combat_manager)
    
    # Create GameManager
    game = GameManager([p1, p2], board, forward_model=forward_model, stats_collector=stats_collector)
    
    # Set log level
    GameLogger.set_log_level(log_level)
    
    print(f"\n=== Starting Simulation: {agent1_class.__name__} vs {agent2_class.__name__} ===")
    
    # Run the simulation
    game_summary = game.play_game()
    
    print("Simulation completed successfully")
    
    return game.stats_collector


def main():
    """
    Main function to run the simulation from command line arguments.
    
    Parses command line arguments and starts a battle simulation between
    two specified agents.
    """
    parser = argparse.ArgumentParser(description="Run a battle simulation between two agents.")
    
    # Agent parameters
    parser.add_argument("--agent1", type=str, default="ea",
                        help="First agent type (used if --config1 is not provided)")
    
    parser.add_argument("--agent2", type=str, default="rhea",
                        help="Second agent type (used if --config2 is not provided)")

    # Configuration files
    parser.add_argument("--config1", type=str, default=None,
                        help="Path to YAML configuration file for agent 1 (optional)")
    parser.add_argument("--config2", type=str, default=None,
                        help="Path to YAML configuration file for agent 2 (optional)")

    # Game settings
    parser.add_argument("--board", type=str, default="data/board_symmetrical.json",
                        help="Path to board JSON file (relative to project root)")
    
    parser.add_argument("--army_list1", type=str, default="data/army_list_elves1.json",
                        help="Path to army list 1 JSON file (relative to project root)")
    
    parser.add_argument("--army_list2", type=str, default=None,
                        help="Path to army list 2 JSON file (relative to project root)")
    
    parser.add_argument("--time_limit_ms", type=int, default=10000,
                        help="Time limit for agents in milliseconds")

    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True,
                        help="Use deterministic combat (default: True, use --no-deterministic to disable)")
    
    parser.add_argument("--log_level", type=str, default="NORMAL",
                        choices=["DEBUG", "MINIMAL", "NORMAL", "VERBOSE"],
                        help="Logging level")
    
    args = parser.parse_args()
    
    # Convert string log level to LogLevel enum
    log_level_map: dict[str, LogLevel] = {
        "DEBUG": LogLevel.DEBUG,
        "MINIMAL": LogLevel.MINIMAL,
        "NORMAL": LogLevel.NORMAL,
        "VERBOSE": LogLevel.VERBOSE
    }
    
    log_level = log_level_map[args.log_level]

    # Run the simulation with provided arguments, including config paths
    #try:
    run_simulation(
        agent1_name=args.agent1,
        agent2_name=args.agent2,
        board_file=args.board,
        army_list1_file=args.army_list1,
        army_list2_file=args.army_list2,
        time_limit_ms=args.time_limit_ms,
        deterministic=args.deterministic,
        log_level=log_level,
        config1_path=args.config1,
        config2_path=args.config2
    )
    '''except Exception as e:
        print(f"Simulation failed: {e}")
        sys.exit(1)  # Exit with error code'''



if __name__ == "__main__":
    main() 