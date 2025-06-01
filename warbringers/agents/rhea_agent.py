import copy
import json
import random
import time
from dataclasses import dataclass, field
from typing import override

import numpy as np

from warbringers.agents import GreedyAgent
from warbringers.agents.action_generator import ActionGenerator
from warbringers.agents.agent import MeleeOrder, Agent
from warbringers.agents.sfp_agent import SFPAgent, SFPEvaluationConfig
from warbringers.core.models import Movement
from warbringers.utils.game_logger import GameLogger, LogCategory


@dataclass
class RHEAConfig:
    """Configuration for the RHEA (Rolling Horizon Evolutionary Algorithm) algorithm"""
    # Population parameters
    population_size: int = 100  # Population size
    generations: int = 20  # Number of generations

    # RHEA specific parameters
    horizon: int = 2  # Number of future turns to plan. Minimum 1


    # Selection parameters
    tournament_size: int = 3  # Tournament size for selection
    elitism: int = 10  # Number of best individuals that pass directly to the next generation

    # Genetic operator parameters
    crossover_rate: float = 0.7  # Crossover probability
    mutation_rate: float = 0.2  # Mutation probability per gene. Set to 0 to verify crossover works correctly

    # Crossover operator: 'single_point', 'two_point', 'uniform'
    crossover_operator: str = 'uniform'

    # Sampling strategy
    sampling_bias: float = 0.8  # Probability of using biased vs. uniform sampling (0.0 = always uniform, 1.0 = always biased)

    # Diversity factor to prevent premature convergence
    diversity_factor: float = 0.01  # Factor to promote diversity

    # Max number of generations without fitness improvement before stopping evolution early.
    max_generations_without_improvement = 5

    # opponent_agent: Agent = OSLAAgent()
    opponent_agent: Agent = GreedyAgent()
    #opponent_agent: Agent = None

    # Discount factor for temporal rewards
    discount_factor = 0.95

    # Evaluation configuration for SFP
    evaluation_config: SFPEvaluationConfig = field(default_factory=lambda: SFPEvaluationConfig())


class RHEAIndividual:
    """
    Individual for the RHEA (Rolling Horizon Evolutionary Algorithm).
    Represents a sequence of actions for multiple turns (horizon).
    """

    def __init__(self, horizon=2):
        """
        Initializes a RHEA individual.
        
        Args:
            horizon: Number of future turns to plan
        """
        self.horizon = horizon
        self.fitness = float('-inf')

        # Sequence of orders for each turn in the horizon
        # Each turn contains a dictionary with orders by phase
        self.sequence = []

        # Initialize structure for each turn
        for _ in range(horizon):
            self.sequence.append({
                'movement': [],
                'ranged': [],
                'melee': []
            })

    def copy(self) -> 'RHEAIndividual':
        """
        Creates a deep copy of the individual.
        
        Returns:
            New instance of RHEAIndividual with the same values
        """
        new_individual = RHEAIndividual(self.horizon)
        new_individual.fitness = self.fitness

        # Copy each turn and its orders
        for i in range(self.horizon):
            for phase in ['movement', 'ranged', 'melee']:
                # Make deep copy of orders
                new_individual.sequence[i][phase] = [order for order in self.sequence[i][phase]]

        return new_individual


class RHEAAgent(SFPAgent):
    """
    Agent based on Rolling Horizon Evolutionary Algorithm (RHEA).
    Plans sequences of actions for multiple future turns.
    """

    CHARGE_IMPORTANCE = 0.8
    HALT_IMPORTANCE = 0.05

    def __init__(self, deterministic: bool = True, config: RHEAConfig = None):
        """
        Initializes the RHEA agent.

        Args:
            deterministic: If True, a deterministic combat manager will be used for simulations
            config: Configuration for the RHEA agent
        """
        # Use the specific configuration if provided, or create a default one
        self.rhea_config = config if config is not None else RHEAConfig()

        # Initialize the base class with the evaluation configuration
        super().__init__(deterministic, self.rhea_config.evaluation_config)

        # Initialize RNG if a seed is provided
        if self.rhea_config.evaluation_config.seed is not None:
            self.rng = random.Random(self.rhea_config.evaluation_config.seed)
        else:
            self.rng = random.Random()

        # Instantiate the action generator
        self.action_generator = ActionGenerator(rng=self.rng)

        self.current_plan = None  # Current plan (updated each turn)

        self.evolution_data = {
            'turns': {}  # Structure to store evolution data by turn
        }


    @override
    def reset(self):
        """
        Resets the agent's internal state between games.
        This method is called when a new warbringers starts.
        """
        super().reset()  # Call parent class reset just in case

        # Reset current plan
        self.current_plan = None

        # Reset the seed if necessary
        if self.rhea_config.evaluation_config.seed is not None:
            self.rng.seed(self.rhea_config.evaluation_config.seed)

        # Store evolution data for analysis
        self.evolution_data = {
            'turns': {}  # Structure to store evolution data by turn
        }

        GameLogger.debug(f"[{self.__class__.__name__}]: Agent reset completed", LogCategory.AI)

    @override
    def start_turn(self):
        super().start_turn()
        GameLogger.debug(f"[{self.__class__.__name__}]: Resetting current plan for RHEA", LogCategory.AI)
        self.current_plan = None

    @override
    def get_orders(self, game_state):
        """
        Gets the orders for the current turn using RHEA.
        
        Args:
            game_state: Current warbringers state
            
        Returns:
            Dictionary with orders for each phase
        """
        # If there is no current plan or it has been completed, generate a new one
        if not self.current_plan:
            GameLogger.debug(f"[{self.__class__.__name__}]: Generating new plan with horizon {self.rhea_config.horizon}", LogCategory.AI)
            self.current_plan = self._run_rhea_planning(game_state)

        # Retrieve orders for turn 0
        if len(self.current_plan.sequence) == 0:
            orders_to_execute = {
                'movement': [],
                'ranged': [],
                'melee': []
            }
        else:
            orders_to_execute = self.current_plan.sequence[0]

        # Record order statistics
        movement_count = len(orders_to_execute['movement'])
        ranged_count = len(orders_to_execute['ranged'])
        melee_count = len(orders_to_execute['melee'])

        GameLogger.debug(f"[{self.__class__.__name__}]: Selected {movement_count} movement orders, "
                         f"{ranged_count} ranged orders, {melee_count} melee orders",
                         LogCategory.AI)

        # Invalidate the current plan to force replanning on the next turn
        GameLogger.debug(f"[{self.__class__.__name__}]: Resetting current plan for RHEA", LogCategory.AI)
        self.current_plan = None

        # Return refined orders for the first turn
        return orders_to_execute

    @override
    def get_movement_orders(self, friendly_units, enemy_units, game_state):
        """
        Required method for agent interface compatibility.
        Not directly used in RHEA, as get_orders handles all planning.
        """
        if not self.current_plan:
            self.current_plan = self._run_rhea_planning(game_state)

        return self.current_plan.sequence[0]['movement']

    @override
    def get_ranged_orders(self, friendly_units, game_state):
        """
        Required method for agent interface compatibility.
        Not directly used in RHEA, as get_orders handles all planning.
        """
        if not self.current_plan:
            self.current_plan = self._run_rhea_planning(game_state)

        return self.current_plan.sequence[0]['ranged']

    @override
    def get_melee_orders(self, friendly_units, game_state):
        """
        Required method for agent interface compatibility.
        Not directly used in RHEA, as get_orders handles all planning.
        """
        if not self.current_plan:
            self.current_plan = self._run_rhea_planning(game_state)

        return self.current_plan.sequence[0]['melee']

    def _run_rhea_planning(self, game_state):
        """
        Runs the RHEA algorithm to plan sequences of orders.
        Evolves complete sequences for the entire horizon.
        
        Args:
            game_state: Current warbringers state
            
        Returns:
            RHEAIndividual with the best sequence of orders
        """
        start_time = time.time()
        time_limit_ms = self.rhea_config.evaluation_config.time_limit_ms

        turn_evolution_data = {
            'best_fitness_per_gen': [],
            'avg_fitness_per_gen': [],
            'fitness_variance_per_gen': [],
            'population_size': self.rhea_config.population_size,
            'overall_best_fitness': -float('inf'),
            'overall_best_gen': 0,
            'total_generations': 0,
            'evaluation_count': 0,
            'convergence_reached': False
        }

        # Store a copy of the current state for simulations
        # Important: Store a copy, not a reference, to avoid modifying the original state
        self.game_state = copy.copy(game_state)

        # 1. Generate possible orders for the current turn
        GameLogger.detail(f"[{self.__class__.__name__}]: Generating orders for current turn with horizon {self.rhea_config.horizon}",
                         LogCategory.AI)
        current_orders = self._generate_orders_by_turn(game_state)

        # 2. Initialize population
        GameLogger.detail(f"[{self.__class__.__name__}]: Initializing population of size {self.rhea_config.population_size}", LogCategory.AI)
        population = self._initialize_and_evaluate_rhea_population(game_state, current_orders, start_time)

        # Fallback in case no individuals could be generated due to time constraints
        if not population:
            GameLogger.warning(
                f"[{self.__class__.__name__}]: Initial timeout prevented population generation. Creating fallback individual.",
                LogCategory.AI)

            population = self.generate_fallback_population(game_state, current_orders)

        # Update evolution data
        evaluation_count = len(population)
        turn_evolution_data['evaluation_count'] = evaluation_count

        # Record statistics of the initial population (generation 0)
        best_ind = max(population, key=lambda ind: ind.fitness)
        avg_fitness = sum(ind.fitness for ind in population) / len(population)

        # Calculate fitness variance
        fitness_values = [ind.fitness for ind in population]
        fitness_variance = np.var(fitness_values) if len(fitness_values) > 1 else 0

        turn_evolution_data['best_fitness_per_gen'].append(best_ind.fitness)
        turn_evolution_data['avg_fitness_per_gen'].append(avg_fitness)
        turn_evolution_data['fitness_variance_per_gen'].append(fitness_variance)

        # Update global best if necessary
        if best_ind.fitness > turn_evolution_data['overall_best_fitness']:
            turn_evolution_data['overall_best_fitness'] = best_ind.fitness
            turn_evolution_data['overall_best_gen'] = 0

        starting_population = len(population)

        # Get initial best fitness
        if population:
            best_individual = self._get_best_individual(population)
            best_fitness = best_individual.fitness
            GameLogger.debug(f"[{self.__class__.__name__}]: Initial best individual fitness: {best_fitness}", LogCategory.AI)

        # Convergence and time control
        generation = 0
        best_gen = 0
        generations_without_improvement = 0

        # 4. Evolve the population
        while (time.time() - start_time) * 1000 < time_limit_ms and generation < self.rhea_config.generations:
            GameLogger.debug(f"[{self.__class__.__name__}]: Evolving generation {generation + 1}/{self.rhea_config.generations}",
                             LogCategory.AI)

            generation += 1
            turn_evolution_data['total_generations'] = generation

            # Check convergence
            if self._check_convergence(
                    population) or generations_without_improvement >= self.rhea_config.max_generations_without_improvement:
                turn_evolution_data['convergence_reached'] = True
                GameLogger.detail(f"[{self.__class__.__name__}]: Algorithm converged in generation {generation}", LogCategory.AI)
                break

            # a. Select parents and create new population
            next_population = []

            # Apply elitism
            if self.rhea_config.elitism > 0:
                elite = self._get_elite(population, self.rhea_config.elitism)
                next_population.extend(elite)

            # Fill the rest of the population with offspring
            while len(next_population) < self.rhea_config.population_size:
                parent1 = self._tournament_selection(population)
                parent2 = self._tournament_selection(population)

                # Apply crossover if probability allows
                if self.rng.random() < self.rhea_config.crossover_rate:
                    child1, child2 = self._crossover(parent1, parent2)
                else:
                    child1, child2 = parent1.copy(), parent2.copy()

                # Apply mutation to complete sequences
                self._mutate(child1, current_orders, game_state)
                self._mutate(child2, current_orders, game_state)

                next_population.append(child1)
                if len(next_population) < self.rhea_config.population_size:
                    next_population.append(child2)

            # b. Evaluate new population and update with only evaluated members to
            # handle timeout properly
            next_population = self._evaluate_rhea_population(next_population, game_state, start_time)
            evaluation_count += len(next_population)
            turn_evolution_data['evaluation_count'] = evaluation_count

            # c. Replace population
            population = next_population

            # d. Check improvement. If no population, time ran out before any individuals were evaluated
            # we can ignore the generation counter because execution will end
            if population:
                current_best = self._get_best_individual(population)
                turn_evolution_data['best_fitness_per_gen'].append(current_best.fitness)

                # Update global best if necessary
                if current_best.fitness > turn_evolution_data['overall_best_fitness']:
                    turn_evolution_data['overall_best_fitness'] = current_best.fitness
                    turn_evolution_data['overall_best_gen'] = generation

                if current_best.fitness > best_fitness:
                    best_fitness = current_best.fitness
                    best_individual = current_best
                    best_gen = generation
                    generations_without_improvement = 0
                else:
                    generations_without_improvement += 1

            # Record statistics for this generation
            avg_fitness = (sum(ind.fitness for ind in population) / len(population)) if len(population) > 0 else 0

            # Calculate fitness variance
            fitness_values = [ind.fitness for ind in population]
            fitness_variance = np.var(fitness_values) if len(fitness_values) > 1 else 0

            turn_evolution_data['avg_fitness_per_gen'].append(avg_fitness)
            turn_evolution_data['fitness_variance_per_gen'].append(fitness_variance)

        # If time limit was reached
        if (time.time() - start_time) * 1000 >= time_limit_ms:
            GameLogger.detail(f"[{self.__class__.__name__}]: Time limit exceeded ({time_limit_ms} ms)", LogCategory.AI)

        # Save evolution data for this turn
        self.evolution_data['turns'][str(game_state.turn)] = turn_evolution_data

        if self.stats_collector and self.stats_collector.is_enabled():
            final_eval_count = turn_evolution_data.get('evaluation_count', 0)
            self.stats_collector.record_agent_evaluations(self.team, game_state.turn, final_eval_count)

        # Calculate final statistics
        current_avg_fitness = sum(ind.fitness for ind in population) / starting_population

        GameLogger.detail(f"[{self.__class__.__name__}]: Best = {best_individual.fitness:.2f}, "
                         f"Average = {current_avg_fitness:.2f}. Time: {(time.time() - start_time) * 1000:.0f} ms. Generations: {generation}. Individuals: {len(population)}/{starting_population}",
                         LogCategory.AI)

        # Record total generations
        GameLogger.detail(
            f"[{self.__class__.__name__}]: Best fitness found: {best_individual.fitness:.2f} in gen {best_gen} of {generation}",
            LogCategory.AI)

        return best_individual

    def _generate_orders_by_turn(self, game_state):
        """
        Generates possible orders for the current turn.
        
        Args:
            game_state: Current warbringers state
            
        Returns:
            Possible orders for the current turn
        """
        # Generate orders for the current turn
        # Orders for future turns will be generated during individual evaluation
        current_orders = self._generate_all_possible_orders(game_state)

        return current_orders

    def _generate_all_possible_orders(self, game_state):
        """
        Generates all possible orders for the current state.

        Args:
            game_state: Current warbringers state

        Returns:
            Dictionary of orders by unit and type
        """
        # Get lists of friendly and enemy units
        friendly_units, enemy_units = game_state.get_active_opponent_units(self.team)

        # Generate movement orders
        movement_orders = {}
        for unit in friendly_units:
            candidate_movement_orders = self._generate_all_possible_movement_orders(game_state, unit)
            if candidate_movement_orders:
                movement_orders[unit.id] = candidate_movement_orders

        # Generate ranged attack orders
        ranged_orders = {}
        for unit in friendly_units:
            unit = game_state.get_unit_by_id(unit.id)
            ranged_orders[unit.id] = self._generate_all_possible_ranged_orders(game_state, unit)

        # Generate melee orders
        melee_orders = {}
        for unit in friendly_units:
            unit = game_state.get_unit_by_id(unit.id)
            melee_orders[unit.id] = self._generate_all_possible_melee_orders(game_state, unit)

        return {
            'movement': movement_orders,
            'ranged': ranged_orders,
            'melee': melee_orders
        }

    def _initialize_and_evaluate_rhea_population(self, game_state, current_orders_turn0, start_time):
        """
         Initializes the population for RHEA, generating complete sequences of orders
         for each turn in the horizon through simulation.

         Args:
             game_state: Current warbringers state
             current_orders_turn0: Possible orders for the current turn
             start_time: Time when planning started

         Returns:
             List of RHEA individuals
         """
        population = []
        is_logger_silent = GameLogger.is_silent()
        GameLogger.set_silent_mode(True)
        start_init_time = time.time()
        time_limit_ms = self.rhea_config.evaluation_config.time_limit_ms

        for i in range(self.rhea_config.population_size):
            # Check for timeout
            if (time.time() - start_time) * 1000 >= time_limit_ms:
                break

            individual = RHEAIndividual(self.rhea_config.horizon)
            GameLogger.debug(f"[{self.__class__.__name__}]: Initializing individual {i + 1}/{self.rhea_config.population_size}",
                             LogCategory.AI)

            # Generate Action Sequence for the New Individual
            # We need to simulate step by step to generate the complete sequence
            temp_sim_state = self._timed_copy_state(game_state)
            temp_sim_state.other_player.agent = self.rhea_config.opponent_agent  # Ensure opponent
            if temp_sim_state.other_player.agent:
                # If there is no other_player.agent (no policy) the team won't be used
                temp_sim_state.other_player.agent.team = game_state.other_player.team

            generation_successful = True
            possible_orders_current_turn = current_orders_turn0  # Use precalculated for t=0

            for turn_idx in range(individual.horizon):
                # Check for timeout during sequence generation
                if (time.time() - start_time) * 1000 >= time_limit_ms:
                    generation_successful = False
                    break

                # 1. Generate action for THIS turn in the horizon
                turn_orders = self.action_generator.generate_action_set(
                    temp_sim_state,
                    self.team,
                    possible_orders_current_turn,
                    self.rhea_config.sampling_bias
                )
                individual.sequence[turn_idx] = turn_orders  # Store generated action

                # 2. Advance temp_sim_state with own action
                # We don't need the errors here, just the resulting state
                self.forward_model.next(temp_sim_state, turn_orders)

                # 3. Own terminal check
                if temp_sim_state.is_terminal(): break

                # 4. Switch to opponent
                self.switch_player(temp_sim_state)

                # 5. Advance temp_sim_state with opponent action
                opponent_orders = self._get_opponent_orders(temp_sim_state)
                self.forward_model.next(temp_sim_state, opponent_orders)

                # 6. Opponent terminal check
                if temp_sim_state.is_terminal(): break

                # 7. Return to original player
                self.switch_player(temp_sim_state)

                # 8. Prepare possible orders for the NEXT simulated turn
                possible_orders_current_turn = self._generate_all_possible_orders(temp_sim_state)
                # End of for turn_idx loop (sequence generation)

            if not generation_successful:
                GameLogger.debug(f"[{self.__class__.__name__}]: Timeout during sequence generation for individual {i + 1}", LogCategory.AI)
                break  # Don't try to evaluate this individual, exit main loop

            # Evaluate the Complete Individual
            # Use a NEW copy of the initial state for evaluation
            eval_sim_state = self._timed_copy_state(game_state)
            eval_sim_state.other_player.agent = self.rhea_config.opponent_agent  # Ensure opponent again
            if self.rhea_config.opponent_agent:
                eval_sim_state.other_player.agent.team = game_state.other_player.team

            # Call the simulation/evaluation function
            fitness, error_penalty, simulation_complete = self._simulate_individual(
                individual,
                eval_sim_state,
                current_orders_turn0,  # Pass precalculated t=0 orders
                start_time
            )

            # If the simulation completed (not interrupted by timeout INSIDE _simulate_individual)
            if simulation_complete:
                individual.fitness = fitness  # Already includes subtracting error_penalty
                population.append(individual)
            else:
                GameLogger.debug(f"[{self.__class__.__name__}]: Timeout during simulation/evaluation for individual {i + 1}", LogCategory.AI)
                # Don't add to population, exit main loop
                break

        GameLogger.set_silent_mode(is_logger_silent)
        GameLogger.detail(
            f"[{self.__class__.__name__}]: Initial population initialized and evaluated with {len(population)} individuals. Time: {time.time() - start_init_time:.2f} ms",
            LogCategory.AI)
        return population

    def _evaluate_rhea_population(self, population_to_evaluate, game_state, start_time):
        """
        Evaluates each individual by simulating multiple turns sequentially,
        using the orders stored in the individual's sequence.
        
        Args:
            population_to_evaluate: List of RHEA individuals to evaluate
            game_state: Current warbringers state
            start_time: Time when planning started
            
        Returns:
            List of evaluated individuals
        """
        evaluated_population = []
        is_logger_silent = GameLogger.is_silent()
        GameLogger.set_silent_mode(True)
        time_limit_ms = self.rhea_config.evaluation_config.time_limit_ms

        # We need the possible orders for turn 0 to pass to _simulate_individual
        # Let's recalculate them here to ensure independence
        current_orders_turn0 = self._generate_all_possible_orders(game_state)

        GameLogger.detail(f"[{self.__class__.__name__}]: Evaluating RHEA population ({len(population_to_evaluate)} individuals)",
                         LogCategory.AI)
        for i, individual in enumerate(population_to_evaluate):
            # Check for timeout
            if (time.time() - start_time) * 1000 >= time_limit_ms:
                break

            GameLogger.debug(f"[{self.__class__.__name__}]: Evaluating individual {i + 1}/{len(population_to_evaluate)}", LogCategory.AI)

            # Evaluate Individual
            eval_sim_state = self._timed_copy_state(game_state)  # Fresh copy of INITIAL state
            eval_sim_state.other_player.agent = self.rhea_config.opponent_agent  # Ensure opponent
            if eval_sim_state.other_player.agent:
                eval_sim_state.other_player.agent.team = game_state.other_player.team

            fitness, error_penalty, simulation_complete = self._simulate_individual(
                individual,
                eval_sim_state,
                current_orders_turn0,  # Pass t=0 orders
                start_time
            )

            # If simulation completed
            if simulation_complete:
                individual.fitness = fitness  # Assign calculated fitness
                evaluated_population.append(individual)
            else:
                GameLogger.debug(f"[{self.__class__.__name__}]: Timeout during evaluation for individual {i + 1}", LogCategory.AI)
                # If one evaluation fails due to time, the following ones will too, exit
                break

        GameLogger.set_silent_mode(is_logger_silent)
        return evaluated_population

    def _get_opponent_orders(self, game_state):
        """
        Gets opponent orders using their own agent.
        If the opponent is also a RHEA, use simple orders to avoid infinite recursion.
        
        Args:
            game_state: Current warbringers state
            
        Returns:
            Dictionary with opponent orders
        """
        # Ensure we get the other player as opponent
        opponent = game_state.current_player if game_state.current_player and game_state.current_player.team != self.team else game_state.other_player

        # Make sure not to record the opponent's simulation
        if self.stats_collector:
            was_stats_collector_enabled = self.stats_collector.is_enabled()
            self.stats_collector.disable()
        else:
            was_stats_collector_enabled = False

        if self.rhea_config.opponent_agent:
            # Normal case, if an agent has been configured to use as opponent
            orders = self.rhea_config.opponent_agent.get_orders(game_state)

        elif opponent and opponent.agent:
            # Use the opponent's agent
            orders = opponent.agent.get_orders(copy.copy(game_state))

        else:
            # If there's no opponent agent, return empty orders
            orders = {'movement': [], 'ranged': [], 'melee': []}

        if self.stats_collector and was_stats_collector_enabled:
            self.stats_collector.enable()

        return orders

    def _tournament_selection(self, population):
        """
        Selects an individual through tournament selection.
        
        Args:
            population: Current population
            
        Returns:
            The selected individual
        """
        tournament = self.rng.sample(population, min(self.rhea_config.tournament_size, len(population)))
        return max(tournament, key=lambda ind: ind.fitness).copy()

    def _crossover(self, parent1, parent2):
        """
        Applies crossover to two RHEA parents, working with complete sequences.
        Ensures each unit has at most one order per phase.
        To maintain vertical coherence between horizons, applies the same crossover
        to all orders of the same unit across all turns.
        
        Args:
            parent1: First parent (RHEAIndividual)
            parent2: Second parent (RHEAIndividual)
            
        Returns:
            Tuple with two children (RHEAIndividual)
        """
        child1 = RHEAIndividual(parent1.horizon)
        child2 = RHEAIndividual(parent1.horizon)

        # Apply crossover by phase
        for phase in ['movement', 'ranged', 'melee']:
            # Gather orders from both parents for this phase in all turns
            if self.rhea_config.crossover_operator == 'single_point':
                child1_orders, child2_orders = self._single_point_crossover(
                    parent1.sequence, parent2.sequence, phase, parent1.horizon
                )
            elif self.rhea_config.crossover_operator == 'two_point':
                child1_orders, child2_orders = self._two_point_crossover(
                    parent1.sequence, parent2.sequence, phase, parent1.horizon
                )
            else:  # uniform
                child1_orders, child2_orders = self._uniform_crossover(
                    parent1.sequence, parent2.sequence, phase, parent1.horizon
                )

            # Assign crossed-over orders to children
            for turn_idx in range(parent1.horizon):
                if turn_idx in child1_orders and phase in child1_orders[turn_idx]:
                    # Ensure each unit has at most one order
                    child1.sequence[turn_idx][phase] = self._ensure_unique_unit_orders(child1_orders[turn_idx][phase])
                    child2.sequence[turn_idx][phase] = self._ensure_unique_unit_orders(child2_orders[turn_idx][phase])

        return child1, child2

    def _single_point_crossover(self, sequence1, sequence2, phase, horizon):
        """
        Implements single-point crossover while maintaining vertical coherence.
        
        Args:
            sequence1: First parent's order sequence for all turns
            sequence2: Second parent's order sequence for all turns
            phase: Phase to apply crossover to ('movement', 'ranged', 'melee')
            horizon: Number of turns in the horizon
            
        Returns:
            Tuple with order sequences for both children
        """
        child1_orders = {}
        child2_orders = {}

        # Initialize children structure
        for turn_idx in range(horizon):
            child1_orders[turn_idx] = {phase: []}
            child2_orders[turn_idx] = {phase: []}

        # Get all unique units from both parents in turn 0
        units_in_sequence1 = {order.unit_id for order in sequence1[0][phase]}
        units_in_sequence2 = {order.unit_id for order in sequence2[0][phase]}
        all_units = units_in_sequence1.union(units_in_sequence2)

        # If no units, return empty sequences
        if not all_units:
            return child1_orders, child2_orders

        # Crossover point for units
        unit_list = list(all_units)
        if not unit_list:
            return child1_orders, child2_orders

        crossover_point = self.rng.randint(0, len(unit_list))

        # Apply crossover for each turn based on units
        for turn_idx in range(horizon):
            # Create dictionaries for fast access to orders by unit
            orders1_by_unit = {order.unit_id: order for order in sequence1[turn_idx][phase]}
            orders2_by_unit = {order.unit_id: order for order in sequence2[turn_idx][phase]}

            # Apply crossover based on selected point
            for i, unit_id in enumerate(unit_list):
                # First 'crossover_point' units come from parent 1
                if i < crossover_point:
                    if unit_id in orders1_by_unit:
                        child1_orders[turn_idx][phase].append(orders1_by_unit[unit_id])
                    if unit_id in orders2_by_unit:
                        child2_orders[turn_idx][phase].append(orders2_by_unit[unit_id])
                # Remaining units come from parent 2
                else:
                    if unit_id in orders2_by_unit:
                        child1_orders[turn_idx][phase].append(orders2_by_unit[unit_id])
                    if unit_id in orders1_by_unit:
                        child2_orders[turn_idx][phase].append(orders1_by_unit[unit_id])

        return child1_orders, child2_orders

    def _two_point_crossover(self, sequence1, sequence2, phase, horizon):
        """
        Implements two-point crossover while maintaining vertical coherence.
        
        Args:
            sequence1: First parent's order sequence for all turns
            sequence2: Second parent's order sequence for all turns
            phase: Phase to apply crossover to ('movement', 'ranged', 'melee')
            horizon: Number of turns in the horizon
            
        Returns:
            Tuple with order sequences for both children
        """
        child1_orders = {}
        child2_orders = {}

        # Initialize children structure
        for turn_idx in range(horizon):
            child1_orders[turn_idx] = {phase: []}
            child2_orders[turn_idx] = {phase: []}

        # Get all unique units from both parents in turn 0
        units_in_sequence1 = {order.unit_id for order in sequence1[0][phase]}
        units_in_sequence2 = {order.unit_id for order in sequence2[0][phase]}
        all_units = units_in_sequence1.union(units_in_sequence2)

        # If no units, return empty sequences
        if not all_units:
            return child1_orders, child2_orders

        # List of units and crossover points
        unit_list = list(all_units)
        if len(unit_list) <= 2:
            return self._single_point_crossover(sequence1, sequence2, phase, horizon)

        point1 = self.rng.randint(0, len(unit_list) - 2)
        point2 = self.rng.randint(point1 + 1, len(unit_list) - 1)

        # Apply crossover for each turn based on units
        for turn_idx in range(horizon):
            # Create dictionaries for fast access to orders by unit
            orders1_by_unit = {order.unit_id: order for order in sequence1[turn_idx][phase]}
            orders2_by_unit = {order.unit_id: order for order in sequence2[turn_idx][phase]}

            # Apply crossover based on selected points
            for i, unit_id in enumerate(unit_list):
                # Units before the first point and after the second come from parent 1
                if i < point1 or i >= point2:
                    if unit_id in orders1_by_unit:
                        child1_orders[turn_idx][phase].append(orders1_by_unit[unit_id])
                    if unit_id in orders2_by_unit:
                        child2_orders[turn_idx][phase].append(orders2_by_unit[unit_id])
                # Units between points come from parent 2
                else:
                    if unit_id in orders2_by_unit:
                        child1_orders[turn_idx][phase].append(orders2_by_unit[unit_id])
                    if unit_id in orders1_by_unit:
                        child2_orders[turn_idx][phase].append(orders1_by_unit[unit_id])

        return child1_orders, child2_orders

    def _uniform_crossover(self, sequence1, sequence2, phase, horizon):
        """
        Implements uniform crossover while maintaining vertical coherence.
        
        Args:
            sequence1: First parent's order sequence for all turns
            sequence2: Second parent's order sequence for all turns
            phase: Phase to apply crossover to ('movement', 'ranged', 'melee')
            horizon: Number of turns in the horizon
            
        Returns:
            Tuple with order sequences for both children
        """
        child1_orders = {}
        child2_orders = {}

        # Initialize children structure
        for turn_idx in range(horizon):
            child1_orders[turn_idx] = {phase: []}
            child2_orders[turn_idx] = {phase: []}

        # Get all unique units from both parents in turn 0
        units_in_sequence1 = {order.unit_id for order in sequence1[0][phase]}
        units_in_sequence2 = {order.unit_id for order in sequence2[0][phase]}
        all_units = units_in_sequence1.union(units_in_sequence2)

        # If no units, return empty sequences
        if not all_units:
            return child1_orders, child2_orders

        # For each unit, randomly decide which parent contributes
        unit_sources = {unit_id: self.rng.random() < 0.5 for unit_id in all_units}

        # Apply crossover for each turn based on units
        for turn_idx in range(horizon):
            # Create dictionaries for fast access to orders by unit
            orders1_by_unit = {order.unit_id: order for order in sequence1[turn_idx][phase]}
            orders2_by_unit = {order.unit_id: order for order in sequence2[turn_idx][phase]}

            # Apply crossover based on random decisions
            for unit_id in all_units:
                # If source is True, take from parent 1; if False, from parent 2
                if unit_sources[unit_id]:
                    if unit_id in orders1_by_unit:
                        child1_orders[turn_idx][phase].append(orders1_by_unit[unit_id])
                    if unit_id in orders2_by_unit:
                        child2_orders[turn_idx][phase].append(orders2_by_unit[unit_id])
                else:
                    if unit_id in orders2_by_unit:
                        child1_orders[turn_idx][phase].append(orders2_by_unit[unit_id])
                    if unit_id in orders1_by_unit:
                        child2_orders[turn_idx][phase].append(orders1_by_unit[unit_id])

        return child1_orders, child2_orders

    def _mutate(self, individual, current_orders, game_state=None):
        """
        Applies mutation to a RHEA individual, modifying individual orders (genes) and 
        propagating changes in cascade when needed to maintain coherence.
        
        Args:
            individual: RHEA individual to mutate
            current_orders: Possible orders for the current turn
            game_state: Current warbringers state (needed to generate random orders)
        
        Returns:
            The mutated individual
        """
        # Create a copy of the individual to mutate
        mutated = individual.copy()

        # Get unit IDs from turn 0
        unit_ids = [order.unit_id for order in individual.sequence[0]['movement']]

        # Dictionary to track units that need cascading order regeneration
        # {unit_id: {turn_idx: True/False}}
        dirty_units = {unit_id: {turn_idx: False for turn_idx in range(individual.horizon)}
                       for unit_id in unit_ids}

        # For each unit...
        for unit_id in unit_ids:
            # First process all movement orders for this unit
            self._process_movement_mutations(unit_id, mutated, current_orders, game_state, dirty_units)

            # Then process all ranged attack orders
            self._process_ranged_mutations(unit_id, mutated, current_orders, game_state, dirty_units)

            # Finally, process all melee orders
            self._process_melee_mutations(unit_id, mutated, current_orders, game_state, dirty_units)

        return mutated

    def _process_movement_mutations(self, unit_id, individual, current_orders, game_state, dirty_units):
        """
        Processes movement mutations for a specific unit across all turns.
        
        Args:
            unit_id: ID of the unit to process
            individual: RHEA individual containing the sequences
            current_orders: Available orders for turn 0
            game_state: Current warbringers state
            dirty_units: Dictionary for tracking modified units
        """
        # Get unit from game_state
        unit = game_state.get_unit_by_id(unit_id)
        if not unit:
            return

        # For turn 0, use available orders
        if unit_id in current_orders['movement']:
            # Locate current order in the sequence
            for i, order in enumerate(individual.sequence[0]['movement']):
                if order.unit_id == unit_id:
                    # Decide if this order is mutated
                    if self.rng.random() < self.rhea_config.mutation_rate:
                        # Get possible orders
                        unit_orders = current_orders['movement'][unit_id]
                        if unit_orders:
                            # Save original target position
                            original_target = order.target_position

                            # Choose a different order
                            if len(unit_orders) > 1:
                                possible_orders = [o for o in unit_orders if o != order]
                                if possible_orders:
                                    new_order = self.rng.choice(possible_orders)
                                else:
                                    new_order = self.rng.choice(unit_orders)
                            else:
                                new_order = unit_orders[0]

                            # Replace the order
                            GameLogger.debug(f"[{self.__class__.__name__}]:  - New Movement Mutation (t=0): {new_order}", LogCategory.AI)
                            individual.sequence[0]['movement'][i] = new_order

                            # If target position changed, mark as dirty for subsequent turns
                            if original_target != new_order.target_position:
                                for turn_idx in range(1, individual.horizon):
                                    dirty_units[unit_id][turn_idx] = True
                    break

        # Variable to maintain reference position for next turn
        last_target_position = None

        # Find final position of turn 0 order
        for order in individual.sequence[0]['movement']:
            if order.unit_id == unit_id:
                last_target_position = order.target_position
                break

        # For subsequent turns, regenerate if needed
        for turn_idx in range(1, individual.horizon):
            # If unit is marked as dirty, regenerate without checking probability
            needs_regeneration = dirty_units[unit_id][turn_idx]

            # If not dirty, check normal mutation probability
            if not needs_regeneration and self.rng.random() < self.rhea_config.mutation_rate:
                needs_regeneration = True
                # Mark subsequent turns as dirty
                for next_turn in range(turn_idx + 1, individual.horizon):
                    dirty_units[unit_id][next_turn] = True

            # Update reference position for this turn
            if not last_target_position:
                for order in individual.sequence[turn_idx - 1]['movement']:
                    if order.unit_id == unit_id:
                        last_target_position = order.target_position
                        break

            if needs_regeneration:
                # Find and remove current order if it exists
                for i, order in enumerate(individual.sequence[turn_idx]['movement']):
                    if order.unit_id == unit_id:
                        individual.sequence[turn_idx]['movement'].pop(i)
                        break

                # Generate a new random order, using the final position from previous turn
                possible_orders = self.action_generator.generate_movement_orders_for_unit(unit_id, game_state,
                                                                                          source_position=last_target_position)
                new_order = self.action_generator.select_biased_movement_order(unit_id, game_state, possible_orders)

                if new_order:
                    GameLogger.debug(f"[{self.__class__.__name__}]:  - New Movement Mutation (t={turn_idx}): {new_order}", LogCategory.AI)
                    individual.sequence[turn_idx]['movement'].append(new_order)
                    # Update position for next turn
                    last_target_position = new_order.target_position

    def _process_ranged_mutations(self, unit_id, individual, current_orders, game_state, dirty_units):
        """
        Processes ranged attack mutations for a specific unit across all turns.
        
        Args:
            unit_id: ID of the unit to process
            individual: RHEA individual containing the sequences
            current_orders: Available orders for turn 0
            game_state: Current warbringers state
            dirty_units: Dictionary for tracking modified units
        """
        # Get unit from game_state, if it doesn't have ranged attack ignore mutation
        unit = game_state.get_unit_by_id(unit_id)
        if not unit or not unit.has_ranged_attack:
            return

        # For turn 0, use available orders
        ranged_order_index = -1
        for i, order in enumerate(individual.sequence[0]['ranged']):
            if order.unit_id == unit_id:
                ranged_order_index = i
                break

        if ranged_order_index >= 0 and unit_id in current_orders['ranged']:
            # Decide if this order is mutated
            if self.rng.random() < self.rhea_config.mutation_rate:
                # Get possible orders
                unit_orders = current_orders['ranged'][unit_id]
                if unit_orders:
                    # Choose a different order
                    if len(unit_orders) > 1:
                        possible_orders = [o for o in unit_orders if
                                           o.target_unit_id != individual.sequence[0]['ranged'][
                                               ranged_order_index].target_unit_id]
                        if possible_orders:
                            new_order = self.rng.choice(possible_orders)
                        else:
                            new_order = self.rng.choice(unit_orders)

                    else:
                        new_order = unit_orders[0]

                    GameLogger.debug(f"[{self.__class__.__name__}]:  - New Ranged Mutation (t=0): {new_order}", LogCategory.AI)

                    # Replace the order
                    individual.sequence[0]['ranged'][ranged_order_index] = new_order

        # For subsequent turns, check compatibility with movement
        for turn_idx in range(1, individual.horizon):
            # If the unit is dirty or has mutation probability
            needs_regeneration = dirty_units[unit_id][turn_idx]

            if not needs_regeneration and self.rng.random() < self.rhea_config.mutation_rate:
                needs_regeneration = True

            # Find movement type for this turn
            movement_type = None
            for order in individual.sequence[turn_idx]['movement']:
                if order.unit_id == unit_id:
                    movement_type = order.movement_type
                    break

            # Find and remove current order if it exists
            for i, order in enumerate(individual.sequence[turn_idx]['ranged']):
                if order.unit_id == unit_id:
                    individual.sequence[turn_idx]['ranged'].pop(i)
                    break

            # Only generate new order if:
            # 1. Regeneration is needed AND
            # 2. Movement allows shooting (not CHARGE or MARCH)
            if needs_regeneration and movement_type and movement_type not in [Movement.CHARGE, Movement.MARCH]:
                new_order = self.action_generator.generate_random_ranged_attack(unit_id, game_state)
                if new_order:
                    individual.sequence[turn_idx]['ranged'].append(new_order)
                    GameLogger.debug(f"[{self.__class__.__name__}]:  - New Ranged Mutation (t={turn_idx}): {new_order}", LogCategory.AI)

    def _process_melee_mutations(self, unit_id, individual, current_orders, game_state, dirty_units):
        """
        Processes melee attack mutations for a specific unit across all turns.
        
        Args:
            unit_id: ID of the unit to process
            individual: RHEA individual containing the sequences
            current_orders: Available orders for turn 0
            game_state: Current warbringers state
            dirty_units: Dictionary for tracking modified units
        """
        # Get unit from game_state
        unit = game_state.get_unit_by_id(unit_id)
        if not unit:
            return

        # For turn 0, use available orders
        melee_order_index = -1
        for i, order in enumerate(individual.sequence[0]['melee']):
            if order.unit_id == unit_id:
                melee_order_index = i
                break

        if melee_order_index >= 0 and unit_id in current_orders['melee']:
            # Decide if this order is mutated
            if self.rng.random() < self.rhea_config.mutation_rate:
                # Get possible orders
                unit_orders = current_orders['melee'][unit_id]
                if unit_orders:
                    # Choose a different order
                    if len(unit_orders) > 1:
                        possible_orders = [o for o in unit_orders if
                                           o.target_unit_id != individual.sequence[0]['melee'][
                                               melee_order_index].target_unit_id]
                        if possible_orders:
                            new_order = self.rng.choice(possible_orders)
                        else:
                            new_order = self.rng.choice(unit_orders)
                    else:
                        new_order = unit_orders[0]

                    GameLogger.debug(f"[{self.__class__.__name__}]:  - New Melee Mutation (t=0): {new_order}", LogCategory.AI)

                    # Replace the order
                    individual.sequence[0]['melee'][melee_order_index] = new_order

        # For subsequent turns, check compatibility with movement
        for turn_idx in range(1, individual.horizon):
            # If the unit is dirty or has mutation probability
            needs_regeneration = dirty_units[unit_id][turn_idx]

            if not needs_regeneration and self.rng.random() < self.rhea_config.mutation_rate:
                needs_regeneration = True

            # Find movement type for this turn
            movement_type = None
            target_unit_id = None
            for order in individual.sequence[turn_idx]['movement']:
                if order.unit_id == unit_id:
                    movement_type = order.movement_type
                    target_unit_id = getattr(order, 'target_unit_id', None)
                    break

            # Find and remove current order if it exists
            for i, order in enumerate(individual.sequence[turn_idx]['melee']):
                if order.unit_id == unit_id:
                    individual.sequence[turn_idx]['melee'].pop(i)
                    break

            # If CHARGE, always add melee attack against the charge target
            if movement_type == Movement.CHARGE and target_unit_id:
                individual.sequence[turn_idx]['melee'].append(
                    MeleeOrder(unit_id=unit_id, target_unit_id=target_unit_id)
                )
            # In other cases, generate a random attack if regeneration is needed
            elif needs_regeneration:
                new_order = self.action_generator.generate_random_melee_attack(unit_id, game_state)
                if new_order:
                    individual.sequence[turn_idx]['melee'].append(new_order)
                    GameLogger.debug(f"[{self.__class__.__name__}]:  - New Melee Mutation (t={turn_idx}): {new_order}", LogCategory.AI)

    def _get_best_individual(self, population):
        """
        Gets the individual with the highest fitness.
        
        Args:
            population: Current population
            
        Returns:
            Individual with highest fitness
        """
        return max(population, key=lambda ind: ind.fitness)

    def _get_elite(self, population, n):
        """
        Gets the n best individuals from the population.
        
        Args:
            population: Current population
            n: Number of individuals to select
            
        Returns:
            List with the n best individuals
        """
        sorted_population = sorted(population, key=lambda ind: ind.fitness, reverse=True)
        return [ind.copy() for ind in sorted_population[:n]]

    def _check_convergence(self, population):
        """
        Checks if the population has converged.
        
        Args:
            population: Current population
            
        Returns:
            True if the population has converged, False otherwise
        """
        if not population:
            return False

        # Calculate population diversity
        fitnesses = [ind.fitness for ind in population]
        mean_fitness = sum(fitnesses) / len(fitnesses)
        std_dev = np.std(fitnesses)

        # If standard deviation is very small, we consider it converged
        return std_dev < self.rhea_config.diversity_factor * abs(mean_fitness)

    def __str__(self):
        return f"RHEAAgent(team={self.team}, horizon={self.rhea_config.horizon})"

    def get_evolution_data(self):
        """
        Returns the collected evolution data.

        Returns:
            Dictionary with evolution data
        """
        return copy.deepcopy(self.evolution_data)

    def save_evolution_data(self, filename):
        """
        Saves evolution data to a JSON file.

        TODO: Move this elsewhere, we can use get_evolution_data and save it elsewhere

        Args:
            filename: Path of the file to save the data to

        Returns:
            True if saved successfully, False otherwise
        """
        try:
            data = copy.deepcopy(self.evolution_data)

            # Convert values that aren't JSON-serializable by default
            for turn_id, turn_data in data['turns'].items():
                if not isinstance(turn_id, str):
                    # Ensure turn IDs are strings in the JSON
                    turn_data_copy = data['turns'].pop(turn_id)
                    data['turns'][str(turn_id)] = turn_data_copy

            with open(filename, 'w') as f:
                json.dump(data, f, indent=2)
            return True
        except Exception as e:
            GameLogger.error(f"[{self.__class__.__name__}]: Error saving evolution data: {str(e)}", LogCategory.AI)
            return False

    def generate_fallback_population(self, game_state, current_orders):
        """
        Generates a fallback population with a minimal individual.
        
        Args:
            game_state: Current warbringers state
            current_orders: Available orders for turn 0
            
        Returns:
            List with a single fallback individual
        """
        fallback_individual = RHEAIndividual(self.rhea_config.horizon)
        first_turn_orders = self.action_generator.generate_action_set(
            game_state, self.team, current_orders, self.rhea_config.sampling_bias
        )
        fallback_individual.sequence[0] = first_turn_orders
        fallback_individual.fitness = -100000.0  # A very low but defined value
        return [fallback_individual]

    def _simulate_individual(self,
                             individual: RHEAIndividual,
                             initial_sim_state: 'GameState',  # Must be a COPY of the original state
                             current_orders_turn0: dict,  # Possible orders only for the first simulated turn
                             start_time: float  # Start time of the overall planning
                             ) -> tuple[float, float, bool]:
        """
        Simulates the sequence of actions of a RHEA individual across its horizon
        and calculates its fitness and error penalty.

        Args:
            individual: The RHEA individual whose sequence will be simulated.
            initial_sim_state: A COPY of the warbringers state where simulation begins.
            current_orders_turn0: Precalculated possible orders for the first turn (t=0).
            start_time: The timestamp of the _run_rhea_planning call start (for timeouts).

        Returns:
            A tuple: (cumulative_fitness, total_error_penalty, simulation_complete)
        """
        sim_state = initial_sim_state  # Already a copy, we work on it
        time_limit_ms = self.rhea_config.evaluation_config.time_limit_ms

        cumulative_fitness = 0.0
        total_error_penalty = 0.0
        simulation_complete = True

        # For each turn in the individual's horizon
        for turn_idx in range(individual.horizon):
            # Check for timeout at start of simulated turn
            if (time.time() - start_time) * 1000 >= time_limit_ms:
                simulation_complete = False
                GameLogger.debug(f"[{self.__class__.__name__}]: Simulate Individual Timeout at turn {turn_idx}", LogCategory.AI)
                break

            # RHEA Agent Turn
            # 1. Get/Generate Own Orders
            if turn_idx == 0 and current_orders_turn0:
                # Use precalculated orders for t=0 (optimization)
                possible_orders = current_orders_turn0
                # Since this function is used for EVALUATION, we always use the individual's orders
                turn_orders = {
                    'movement': individual.sequence[turn_idx]['movement'],
                    'ranged': individual.sequence[turn_idx]['ranged'],
                    'melee': individual.sequence[turn_idx]['melee']
                }

            else:
                # For t>0 (or if no orders were passed for t=0), get possible orders and use the individual's
                possible_orders = self._generate_all_possible_orders(sim_state)  # Generate possible for current state
                turn_orders = {
                    'movement': individual.sequence[turn_idx]['movement'],
                    'ranged': individual.sequence[turn_idx]['ranged'],
                    'melee': individual.sequence[turn_idx]['melee']
                }

            # 2. Advance Own State
            error_counts = self._timed_next(sim_state, turn_orders)

            # 3. Calculate Error Penalty
            step_error_penalty = self._calculate_error_penalty(error_counts)
            total_error_penalty += step_error_penalty * (self.rhea_config.discount_factor ** turn_idx)

            # 4. Own Terminal Check
            if sim_state.is_terminal():
                current_state_value = self._evaluate_state(sim_state)
                bonus = 10000 if current_state_value > 0 else -10000
                cumulative_fitness += current_state_value + bonus
                GameLogger.debug(
                    f"[{self.__class__.__name__}]: Simulate Individual - Terminal state after own turn {turn_idx}. Fitness: {cumulative_fitness}",
                    LogCategory.AI)
                break  # Exit horizon loop

            # Opponent Turn
            # 5. Switch Player
            self.switch_player(sim_state)

            # 6. Get Opponent Orders
            opponent_orders = self._get_opponent_orders(sim_state)  # Uses copy internally if needed

            # Check for timeout before advancing opponent
            if (time.time() - start_time) * 1000 >= time_limit_ms:
                simulation_complete = False
                GameLogger.debug(f"[{self.__class__.__name__}]: Simulate Individual Timeout before opponent turn {turn_idx}",
                                 LogCategory.AI)
                break

            # 7. Advance Opponent State
            self.forward_model.next(sim_state, opponent_orders)

            # Check for timeout after advancing opponent
            if (time.time() - start_time) * 1000 >= time_limit_ms:
                simulation_complete = False
                GameLogger.debug(f"[{self.__class__.__name__}]: Simulate Individual Timeout after opponent turn {turn_idx}", LogCategory.AI)
                break

            # 8. Evaluate State (After complete turn)
            current_state_value = self._evaluate_state(sim_state)
            cumulative_fitness += current_state_value * (self.rhea_config.discount_factor ** turn_idx)

            # 9. Opponent Terminal Check
            if sim_state.is_terminal():
                bonus = 10000 if current_state_value > 0 else -10000
                cumulative_fitness += bonus
                GameLogger.debug(
                    f"[{self.__class__.__name__}]: Simulate Individual - Terminal state after opponent turn {turn_idx}. Fitness: {cumulative_fitness}",
                    LogCategory.AI)
                break  # Exit horizon loop

            # 10. Return to Original Player for next iteration
            self.switch_player(sim_state)
            # End of for turn_idx loop

        # Return calculated results
        final_fitness = cumulative_fitness - total_error_penalty
        return final_fitness, total_error_penalty, simulation_complete
