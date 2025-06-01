import copy
import json
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, override

import numpy as np

from warbringers.agents.action_generator import ActionGenerator
from warbringers.agents.agent import MovementOrder, RangedOrder, MeleeOrder
from warbringers.agents.sfp_agent import SFPAgent, SFPEvaluationConfig
from warbringers.core.game_state import GameState
from warbringers.utils.game_logger import GameLogger, LogCategory


@dataclass
class EAConfig:
    """Configuration for the evolutionary algorithm"""
    # Population parameters
    population_size: int = 100  # Population size
    generations: int = 20  # Number of generations

    # Selection parameters
    tournament_size: int = 3  # Tournament size for selection
    elitism: int = 5  # Number of best individuals that pass directly to the next generation

    # Genetic operator parameters
    crossover_rate: float = 0.7  # Crossover probability
    mutation_rate: float = 0.1  # Mutation probability per individual ORDER

    # Crossover operator: 'single_point', 'two_point', 'uniform'
    crossover_operator: str = 'two_point'

    # Sampling strategy
    sampling_bias: float = 0.8  # Probability of using biased vs. uniform sampling (1.0 = always biased, 0.0 = always uniform)

    # Diversity factor to prevent premature convergence
    diversity_factor: float = 0.01  # Factor to promote diversity

    # Evaluation configuration for SFP
    evaluation_config: SFPEvaluationConfig = field(default_factory=lambda: SFPEvaluationConfig())


class Individual:
    """
    Represents an individual in the evolutionary algorithm population.
    Contains a complete action plan for one turn.
    """

    def __init__(self, orders: Dict[str, List] = None):
        """
        Initializes an individual with its complete action plan.

        Args:
            orders: Dictionary with orders {'movement': [...], 'ranged': [...], 'melee': [...]}
                    representing the plan for the turn.
        """
        self.orders = orders if orders else {'movement': [], 'ranged': [], 'melee': []}
        self.fitness = float('-inf')  # Fitness initialization

    def copy(self) -> 'Individual':
        """
        Creates a deep copy of the individual (complete plan).

        Returns:
            A new instance of Individual with the same plan
        """
        new_orders = {
            'movement': [order for order in self.orders.get('movement', [])],
            'ranged': [order for order in self.orders.get('ranged', [])],
            'melee': [order for order in self.orders.get('melee', [])]
        }
        new_individual = Individual(new_orders)
        new_individual.fitness = self.fitness
        return new_individual


class EAAgent(SFPAgent):
    """
    Agent based on Evolutionary Algorithms (EA).
    Optimizes a complete action plan for the current turn.
    """

    def __init__(self, deterministic: bool = True, config: EAConfig = None):
        """
        Initializes the EA agent.

        Args:
            deterministic: If True, a deterministic combat manager will be used
            config: Configuration for the EA agent
        """
        self.ea_config = config if config is not None else EAConfig()
        super().__init__(deterministic, self.ea_config.evaluation_config)

        if self.ea_config.evaluation_config.seed is not None:
            self.rng = random.Random(self.ea_config.evaluation_config.seed)
        else:
            self.rng = random.Random()

        self.action_generator = ActionGenerator(rng=self.rng)

        self.evolution_data = {
            'turns': {}  # Structure to store evolution data per turn
        }
        self.best_plan = None  # Stores the best plan found for the current turn
        self.last_eval_game_state = None
        self.last_eval_cache = {}

    @override
    def reset(self):
        """Reset the agent state."""
        super().reset()
        self.evaluated_actions = {}
        self.best_plan = None
        self.best_fitness = float('-inf')

        self.evolution_data = {
            "turns": {},
            "overall_best_fitness": float("-inf"),
            "best_fitness_turn": None,
            "best_fitness_generation": None,
            "total_generations": 0,
            "total_evaluations": 0,
            "avg_generations_per_turn": 0
        }

    @override
    def start_turn(self):
        super().start_turn()
        GameLogger.debug("[{self.__class__.__name__}]: Resetting current plan", LogCategory.AI)
        self.best_plan = None

    @override
    def get_orders(self, game_state: GameState) -> Dict[str, List]:
        """
        Gets the best set of orders for the current turn by running the EA.
        This method overrides the one from SFPAgent.

        Args:
            game_state: Current warbringers state.

        Returns:
            Dictionary with lists of orders for movement, ranged, and melee.
        """
        GameLogger.info(f"[{self.__class__.__name__}]: (Team {self.team}): Starting planning for turn {game_state.turn}",
                        LogCategory.AI)

        best_plan = self._run_evolutionary_algorithm(game_state)

        GameLogger.info(f"[{self.__class__.__name__}]: (Team {self.team}): Planning completed.", LogCategory.AI)
        return best_plan

    def _run_evolutionary_algorithm(self, game_state: GameState) -> Dict[str, List]:
        """
        Runs the evolutionary algorithm to find the best complete action plan for the turn.

        Args:
            game_state: Current warbringers state

        Returns:
            Dictionary with the best orders found {'movement': ..., 'ranged': ..., 'melee': ...}
        """
        turn_id = game_state.turn
        start_time = time.time()
        turn_evolution_data = {
            'best_fitness_per_gen': [],
            'avg_fitness_per_gen': [],
            'population_size': self.ea_config.population_size,
            'overall_best_fitness': -float('inf'),
            'overall_best_gen': 0,
            'total_generations': 0,
            'execution_time_ms': 0,
            'evaluation_count': 0,
            'generation_times_ms': [],
            'diversity_measures': [],
            'convergence_reached': False
        }

        GameLogger.debug(f"[{self.__class__.__name__}]: Starting evolutionary algorithm for team {self.team}", LogCategory.AI)

        all_possible_orders = self.action_generator.generate_all_possible_orders(game_state, self.team)

        # 1. Initialize population with random complete plans
        population = self._initialize_population(game_state, all_possible_orders)

        # 2. Evaluate initial population
        gen_start_time = time.time()
        population = self._evaluate_population(population, game_state, start_time)
        gen_time_ms = int((time.time() - gen_start_time) * 1000)
        turn_evolution_data['generation_times_ms'].append(gen_time_ms)
        turn_evolution_data['evaluation_count'] += len(population)

        best_individual = self._get_best_individual(population)
        initial_best_fitness = best_individual.fitness if best_individual else float('-inf')
        initial_avg_fitness = sum(ind.fitness for ind in population) / len(population) if population else float('-inf')

        population_diversity = self._calculate_population_diversity(population)
        turn_evolution_data['diversity_measures'].append(population_diversity)

        turn_evolution_data['best_fitness_per_gen'].append(initial_best_fitness)
        turn_evolution_data['avg_fitness_per_gen'].append(initial_avg_fitness)

        GameLogger.debug(f"[{self.__class__.__name__}]: Initial Fitness: Best={initial_best_fitness:.2f}, Average={initial_avg_fitness:.2f}",
                         LogCategory.AI)

        best_fitness_ever = initial_best_fitness
        best_gen_found = 0
        best_individual = best_individual.copy() if best_individual else None

        generation = 0
        elapsed_time = 0

        while generation < self.ea_config.generations:
            elapsed_time = (time.time() - start_time) * 1000
            if elapsed_time > self.ea_config.evaluation_config.time_limit_ms:
                GameLogger.warning(f"[{self.__class__.__name__}]: EA Time limit reached after {generation} generations", LogCategory.AI)
                break

            if self._check_convergence(population):
                GameLogger.info(f"[{self.__class__.__name__}]: Convergence reached after {generation} generations", LogCategory.AI)
                turn_evolution_data['convergence_reached'] = True
                break

            new_population = []

            # Elitism
            if self.ea_config.elitism > 0 and population:
                elite = self._get_elite(population, self.ea_config.elitism)
                new_population.extend(elite)

            # Generate the rest of the population
            while len(new_population) < self.ea_config.population_size:
                if not population: break  # Exit if the population became empty for some reason

                parent1 = self._tournament_selection(population)
                parent2 = self._tournament_selection(population)

                # Crossover
                if self.rng.random() < self.ea_config.crossover_rate:
                    child1, child2 = self._crossover(parent1, parent2)
                else:
                    child1, child2 = parent1.copy(), parent2.copy()

                # Mutation
                self._mutate(child1, all_possible_orders)
                self._mutate(child2, all_possible_orders)

                new_population.append(child1)
                if len(new_population) < self.ea_config.population_size:
                    new_population.append(child2)

            population = new_population

            if not population: break  # Exit if still empty

            gen_start_time = time.time()

            population = self._evaluate_population(population, game_state, start_time)

            gen_time_ms = int((time.time() - gen_start_time) * 1000)
            turn_evolution_data['generation_times_ms'].append(gen_time_ms)
            turn_evolution_data['evaluation_count'] += len(population)

            if not population:
                break  # Exit if still empty

            current_best = self._get_best_individual(population)
            current_best_fitness = current_best.fitness if current_best else float('-inf')
            current_avg_fitness = sum(ind.fitness for ind in population) / len(population) if population else float(
                '-inf')

            population_diversity = self._calculate_population_diversity(population)
            turn_evolution_data['diversity_measures'].append(population_diversity)

            generation += 1

            turn_evolution_data['best_fitness_per_gen'].append(current_best_fitness)
            turn_evolution_data['avg_fitness_per_gen'].append(current_avg_fitness)

            if current_best_fitness > best_fitness_ever:
                best_fitness_ever = current_best_fitness
                best_individual = current_best.copy()
                best_gen_found = generation

            GameLogger.debug(
                f"[{self.__class__.__name__}]: Generation {generation}: Best={current_best_fitness:.2f}, Average={current_avg_fitness:.2f}",
                LogCategory.AI)

        # Update final data for this turn
        turn_evolution_data['execution_time_ms'] = int((time.time() - start_time) * 1000)
        turn_evolution_data['overall_best_fitness'] = best_fitness_ever
        turn_evolution_data['overall_best_gen'] = best_gen_found
        turn_evolution_data['total_generations'] = generation

        GameLogger.info(
            f"[{self.__class__.__name__}]: Best fitness found: {best_fitness_ever:.2f} in generation {best_gen_found} of {generation} (config: {self.ea_config.generations}) after {elapsed_time:.2f} ms.",
            LogCategory.AI)

        self.evolution_data['turns'][str(turn_id)] = turn_evolution_data

        if self.stats_collector and self.stats_collector.is_enabled():
            final_eval_count = turn_evolution_data.get('evaluation_count', 0)
            self.stats_collector.record_agent_evaluations(self.team, turn_id, final_eval_count)

        if best_individual:
            self.best_plan = best_individual.copy()

            GameLogger.debug(
                f"[{self.__class__.__name__}]: EA finished. Best fitness: {best_fitness_ever:.2f}, Gen: {best_gen_found}/{generation}, "
                f"Time: {(time.time() - start_time) * 1000:.2f}ms", LogCategory.AI)

            return best_individual.orders

        if self.best_plan:
            GameLogger.debug(
                f"[{self.__class__.__name__}]: EA finished without viable individuals, returning previous best plan. Time: {(time.time() - start_time) * 1000:.2f}ms",
                LogCategory.AI)
        else:
            GameLogger.debug(
                f"[{self.__class__.__name__}]: EA finished without viable individuals and no previous plan. No orders generated. Time: {(time.time() - start_time) * 1000:.2f}ms",
                LogCategory.AI)

        return self.best_plan.orders if self.best_plan else {}

    def _calculate_population_diversity(self, population: List[Individual]) -> float:
        """
        Calculates a measure of population diversity based on fitness standard deviation.
        
        Args:
            population: List of individuals
            
        Returns:
            Normalized diversity measure
        """
        if not population or len(population) < 2:
            return 0.0

        fitnesses = [ind.fitness for ind in population if ind.fitness != float('-inf')]

        if not fitnesses or len(fitnesses) < 2:
            return 0.0

        mean_fitness = np.mean(fitnesses)
        std_dev = np.std(fitnesses)

        if mean_fitness == 0:
            return std_dev

        return std_dev / abs(mean_fitness)

    def _initialize_population(self, game_state: GameState, possible_orders) -> List[Individual]:
        """
        Initializes the population with individuals containing random complete plans.

        Args:
            game_state: Current warbringers state.
            possible_orders: All possible orders grouped by phase.

        Returns:
            List of individuals (initial population).
        """
        population = []
        for _ in range(self.ea_config.population_size):
            random_plan = self.action_generator.generate_action_set(
                game_state,
                self.team,
                possible_orders,
                self.ea_config.sampling_bias
            )
            individual = Individual(orders=random_plan)
            population.append(individual)
        return population

    def _evaluate_population(self, population: List[Individual], game_state: GameState, start_time):
        """
        Evaluates the fitness of each individual by simulating the COMPLETE TURN with its plan.

        Args:
            population: List of individuals to evaluate.
            game_state: Current warbringers state (NOT modified, copies are used).
        """
        is_logger_silent = GameLogger.is_silent()
        GameLogger.set_silent_mode(True)

        evaluated_population = []

        for individual in population:
            elapsed_time = (time.time() - start_time) * 1000
            if elapsed_time >= self.ea_config.evaluation_config.time_limit_ms:
                GameLogger.warning(
                    f"Time limit reached during population evaluation. {len(evaluated_population)} evaluated.",
                    LogCategory.AI)

                break

            sim_state = self._timed_copy_state(game_state)
            plan = individual.orders

            GameLogger.disable()
            error_counts = self._timed_next(sim_state, plan)
            GameLogger.enable()

            state_value = self._evaluate_state(sim_state)
            error_penalty = self._calculate_error_penalty(error_counts)
            individual.fitness = state_value - error_penalty

            evaluated_population.append(individual)

        GameLogger.set_silent_mode(is_logger_silent)
        return evaluated_population

    def _tournament_selection(self, population: List[Individual]) -> Individual:
        """
        Selects an individual using tournament selection.
        """
        if not population:
            return Individual()

        tournament_size = min(self.ea_config.tournament_size, len(population))
        if tournament_size <= 0:
            return self.rng.choice(population)

        tournament = self.rng.sample(population, tournament_size)
        return max(tournament, key=lambda ind: ind.fitness).copy()

    def _crossover(self, parent1: Individual, parent2: Individual) -> Tuple[Individual, Individual]:
        """
        Applies crossover between two complete plans according to the configured operator.

        Args:
            parent1: First parent.
            parent2: Second parent.

        Returns:
            Tuple with two children resulting from crossover.
        """
        if self.ea_config.crossover_operator == 'single_point':
            child1_orders, child2_orders = self._single_point_crossover(parent1, parent2)
        elif self.ea_config.crossover_operator == 'two_point':
            child1_orders, child2_orders = self._two_point_crossover(parent1, parent2)
        else:  # 'uniform' (default)
            child1_orders, child2_orders = self._uniform_crossover(parent1, parent2)

        child1_full_orders = {}
        child2_full_orders = {}

        for phase in ['movement', 'ranged', 'melee']:
            child1_full_orders[phase] = self._ensure_unique_unit_orders(child1_orders[phase])
            child2_full_orders[phase] = self._ensure_unique_unit_orders(child2_orders[phase])

        return Individual(child1_full_orders), Individual(child2_full_orders)

    def _uniform_crossover(self, parent1: Individual, parent2: Individual):
        """
        Applies uniform crossover based on units between two complete plans.
        For each unit, it randomly decides which parent contributes all its orders.

        Args:
            parent1: First parent.
            parent2: Second parent.

        Returns:
            Tuple with two children resulting from crossover.
        """
        child1_orders = {'movement': [], 'ranged': [], 'melee': []}
        child2_orders = {'movement': [], 'ranged': [], 'melee': []}

        # Identify all unique units involved in both plans
        units_p1 = {order.unit_id for phase in parent1.orders for order in parent1.orders[phase]}
        units_p2 = {order.unit_id for phase in parent2.orders for order in parent2.orders[phase]}
        all_units = units_p1.union(units_p2)

        # For each unit, decide which parent contributes to which child
        for unit_id in all_units:
            source_for_child1 = parent1 if self.rng.random() < 0.5 else parent2
            source_for_child2 = parent2 if source_for_child1 == parent1 else parent1

            for phase in ['movement', 'ranged', 'melee']:
                order_from_source1 = next((o for o in source_for_child1.orders.get(phase, []) if o.unit_id == unit_id),
                                          None)
                if order_from_source1:
                    child1_orders[phase].append(order_from_source1)

                order_from_source2 = next((o for o in source_for_child2.orders.get(phase, []) if o.unit_id == unit_id),
                                          None)
                if order_from_source2:
                    child2_orders[phase].append(order_from_source2)

        return child1_orders, child2_orders

    def _single_point_crossover(self, parent1: Individual, parent2: Individual):
        """
        Applies single-point crossover between two complete plans.
        A random point is chosen in the list of units, and the orders of units
        from that point onwards are swapped.

        Args:
            parent1: First parent.
            parent2: Second parent.

        Returns:
            Tuple with two children resulting from crossover.
        """
        child1_orders = {'movement': [], 'ranged': [], 'melee': []}
        child2_orders = {'movement': [], 'ranged': [], 'melee': []}

        # Identify all unique units involved in both plans
        units_p1 = {order.unit_id for phase in parent1.orders for order in parent1.orders[phase]}
        units_p2 = {order.unit_id for phase in parent2.orders for order in parent2.orders[phase]}
        all_units = sorted(list(units_p1.union(units_p2)))

        if not all_units:
            return Individual({}), Individual({})

        # Choose a random crossover point
        crossover_point = self.rng.randint(0, len(all_units))

        # Divide units into two groups based on the crossover point
        units_first_half = all_units[:crossover_point]
        units_second_half = all_units[crossover_point:]

        # Construct children: first child takes first half from parent1 and second half from parent2
        for unit_id in units_first_half:
            for phase in ['movement', 'ranged', 'melee']:
                order = next((o for o in parent1.orders.get(phase, []) if o.unit_id == unit_id), None)
                if order:
                    child1_orders[phase].append(order)

                order = next((o for o in parent2.orders.get(phase, []) if o.unit_id == unit_id), None)
                if order:
                    child2_orders[phase].append(order)

        for unit_id in units_second_half:
            for phase in ['movement', 'ranged', 'melee']:
                order = next((o for o in parent2.orders.get(phase, []) if o.unit_id == unit_id), None)
                if order:
                    child1_orders[phase].append(order)

                order = next((o for o in parent1.orders.get(phase, []) if o.unit_id == unit_id), None)
                if order:
                    child2_orders[phase].append(order)

        return child1_orders, child2_orders

    def _two_point_crossover(self, parent1: Individual, parent2: Individual):
        """
        Applies two-point crossover between two complete plans.
        Two random points are chosen in the list of units, and the orders of units
        between those two points are swapped.

        Args:
            parent1: First parent.
            parent2: Second parent.

        Returns:
            Tuple with two children resulting from crossover.
        """
        child1_orders = {'movement': [], 'ranged': [], 'melee': []}
        child2_orders = {'movement': [], 'ranged': [], 'melee': []}

        # Identify all unique units involved in both plans
        units_p1 = {order.unit_id for phase in parent1.orders for order in parent1.orders[phase]}
        units_p2 = {order.unit_id for phase in parent2.orders for order in parent2.orders[phase]}
        all_units = sorted(list(units_p1.union(units_p2)))

        if len(all_units) < 2:
            return self._uniform_crossover(parent1, parent2)  # Fallback to uniform if less than 2 units

        # Choose two random crossover points
        point1 = self.rng.randint(0, len(all_units) - 1)
        point2 = self.rng.randint(point1 + 1, len(all_units))

        # Divide units into three groups based on crossover points
        units_first = all_units[:point1]
        units_middle = all_units[point1:point2]
        units_last = all_units[point2:]

        # First child: takes first and last sections from parent1, middle section from parent2
        # Second child: takes first and last sections from parent2, middle section from parent1
        for unit_id in units_first + units_last:
            for phase in ['movement', 'ranged', 'melee']:
                order = next((o for o in parent1.orders.get(phase, []) if o.unit_id == unit_id), None)
                if order:
                    child1_orders[phase].append(order)

                order = next((o for o in parent2.orders.get(phase, []) if o.unit_id == unit_id), None)
                if order:
                    child2_orders[phase].append(order)

        for unit_id in units_middle:
            for phase in ['movement', 'ranged', 'melee']:
                order = next((o for o in parent2.orders.get(phase, []) if o.unit_id == unit_id), None)
                if order:
                    child1_orders[phase].append(order)

                order = next((o for o in parent1.orders.get(phase, []) if o.unit_id == unit_id), None)
                if order:
                    child2_orders[phase].append(order)

        return child1_orders, child2_orders

    def _mutate(self, individual: Individual, all_possible_orders):
        """
        Applies mutation to the individual's complete plan.
        Each individual order has a `mutation_rate` probability of being replaced
        by another random valid order for that unit and phase.

        Args:
            individual: Individual to mutate.
            game_state: Current warbringers state (to generate valid options).
        """

        for phase in ['movement', 'ranged', 'melee']:
            orders_to_mutate = individual.orders.get(phase, [])
            mutated_orders = []

            for i in range(len(orders_to_mutate)):
                order = orders_to_mutate[i]

                if self.rng.random() < self.ea_config.mutation_rate:
                    unit_id = order.unit_id
                    possible_unit_orders = all_possible_orders.get(phase, {}).get(unit_id, [])

                    if possible_unit_orders:
                        alternatives = [alt for alt in possible_unit_orders if alt != order]
                        if alternatives:
                            mutated_orders.append(self.rng.choice(alternatives))
                        else:
                            mutated_orders.append(order)
                    else:
                        mutated_orders.append(order)
                else:
                    mutated_orders.append(order)

            individual.orders[phase] = mutated_orders

    def _get_best_individual(self, population: List[Individual]) -> Optional[Individual]:
        """Gets the individual with the highest fitness. Returns None if the population is empty."""
        if not population:
            return None
        return max(population, key=lambda ind: ind.fitness).copy()

    def _get_elite(self, population: List[Individual], n: int) -> List[Individual]:
        """Gets the top n individuals from the population (as copies)."""
        if not population or n <= 0:
            return []
        sorted_population = sorted(population, key=lambda ind: ind.fitness, reverse=True)
        return [ind.copy() for ind in sorted_population[:min(n, len(sorted_population))]]

    def _check_convergence(self, population: List[Individual]) -> bool:
        """Checks if the population has converged (low fitness diversity)."""
        if not population or len(population) < 2:
            return False

        fitnesses = [ind.fitness for ind in population]

        if all(f == fitnesses[0] for f in fitnesses):
            return fitnesses[0] != float('-inf')

        valid_fitnesses = [f for f in fitnesses if f != float('-inf')]
        if len(valid_fitnesses) < 2:
            return False

        mean_fitness = np.mean(valid_fitnesses)
        std_dev = np.std(valid_fitnesses)

        if mean_fitness == 0:
            return std_dev == 0

        return std_dev < self.ea_config.diversity_factor * abs(mean_fitness)

    def __str__(self):
        return f"EAAgent(team_id={self.team})"

    # Agent Interface
    @override
    def get_movement_orders(self, friendly_units: List[int], enemy_units: List[int], game_state: GameState) -> List[
        MovementOrder]:
        """
        Gets movement orders for the current turn.
        Reuses the best plan if already calculated, or runs EA if necessary.

        Args:
            friendly_units: List of friendly unit IDs
            enemy_units: List of enemy unit IDs
            game_state: Current warbringers state.

        Returns:
            List of movement orders.
        """
        if self.best_plan is None:
            self.best_plan = self._run_evolutionary_algorithm(game_state)

        return self.best_plan.get('movement', [])

    @override
    def get_ranged_orders(self, friendly_units: List[int], game_state: GameState) -> List[RangedOrder]:
        """
        Gets ranged attack orders for the current turn.
        Reuses the best plan if already calculated, or runs EA if necessary.

        Args:
            friendly_units: List of friendly unit IDs
            game_state: Current warbringers state.

        Returns:
            List of ranged attack orders.
        """
        if self.best_plan is None:
            self.best_plan = self._run_evolutionary_algorithm(game_state)

        return self.best_plan.get('ranged', [])

    @override
    def get_melee_orders(self, friendly_units: List[int], game_state: GameState) -> List[MeleeOrder]:
        """
        Gets melee combat orders for the current turn.
        Reuses the best plan if already calculated, or runs EA if necessary.

        Args:
            friendly_units: List of friendly unit IDs
            game_state: Current warbringers state.

        Returns:
            List of melee combat orders.
        """
        if self.best_plan is None:
            self.best_plan = self._run_evolutionary_algorithm(game_state)

        return self.best_plan.get('melee', [])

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
        
        Args:
            filename: Path of the file to save the data to
            
        Returns:
            True if saved successfully, False otherwise
        """
        try:
            data = copy.deepcopy(self.evolution_data)

            # Convert values that are not serializable by default
            for turn_id, turn_data in data['turns'].items():
                if not isinstance(turn_id, str):
                    turn_data_copy = data['turns'].pop(turn_id)
                    data['turns'][str(turn_id)] = turn_data_copy

            with open(filename, 'w') as f:
                json.dump(data, f, indent=2)
            return True
        except Exception as e:
            GameLogger.error(f"Error saving evolution data: {str(e)}", LogCategory.AI)
            return False
