import time
import unittest
from unittest.mock import patch, MagicMock

import numpy as np

from warbringers.agents.agent import MovementOrder, RangedOrder, MeleeOrder
from warbringers.agents.ea_agent import EAAgent, EAConfig, Individual
from warbringers.core.board import Board
from warbringers.combat.deterministic_combat_manager import DeterministicCombatManager
from warbringers.core.game_state import GameState
from warbringers.core.models import UnitType, Movement
from warbringers.core.player import Player
from warbringers.rules.stat_block import StatBlock, StatBlockConfig, StatBlockTemplate, RangedConfig
from warbringers.core.unit import Unit


class TestEAAgent(unittest.TestCase):
    """Tests to verify the functionality of the evolutionary agent (EAAgent)."""
    
    def setUp(self):
        """
        Initializes configurations for tests, including units,
        agents, board and warbringers state.
        """
        # Configurations for units
        self.troop_config = StatBlockConfig(
            unit_size=1,  # TROOP
            unit_strength=1,
            attacks=6,
            nerve_wave=8,
            nerve_rout=10,
            points=100
        )
        
        # Basic unit (infantry)
        self.infantry_stat_block = StatBlockTemplate(
            name="Test Infantry",
            speed=5,
            melee=4,
            ranged=0,
            defense=4,
            height=2,
            stat_block_configs=[self.troop_config],
            unit_size=1,  # TROOP by default
            unit_type=UnitType.INFANTRY,
            marker="I"
        )
        
        # Unit for archers
        self.ranged_config = RangedConfig(
            name="Test Bow",
            ranged=4,
            attacks=10,
            range_=24,
            special_rules=[]
        )
        
        self.archer_stat_block = StatBlockTemplate(
            name="Test Archer",
            speed=5,
            melee=4,
            ranged=4,
            defense=3,
            height=2,
            stat_block_configs=[self.troop_config],
            unit_size=1,  # TROOP by default
            unit_type=UnitType.INFANTRY,
            marker="A",
            ranged_config=self.ranged_config
        )
        
        # Create agent configuration with a small population size for tests
        self.ea_config = EAConfig(
            population_size=100,
            generations=20,
            tournament_size=2,
            elitism=1,
            crossover_rate=0.7,
            mutation_rate=0.3,
            crossover_operator='uniform',
            diversity_factor=0.1,
        )
        
        # Initialize the agent
        self.agent = EAAgent(deterministic=True, config=self.ea_config)
        self.agent.team = 1  # Set agent team
        
        # Prepare a basic board
        self.board = Board(30, 30)
        
        # Initialize players
        self.player = Player({"units": []}, team=1, agent=self.agent)
        self.enemy = Player({"units": []}, team=2)
        
        # Deterministic combat manager for predictability
        self.combat_manager = DeterministicCombatManager()
    
    def create_infantry(self):
        infantry_stat = StatBlock(stat_block_template=self.infantry_stat_block, unit_size=1)
        return Unit(infantry_stat)
    
    def create_archer(self):
        archer_stat = StatBlock(stat_block_template=self.archer_stat_block, unit_size=1)
        return Unit(archer_stat)
    
    def create_game_state(self, friendly_units=None, enemy_units=None):
        if friendly_units is None:
            friendly_units = []
        if enemy_units is None:
            enemy_units = []
            
        self.player._deployed_units = friendly_units
        self.enemy._deployed_units = enemy_units
        
        game_state = GameState([self.player, self.enemy], self.board)
        return game_state
    
    def test_individual_initialization(self):
        """Verifies the correct initialization of individuals."""
        individual = Individual()
        self.assertEqual(individual.orders, {'movement': [], 'ranged': [], 'melee': []})
        self.assertEqual(individual.fitness, float('-inf'))
        
        # Create specific orders
        movement_orders = [MovementOrder(1, Movement.MOVE, source_position = (0,0), target_position =(5, 5))]
        ranged_orders = [RangedOrder(2, 3)]
        
        custom_orders = {
            'movement': movement_orders,
            'ranged': ranged_orders,
            'melee': []
        }
        
        individual = Individual(custom_orders)
        self.assertEqual(individual.orders['movement'], movement_orders)
        self.assertEqual(individual.orders['ranged'], ranged_orders)
        self.assertEqual(individual.orders['melee'], [])
    
    def test_individual_copy(self):
        """Verifies that copying individuals works correctly."""
        # Create an individual with orders
        original = Individual({
            'movement': [MovementOrder(1, Movement.MOVE, source_position = (0,0), target_position =(5, 5))],
            'ranged': [RangedOrder(2, 3)],
            'melee': [MeleeOrder(1, 4)]
        })
        original.fitness = 100
        
        # Copy the individual
        copy = original.copy()
        
        # Verify they are different objects but with the same content
        self.assertIsNot(copy, original)
        self.assertEqual(copy.fitness, original.fitness)
        self.assertIsNot(copy.orders, original.orders)
        
        # Verify that modifying one doesn't affect the other
        copy.fitness = 200
        self.assertEqual(original.fitness, 100)
        
        copy.orders['movement'].append(MovementOrder(2, Movement.HALT, source_position = (0,0), target_position =(6, 6)))
        self.assertEqual(len(original.orders['movement']), 1)
        self.assertEqual(len(copy.orders['movement']), 2)
    
    def test_agent_initialization(self):
        """Verifies the correct initialization of the EA agent."""
        # Verify default values
        default_agent = EAAgent()
        self.assertIsInstance(default_agent.ea_config, EAConfig)
        
        # Verify custom configuration
        custom_config = EAConfig(population_size=30, generations=10)
        custom_agent = EAAgent(config=custom_config)
        self.assertEqual(custom_agent.ea_config.population_size, 30)
        self.assertEqual(custom_agent.ea_config.generations, 10)
    
    def test_initialize_population(self):
        """Verifies that the initial population is created correctly."""
        # Create a warbringers state for tests
        unit1 = self.create_infantry()
        unit2 = self.create_archer()
        unit1.team = self.player.team
        unit2.team = self.enemy.team
        game_state = self.create_game_state([unit1], [unit2])
        
        # Patch the random generation method for test control
        with patch('warbringers.agents.action_generator.ActionGenerator.generate_action_set') as mock_generate:
            mock_generate.return_value = {
                'movement': [MovementOrder(unit1.id, Movement.MOVE, source_position=(0,0), target_position=(4, 3))],
                'ranged': [],
                'melee': []
            }
            
            # Create possible orders for the test
            all_possible_orders = {
                'movement': {unit1.id: [MovementOrder(unit1.id, Movement.MOVE, source_position=(0,0), target_position=(4, 3))]},
                'ranged': {},
                'melee': {}
            }

            # Initialize population
            population = self.agent._initialize_population(game_state, all_possible_orders)
        
            # Verify population size
            self.assertEqual(len(population), self.ea_config.population_size)
            
            # Verify structure of each individual
            for individual in population:
                self.assertIsInstance(individual, Individual)
                self.assertEqual(individual.fitness, float('-inf'))
                self.assertIn('movement', individual.orders)
                self.assertIn('ranged', individual.orders)
                self.assertIn('melee', individual.orders)
                
                # Verify that the correct method was called
                mock_generate.assert_called()
    
    @patch('warbringers.agents.ea_agent.GameLogger')
    def test_tournament_selection(self, mock_logger):
        """Verifies that tournament selection works correctly."""
        # Create population with known fitness values
        population = [Individual() for _ in range(5)]
        fitnesses = [10, 50, 30, 20, 40]
        for i, individual in enumerate(population):
            individual.fitness = fitnesses[i]
        
        # Set the seed to make the test deterministic
        self.agent.rng.seed(42)
        
        # Verify selection
        selected = self.agent._tournament_selection(population)
        
        # Check that the fitness of the selected individual corresponds to one of the individuals in the population
        self.assertIn(selected.fitness, fitnesses)
        
        # Verify that it's a copy and not the same object
        for ind in population:
            if ind.fitness == selected.fitness:
                self.assertIsNot(selected, ind)
    
    def test_mutation(self):
        """Verifies that mutation works correctly with realistic probability."""
        # Create a unit for tests
        unit1 = self.create_infantry()
        unit1.team = self.player.team
        unit1.position = (0, 0)
        game_state = self.create_game_state([unit1], [])
        
        # Create an original order for the unit
        original_order = MovementOrder(unit1.id, Movement.HALT, source_position=(0,0), target_position=(0, 0))
        
        # Create an individual with the original order
        individual = Individual({
            'movement': [original_order],
            'ranged': [],
            'melee': []
        })
        
        # Prepare alternative orders for mutation
        alternative_order = MovementOrder(unit1.id, Movement.MOVE, source_position=(0,0), target_position=(4, 3))
        
        # Prepare dictionary of possible orders
        all_possible_orders = {
            'movement': {
                unit1.id: [alternative_order]  # Only the alternative to force mutation to this order
            },
            'ranged': {},
            'melee': {}
        }
        
        # Save the original order
        original_movement_orders = individual.orders['movement'].copy()
        
        # Set seed to make the test deterministic
        self.agent.rng.seed(42)
        
        # Set a high mutation rate to ensure it occurs
        self.agent.ea_config.mutation_rate = 1.0
        
        # Apply mutation
        self.agent._mutate(individual, all_possible_orders)
        
        # Verify that mutation has occurred and the order has changed
        self.assertNotEqual(individual.orders['movement'], original_movement_orders)
        self.assertEqual(individual.orders['movement'][0].movement_type, alternative_order.movement_type)
        self.assertEqual(individual.orders['movement'][0].target_position, alternative_order.target_position)
        
        # Test with low mutation rate
        individual = Individual({
            'movement': [original_order],
            'ranged': [],
            'melee': []
        })
        
        self.agent.ea_config.mutation_rate = 0.0  # Shouldn't mutate
        self.agent._mutate(individual, all_possible_orders)
        
        # Verify that mutation has not occurred
        self.assertEqual(individual.orders['movement'][0].movement_type, original_order.movement_type)
        self.assertEqual(individual.orders['movement'][0].target_position, original_order.target_position)

    def test_uniform_crossover(self):
        """Verifies that uniform crossover works correctly exchanging unit-based orders."""
        # Create units with different IDs for tests
        unit1_id = 1
        unit2_id = 2
        unit3_id = 3
        
        # Create parents with different orders for the same units
        parent1 = Individual({
            'movement': [
                MovementOrder(unit1_id, Movement.MOVE, source_position=(0, 0), target_position=(1, 1)),
                MovementOrder(unit2_id, Movement.MOVE, source_position=(0, 0), target_position=(2, 2)),
                MovementOrder(unit3_id, Movement.MOVE, source_position=(0, 0), target_position=(3, 3))
            ],
            'ranged': [],
            'melee': []
        })

        parent2 = Individual({
            'movement': [
                MovementOrder(unit1_id, Movement.HALT, source_position=(0, 0), target_position=(0, 0)),
                MovementOrder(unit2_id, Movement.HALT, source_position=(0, 0), target_position=(0, 0)),
                MovementOrder(unit3_id, Movement.HALT, source_position=(0, 0), target_position=(0, 0))
            ],
            'ranged': [],
            'melee': []
        })
        
        # Set the seed to make the test deterministic
        self.agent.rng.seed(42)
        
        # Perform crossover
        child1_orders, child2_orders = self.agent._uniform_crossover(parent1, parent2)
        
        # Extract movement orders indexed by unit_id to facilitate verification
        p1_orders = {order.unit_id: order for order in parent1.orders['movement']}
        p2_orders = {order.unit_id: order for order in parent2.orders['movement']}
        c1_orders = {order.unit_id: order for order in child1_orders['movement']}
        c2_orders = {order.unit_id: order for order in child2_orders['movement']}
        
        # Verify that all unit_ids are present in the children
        self.assertEqual(set(c1_orders.keys()), {unit1_id, unit2_id, unit3_id})
        self.assertEqual(set(c2_orders.keys()), {unit1_id, unit2_id, unit3_id})
        
        # Verify that the orders in the children come from the correct parents
        # For each unit, verify that if child1 receives from parent1, child2 receives from parent2 and vice versa
        for unit_id in [unit1_id, unit2_id, unit3_id]:
            child1_from_parent1 = c1_orders[unit_id].movement_type == p1_orders[unit_id].movement_type
            child2_from_parent2 = c2_orders[unit_id].movement_type == p2_orders[unit_id].movement_type
            
            # If child1 receives from parent1, child2 must receive from parent2
            if child1_from_parent1:
                self.assertEqual(c2_orders[unit_id].movement_type, p2_orders[unit_id].movement_type)
            # If child1 receives from parent2, child2 must receive from parent1
            else:
                self.assertEqual(c1_orders[unit_id].movement_type, p2_orders[unit_id].movement_type)
                self.assertEqual(c2_orders[unit_id].movement_type, p1_orders[unit_id].movement_type)

    def test_single_point_crossover(self):
        """Verifies that single-point crossover works correctly according to the ordered list of unit_ids."""
        # Create units with different IDs for tests, numerically ordered
        unit1_id = 1
        unit2_id = 2
        unit3_id = 3
        unit4_id = 4
        
        # Create parents with different orders for the same units
        parent1 = Individual({
            'movement': [
                MovementOrder(unit1_id, Movement.MOVE, source_position=(0, 0), target_position=(1, 1)),
                MovementOrder(unit2_id, Movement.MOVE, source_position=(0, 0), target_position=(2, 2)),
                MovementOrder(unit3_id, Movement.MOVE, source_position=(0, 0), target_position=(3, 3)),
                MovementOrder(unit4_id, Movement.MOVE, source_position=(0, 0), target_position=(4, 4))
            ],
            'ranged': [],
            'melee': []
        })

        parent2 = Individual({
            'movement': [
                MovementOrder(unit1_id, Movement.HALT, source_position=(0, 0), target_position=(0, 0)),
                MovementOrder(unit2_id, Movement.HALT, source_position=(0, 0), target_position=(0, 0)),
                MovementOrder(unit3_id, Movement.HALT, source_position=(0, 0), target_position=(0, 0)),
                MovementOrder(unit4_id, Movement.HALT, source_position=(0, 0), target_position=(0, 0))
            ],
            'ranged': [],
            'melee': []
        })
        
        # Force a specific crossover point for deterministic tests
        # Patch randint to always return 2 (crossover index after unit2_id)
        with patch('random.Random.randint', return_value=1) as mock_randint:
            # Perform crossover
            child1_orders, child2_orders = self.agent._single_point_crossover(parent1, parent2)
            
            # Verify that randint was called with the correct parameters
            mock_randint.assert_called_once()
            
            # Extract movement orders indexed by unit_id to facilitate verification
            p1_orders = {order.unit_id: order for order in parent1.orders['movement']}
            p2_orders = {order.unit_id: order for order in parent2.orders['movement']}
            c1_orders = {order.unit_id: order for order in child1_orders['movement']}
            c2_orders = {order.unit_id: order for order in child2_orders['movement']}
            
            # Verify that all unit_ids are present in the children
            self.assertEqual(set(c1_orders.keys()), {unit1_id, unit2_id, unit3_id, unit4_id})
            self.assertEqual(set(c2_orders.keys()), {unit1_id, unit2_id, unit3_id, unit4_id})
            
            # With the crossover point forced to 1 (between unit1_id and unit2_id):
            # - child1 should have unit1_id from parent1 and the rest from parent2
            # - child2 should have unit1_id from parent2 and the rest from parent1
            
            # Verify first part (before the crossover point)
            self.assertEqual(c1_orders[unit1_id].movement_type, p1_orders[unit1_id].movement_type)
            self.assertEqual(c2_orders[unit1_id].movement_type, p2_orders[unit1_id].movement_type)
            
            # Verify second part (after the crossover point)
            for unit_id in [unit2_id, unit3_id, unit4_id]:
                self.assertEqual(c1_orders[unit_id].movement_type, p2_orders[unit_id].movement_type)
                self.assertEqual(c2_orders[unit_id].movement_type, p1_orders[unit_id].movement_type)

    def test_two_point_crossover(self):
        """Verifies that two-point crossover works correctly according to the ordered list of unit_ids."""
        # Create units with different IDs for tests, numerically ordered
        unit1_id = 1
        unit2_id = 2
        unit3_id = 3
        unit4_id = 4
        unit5_id = 5
        
        # Create parents with different orders for the same units
        parent1 = Individual({
            'movement': [
                MovementOrder(unit1_id, Movement.MOVE, source_position=(0, 0), target_position=(1, 1)),
                MovementOrder(unit2_id, Movement.MOVE, source_position=(0, 0), target_position=(2, 2)),
                MovementOrder(unit3_id, Movement.MOVE, source_position=(0, 0), target_position=(3, 3)),
                MovementOrder(unit4_id, Movement.MOVE, source_position=(0, 0), target_position=(4, 4)),
                MovementOrder(unit5_id, Movement.MOVE, source_position=(0, 0), target_position=(5, 5))
            ],
            'ranged': [],
            'melee': []
        })

        parent2 = Individual({
            'movement': [
                MovementOrder(unit1_id, Movement.HALT, source_position=(0, 0), target_position=(0, 0)),
                MovementOrder(unit2_id, Movement.HALT, source_position=(0, 0), target_position=(0, 0)),
                MovementOrder(unit3_id, Movement.HALT, source_position=(0, 0), target_position=(0, 0)),
                MovementOrder(unit4_id, Movement.HALT, source_position=(0, 0), target_position=(0, 0)),
                MovementOrder(unit5_id, Movement.HALT, source_position=(0, 0), target_position=(0, 0))
            ],
            'ranged': [],
            'melee': []
        })
        
        # Force specific crossover points for deterministic tests
        with patch('random.Random.randint') as mock_randint:
            # Configure to return 1 the first time (first point) and 3 the second time (second point)
            mock_randint.side_effect = [1, 3]
            
            # Perform crossover
            child1_orders, child2_orders = self.agent._two_point_crossover(parent1, parent2)
            
            # Verify that randint was called twice
            self.assertEqual(mock_randint.call_count, 2)
            
            # Extract movement orders indexed by unit_id to facilitate verification
            p1_orders = {order.unit_id: order for order in parent1.orders['movement']}
            p2_orders = {order.unit_id: order for order in parent2.orders['movement']}
            c1_orders = {order.unit_id: order for order in child1_orders['movement']}
            c2_orders = {order.unit_id: order for order in child2_orders['movement']}
            
            # Verify that all unit_ids are present in the children
            self.assertEqual(set(c1_orders.keys()), {unit1_id, unit2_id, unit3_id, unit4_id, unit5_id})
            self.assertEqual(set(c2_orders.keys()), {unit1_id, unit2_id, unit3_id, unit4_id, unit5_id})
            
            # With the crossover points forced to 1 and 3:
            # - First segment (unit1_id): child1 from parent1, child2 from parent2
            # - Second segment (unit2_id, unit3_id): child1 from parent2, child2 from parent1
            # - Third segment (unit4_id, unit5_id): child1 from parent1, child2 from parent2
            
            # Verify first segment (before the first point)
            self.assertEqual(c1_orders[unit1_id].movement_type, p1_orders[unit1_id].movement_type)
            self.assertEqual(c2_orders[unit1_id].movement_type, p2_orders[unit1_id].movement_type)
            
            # Verify second segment (between the two points)
            for unit_id in [unit2_id, unit3_id]:
                self.assertEqual(c1_orders[unit_id].movement_type, p2_orders[unit_id].movement_type)
                self.assertEqual(c2_orders[unit_id].movement_type, p1_orders[unit_id].movement_type)
            
            # Verify third segment (after the second point)
            for unit_id in [unit4_id, unit5_id]:
                self.assertEqual(c1_orders[unit_id].movement_type, p1_orders[unit_id].movement_type)
                self.assertEqual(c2_orders[unit_id].movement_type, p2_orders[unit_id].movement_type)
    
    def test_get_best_individual(self):
        """Verifies that the best individual is correctly obtained."""
        # Create population with known fitness values
        population = [Individual() for _ in range(3)]
        fitnesses = [30, 10, 50]
        for i, individual in enumerate(population):
            individual.fitness = fitnesses[i]
        
        # Get best individual
        best = self.agent._get_best_individual(population)
        
        # Verify that it's the correct one and it's a copy
        self.assertEqual(best.fitness, 50)
        self.assertIsNot(best, population[2])
    
    def test_get_elite(self):
        """Verifies that elitism works correctly."""
        # Create population with known fitness values
        population = [Individual() for _ in range(5)]
        fitnesses = [30, 10, 50, 20, 40]
        for i, individual in enumerate(population):
            individual.fitness = fitnesses[i]
        
        # Get elite (the 2 best)
        elite = self.agent._get_elite(population, 2)
        
        # Verify they are the correct ones and are copies
        self.assertEqual(len(elite), 2)
        self.assertEqual(elite[0].fitness, 50)
        self.assertEqual(elite[1].fitness, 40)
        
        # Verify they are copies and not references
        self.assertIsNot(elite[0], population[2])
        self.assertIsNot(elite[1], population[4])
    
    def test_check_convergence(self):
        """Verifies that convergence detection works correctly."""
        # Create a convergent population (not diverse)
        convergent_pop = [Individual() for _ in range(5)]
        for ind in convergent_pop:
            ind.fitness = 100 + np.random.uniform(-1, 1)  # Very close values
        
        # Create a diverse population
        diverse_pop = [Individual() for _ in range(5)]
        for i, ind in enumerate(diverse_pop):
            ind.fitness = 50 + i * 20  # Very different values
        
        # Verify
        self.agent.ea_config.diversity_factor = 0.05
        self.assertTrue(self.agent._check_convergence(convergent_pop))
        self.assertFalse(self.agent._check_convergence(diverse_pop))
    
    @patch('warbringers.agents.ea_agent.GameLogger')
    @patch('warbringers.agents.ea_agent.time')
    def test_evaluate_population(self, mock_time, mock_logger):
        """Verifies that population evaluation works correctly."""
        # Configure mocks
        mock_time.time.side_effect = [0, 1.1]  # To simulate initial time and time limit not exceeded

        # Create simple warbringers state
        unit1 = self.create_infantry()
        unit2 = self.create_infantry()
        unit1.position = (3, 3)
        unit2.position = (15, 15)
        unit1.team = self.player.team
        unit2.team = self.enemy.team
        game_state = self.create_game_state([unit1], [unit2])

        # Create simple population
        population = [Individual() for _ in range(2)]

        # Add orders
        for ind in population:
            ind.orders = {
                'movement': [MovementOrder(unit1.id, Movement.MOVE, source_position=(0,0), target_position=(4, 3))],
                'ranged': [],
                'melee': []
            }

        # Mock internal methods to simplify test
        self.agent._timed_copy_state = MagicMock(return_value=game_state)
        self.agent._timed_next = MagicMock(return_value={'movement_errors': 0, 'ranged_errors': 0, 'melee_errors': 0})
        self.agent._calculate_error_penalty = MagicMock(return_value=0)

        # Simulate state evaluation to return specific values
        with patch.object(self.agent, '_evaluate_state', return_value=100):
            # Evaluate the population, use a future start_time to avoid timeout
            evaluated_pop = self.agent._evaluate_population(population, game_state, time.time()+10000)

            # Verify it has been evaluated correctly
            self.assertEqual(len(evaluated_pop), 2)
            for ind in evaluated_pop:
                self.assertEqual(ind.fitness, 100)

    def test_get_orders_methods(self):
        """Verifies that the methods to get orders work correctly."""
        # Create simple warbringers state
        unit1 = self.create_infantry()
        unit2 = self.create_infantry()
        unit1.position = (3, 3)
        unit2.position = (15, 15)
        unit1.team = self.player.team
        unit2.team = self.enemy.team
        game_state = self.create_game_state([unit1], [unit2])

        # Prepare orders for test
        test_orders = {
            'movement': [MovementOrder(unit1.id, Movement.MOVE, source_position=(0,0), target_position=(4, 3))],
            'ranged': [RangedOrder(unit1.id, unit2.id)],
            'melee': [MeleeOrder(unit1.id, unit2.id)]
        }

        # Create an individual with these orders
        test_individual = Individual(test_orders)
        test_individual.fitness = 100

        # Simulate that we already have a best_plan
        self.agent.best_plan = test_individual.orders

        # Verify get_movement_orders
        movement_result = self.agent.get_movement_orders([unit1.id], [unit2.id], game_state)
        self.assertEqual(movement_result, test_orders['movement'])

        # Verify get_ranged_orders
        ranged_result = self.agent.get_ranged_orders([unit1.id], game_state)
        self.assertEqual(ranged_result, test_orders['ranged'])

        # Verify get_melee_orders
        melee_result = self.agent.get_melee_orders([unit1.id], game_state)
        self.assertEqual(melee_result, test_orders['melee'])

        # Verify behavior when best_plan is None
        self.agent.best_plan = None

        # Create a mock of the _run_evolutionary_algorithm method
        self.agent._run_evolutionary_algorithm = MagicMock(return_value=test_orders)

        # Verify get_movement_orders
        movement_result = self.agent.get_movement_orders([unit1.id], [unit2.id], game_state)
        self.assertEqual(movement_result, test_orders['movement'])

        # Verify that the _run_evolutionary_algorithm method was called
        self.agent._run_evolutionary_algorithm.assert_called_once()


if __name__ == '__main__':
    unittest.main() 