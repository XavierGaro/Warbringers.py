import time
import unittest
from unittest.mock import patch, MagicMock

from warbringers.agents.agent import Agent
from warbringers.agents.agent import MovementOrder, RangedOrder, MeleeOrder
from warbringers.agents.rhea_agent import RHEAAgent, RHEAConfig, RHEAIndividual
from warbringers.core.board import Board
from warbringers.combat.deterministic_combat_manager import DeterministicCombatManager
from warbringers.core.game_state import GameState
from warbringers.core.models import UnitType, Movement
from warbringers.core.player import Player
from warbringers.rules.stat_block import StatBlock, StatBlockConfig, StatBlockTemplate, RangedConfig
from warbringers.core.unit import Unit


class TestRHEAAgent(unittest.TestCase):
    """Tests to verify the functionality of the RHEA (Rolling Horizon Evolutionary Algorithm) agent."""
    
    def setUp(self):
        """
        Initializes the configurations for tests, including units,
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
        
        # Create agent configuration with small values for tests
        self.rhea_config = RHEAConfig(
            population_size=10,
            generations=3,
            horizon=2,
            tournament_size=2,
            elitism=1,
            crossover_rate=0.7,
            mutation_rate=0.3
        )
        
        # Initialize the RHEA agent
        self.agent = RHEAAgent(deterministic=True, config=self.rhea_config)
        self.agent.team = 1  # Set agent team
        
        # Prepare a basic board
        self.board = Board(30, 30)
        
        # Initialize players and agents
        self.rhea_agent = RHEAAgent(deterministic=True, config=self.rhea_config)
        self.rhea_agent.team = 1
        
        self.enemy_agent = RHEAAgent(deterministic=True, config=self.rhea_config)
        self.enemy_agent.team = 2
        
        self.player = Player({"units": []}, team=1, agent=self.rhea_agent)
        self.enemy = Player({"units": []}, team=2, agent=self.enemy_agent)
        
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
        self.player.units = friendly_units
        self.enemy._deployed_units = enemy_units
        self.enemy.units = enemy_units
        
        game_state = GameState([self.player, self.enemy], self.board)
        return game_state
    
    def test_rhea_individual_initialization(self):
        """Verifies the correct initialization of RHEA individuals."""
        # Create a RHEA individual with horizon 2
        individual = RHEAIndividual(horizon=2)
        
        # Verify structure
        self.assertEqual(len(individual.sequence), 2)
        self.assertEqual(individual.fitness, float('-inf'))
        
        # Verify structure for each turn
        for turn_data in individual.sequence:
            self.assertIn('movement', turn_data)
            self.assertIn('ranged', turn_data)
            self.assertIn('melee', turn_data)
            self.assertEqual(turn_data['movement'], [])
            self.assertEqual(turn_data['ranged'], [])
            self.assertEqual(turn_data['melee'], [])
    
    def test_rhea_individual_copy(self):
        """Verifies that copying RHEA individuals works correctly."""
        # Create an individual with orders
        original = RHEAIndividual(horizon=2)
        original.fitness = 100
        
        # Add some orders
        unit1 = self.create_infantry()
        unit2 = self.create_archer()
        
        original.sequence[0]['movement'] = [MovementOrder(unit1.id, Movement.MOVE,source_position = (0,0), target_position = (5, 5))]
        original.sequence[1]['ranged'] = [RangedOrder(unit2.id, unit1.id)]
        
        # Copy the individual
        copy = original.copy()
        
        # Verify they are different objects but with the same content
        self.assertIsNot(copy, original)
        self.assertEqual(copy.fitness, original.fitness)
        self.assertEqual(copy.horizon, original.horizon)
        self.assertIsNot(copy.sequence, original.sequence)
        
        # Verify that the internal structure has been copied correctly
        self.assertEqual(len(copy.sequence[0]['movement']), 1)
        self.assertEqual(len(copy.sequence[1]['ranged']), 1)
        
        # Verify that modifying one doesn't affect the other
        copy.fitness = 200
        copy.sequence[0]['movement'].append(MovementOrder(unit2.id, Movement.HALT, source_position = (0,0), target_position =(6, 6)))
        
        self.assertEqual(original.fitness, 100)
        self.assertEqual(len(original.sequence[0]['movement']), 1)
        self.assertEqual(len(copy.sequence[0]['movement']), 2)
    
    def test_agent_initialization(self):
        """Verifies the correct initialization of the RHEA agent."""
        # Verify default values
        default_agent = RHEAAgent()
        self.assertIsInstance(default_agent.rhea_config, RHEAConfig)
        
        # Verify custom configuration
        self.assertEqual(self.agent.rhea_config.population_size, 10)
        self.assertEqual(self.agent.rhea_config.generations, 3)
        self.assertEqual(self.agent.rhea_config.horizon, 2)
    

    
    @patch('warbringers.agents.rhea_agent.GameLogger')
    def test_get_opponent_orders(self, mock_logger):
        """Verifies that opponent orders are correctly obtained."""
        # Create units for the test
        unit1 = self.create_infantry()
        unit2 = self.create_infantry()
        unit1.team = self.player.team
        unit2.team = self.enemy.team
        
        # Prepare warbringers state
        game_state = self.create_game_state([unit1], [unit2])
        
        # Change to enemy player
        game_state.current_player_idx = 1
        
        # Create a mock agent that is not RHEA for the enemy
        mock_agent = MagicMock()
        mock_agent.__class__ = Agent  # Make sure it's not RHEA
        
        # Replace the opponent agent with our mock
        self.agent.rhea_config.opponent_agent = mock_agent
        
        # Mock the enemy agent's get_orders method
        mock_orders = {'movement': [MovementOrder(unit2.id, Movement.HALT, source_position = (0,0), target_position =unit2.position)],
                       'ranged': [], 'melee': []}

        mock_agent.get_orders.return_value = mock_orders

        # Get opponent orders
        opponent_orders = self.agent._get_opponent_orders(game_state)

        # Verify that the expected orders are returned
        self.assertEqual(opponent_orders, mock_orders)
        mock_agent.get_orders.assert_called_once_with(game_state)

    
    @patch('warbringers.agents.rhea_agent.GameLogger')
    @patch('warbringers.agents.rhea_agent.RHEAAgent._get_opponent_orders')
    def test_initialize_rhea_population(self, mock_opponent_orders, mock_logger):
        """Verifies that the initial population is created correctly for RHEA."""
        # Configure the opponent orders mock
        mock_opponent_orders.return_value = {'movement': [], 'ranged': [], 'melee': []}
        
        # Create units for the test
        unit1 = self.create_infantry()
        unit2 = self.create_infantry()
        unit1.team = self.player.team
        unit2.team = self.enemy.team
        unit1.position = (5, 5)
        unit2.position = (15, 15)
        
        # Create warbringers state
        game_state = self.create_game_state([unit1], [unit2])
        
        # Generate orders for the current turn (a dictionary instead of a list)
        current_orders = {
            'movement': {
                unit1.id: [MovementOrder(unit1.id, Movement.MOVE, source_position = (0,0), target_position =(6, 5)),
                          MovementOrder(unit1.id, Movement.HALT, source_position = (0,0), target_position =(5, 5))]
            },
            'ranged': {},
            'melee': {}
        }
        
        # Initialize population
        population = self.agent._initialize_and_evaluate_rhea_population(game_state, current_orders, time.time())
        
        # Verify population size and type
        self.assertEqual(len(population), self.rhea_config.population_size)
        for individual in population:
            self.assertIsInstance(individual, RHEAIndividual)
            self.assertEqual(individual.horizon, 2)
            
            # Verify that the first turn has the correct structure
            self.assertIn('movement', individual.sequence[0])
            self.assertIn('ranged', individual.sequence[0])
            self.assertIn('melee', individual.sequence[0])
            
            # Verify that there are movement orders for the first turn
            self.assertEqual(len(individual.sequence[0]['movement']), 1)
            
            # Verify that the orders are valid
            move_order = individual.sequence[0]['movement'][0]
            self.assertEqual(move_order.unit_id, unit1.id)
            self.assertIn(move_order.movement_type, [Movement.MOVE, Movement.HALT, Movement.MARCH])
    
    @patch('warbringers.agents.rhea_agent.GameLogger')
    @patch('warbringers.agents.rhea_agent.time')
    def test_evaluate_rhea_population(self, mock_time, mock_logger):
        """Verifies that RHEA population evaluation works correctly."""
        # Configure time mock
        mock_time.time.return_value = 0
        
        # Create units for the test
        unit1 = self.create_infantry()
        unit2 = self.create_infantry()
        unit1.team = self.player.team
        unit2.team = self.enemy.team
        unit1.position = (5, 5)
        unit2.position = (15, 15)
        
        # Create warbringers state
        game_state = self.create_game_state([unit1], [unit2])
        
        # Create population to evaluate
        population = []
        for i in range(3):
            individual = RHEAIndividual(horizon=2)
            
            # Assign orders for each turn
            for turn_idx in range(2):
                individual.sequence[turn_idx]['movement'] = [
                    MovementOrder(unit1.id, Movement.MOVE, source_position = (0,0), target_position =(6 + turn_idx, 5))
                ]
            
            population.append(individual)
        
        # Mock for opponent orders
        mock_opponent_orders = {'movement': [], 'ranged': [], 'melee': []}
        
        # Mock relevant methods
        # The return value 100 should give a positive cumulative fitness
        with patch.object(self.agent, '_get_opponent_orders', return_value=mock_opponent_orders), \
             patch.object(self.agent, '_evaluate_state', return_value=100):
            
            # Evaluate population using the current start_time
            self.agent._evaluate_rhea_population(population, game_state, time.time())
            
            # Verify that all individuals have a positive assigned fitness
            # resulting from the simulation with the accumulated fitness value
            for individual in population:
                self.assertGreater(individual.fitness, 0)  # Fitness should be positive
                # With an evaluation value of 100 per turn and temporal discount,
                # we expect the fitness to be around 150-250 according to the current implementation
    
    @patch('warbringers.agents.rhea_agent.RHEAAgent._get_best_individual')
    @patch('warbringers.agents.rhea_agent.RHEAAgent._evaluate_rhea_population')
    @patch('warbringers.agents.rhea_agent.RHEAAgent._initialize_and_evaluate_rhea_population')
    @patch('warbringers.agents.rhea_agent.RHEAAgent._generate_orders_by_turn')
    @patch('warbringers.agents.rhea_agent.RHEAAgent._get_opponent_orders')
    @patch('warbringers.agents.rhea_agent.time.time')
    @patch('warbringers.agents.rhea_agent.RHEAAgent._check_convergence', return_value=False)
    def test_run_rhea_planning(self, mock_check_convergence, mock_time, mock_opponent_orders, mock_generate, mock_init, mock_eval, mock_best):
        """Verifies that the complete RHEA planning works correctly."""
        # Configure time mock
        mock_time.side_effect = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        
        # Configure opponent orders mock
        mock_opponent_orders.return_value = {'movement': [], 'ranged': [], 'melee': []}
        
        # Create units for the test
        unit1 = self.create_infantry()
        unit2 = self.create_infantry()
        unit1.team = self.player.team
        unit2.team = self.enemy.team
        unit1.position = (5, 5)
        unit2.position = (15, 15)
        
        # Create warbringers state
        game_state = self.create_game_state([unit1], [unit2])
            
        # Configure mock behaviors
        # Return a dictionary of orders for the current turn
        mock_generate.return_value = {
            'movement': {unit1.id: [MovementOrder(unit1.id, Movement.MOVE, source_position = (0,0), target_position =(6, 5))]},
            'ranged': {},
            'melee': {}
        }
            
        # Create a mock population
        mock_population = []
        for i in range(3):
            individual = RHEAIndividual(horizon=2)
            individual.fitness = 50 + i * 20
            individual.sequence[0]['movement'] = [MovementOrder(unit1.id, Movement.MOVE, source_position = (0,0), target_position =(6, 5))]
            individual.sequence[1]['movement'] = [MovementOrder(unit1.id, Movement.MOVE, source_position = (0,0), target_position =(7, 5))]
            mock_population.append(individual)
            
        mock_init.return_value = mock_population
        
        # Make _evaluate_rhea_population simulate evaluating by returning the same population
        # This is important because _run_rhea_planning will pass this population to _check_convergence
        def eval_side_effect(pop, *args, **kwargs):
            # Just return the population that was passed in
            return pop
            
        mock_eval.side_effect = eval_side_effect
        
        mock_best.return_value = mock_population[-1]  # The individual with best fitness
            
        # Run RHEA planning
        best_plan = self.agent._run_rhea_planning(game_state)
            
        # Verify that the correct methods have been called
        mock_generate.assert_called_once()
        mock_init.assert_called_once()
        mock_eval.assert_called()
        mock_best.assert_called()
            
        # Verify the resulting plan
        self.assertIsInstance(best_plan, RHEAIndividual)
        self.assertEqual(best_plan.fitness, 90)  # The best mock individual
        self.assertEqual(len(best_plan.sequence), 2)
        self.assertEqual(len(best_plan.sequence[0]['movement']), 1)
    
    @patch('warbringers.agents.rhea_agent.GameLogger')
    def test_get_orders(self, mock_logger):
        """Verifies that the get_orders method correctly returns the actions of the first turn."""
        # Create units for the test
        unit1 = self.create_infantry()
        unit2 = self.create_infantry()
        unit1.team = self.player.team
        unit2.team = self.enemy.team
        unit1.position = (5, 5)
        unit2.position = (15, 15)
        
        # Create warbringers state
        game_state = self.create_game_state([unit1], [unit2])
        
        # Create a mock plan
        mock_plan = RHEAIndividual(horizon=2)
        mock_plan.sequence[0]['movement'] = [MovementOrder(unit1.id, Movement.MOVE, source_position = (0,0), target_position =(6, 5))]
        mock_plan.sequence[1]['movement'] = [MovementOrder(unit1.id, Movement.MOVE, source_position = (0,0), target_position =(7, 5))]
        
        # Mock the planning method
        with patch.object(self.agent, '_run_rhea_planning', return_value=mock_plan):
            # Get orders
            orders = self.agent.get_orders(game_state)
            
            # Verify that the orders of the first turn are returned
            self.assertEqual(orders['movement'], mock_plan.sequence[0]['movement'])
            self.assertEqual(orders['ranged'], mock_plan.sequence[0]['ranged'])
            self.assertEqual(orders['melee'], mock_plan.sequence[0]['melee'])
    
    @patch('warbringers.agents.rhea_agent.GameLogger')
    def test_phase_specific_orders(self, mock_logger):
        """Verifies that the phase-specific methods return the orders correctly."""
        # Create units for the test
        unit1 = self.create_infantry()
        unit2 = self.create_infantry()
        unit1.team = self.player.team
        unit2.team = self.enemy.team
        unit1.position = (5, 5)
        unit2.position = (15, 15)
        
        # Create warbringers state
        game_state = self.create_game_state([unit1], [unit2])
        
        # Create a mock plan with orders in all three phases
        mock_plan = RHEAIndividual(horizon=2)
        mock_plan.sequence[0]['movement'] = [MovementOrder(unit1.id, Movement.MOVE, source_position = (0,0), target_position =(6, 5))]
        mock_plan.sequence[0]['ranged'] = [RangedOrder(unit1.id, unit2.id)]
        mock_plan.sequence[0]['melee'] = [MeleeOrder(unit1.id, unit2.id)]
        
        # Set the current plan
        self.agent.current_plan = mock_plan
        
        # Verify get_movement_orders
        movement_orders = self.agent.get_movement_orders([], [], game_state)
        self.assertEqual(movement_orders, mock_plan.sequence[0]['movement'])
        
        # Verify get_ranged_orders
        ranged_orders = self.agent.get_ranged_orders([], game_state)
        self.assertEqual(ranged_orders, mock_plan.sequence[0]['ranged'])
        
        # Verify get_melee_orders
        melee_orders = self.agent.get_melee_orders([], game_state)
        self.assertEqual(melee_orders, mock_plan.sequence[0]['melee'])


if __name__ == '__main__':
    unittest.main() 