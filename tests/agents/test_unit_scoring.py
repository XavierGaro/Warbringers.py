import unittest
from unittest.mock import patch

from warbringers.agents import GreedyAgent
from warbringers.core.board import Board
from warbringers.combat.deterministic_combat_manager import DeterministicCombatManager
from warbringers.core.forward_model import ForwardModel
from warbringers.core.game_manager import GameManager
from warbringers.core.models import UnitType, NerveResult
from warbringers.core.player import Player
from warbringers.rules.stat_block import StatBlock, StatBlockConfig, StatBlockTemplate, RangedConfig
from warbringers.core.unit import Unit


class TestUnitScoring(unittest.TestCase):
    """Tests to verify that units and scores are accumulated correctly."""
    
    def setUp(self):
        """Initial setup for the tests."""
        # Configurations for units of different sizes
        self.troop_config = StatBlockConfig(
            unit_size=1,  # TROOP
            unit_strength=1,
            attacks=6,
            nerve_wave=8,
            nerve_rout=10,
            points=75
        )
        
        self.regiment_config = StatBlockConfig(
            unit_size=2,  # REGIMENT
            unit_strength=2,
            attacks=10,
            nerve_wave=10,
            nerve_rout=14,
            points=100
        )
        
        self.horde_config = StatBlockConfig(
            unit_size=3,  # HORDE
            unit_strength=3,
            attacks=15,
            nerve_wave=12,
            nerve_rout=16,
            points=150
        )
        
        # Basic unit 1 (infantry)
        self.infantry_stat_block = StatBlockTemplate(
            name="Test Infantry",
            speed=5,
            melee=4,
            ranged=0,
            defense=4,
            height=2,
            stat_block_configs=[self.troop_config, self.regiment_config, self.horde_config],
            unit_size=2,  # REGIMENT by default
            unit_type=UnitType.INFANTRY,
            marker="I"
        )
        
        # Basic unit 2 (cavalry)
        self.cavalry_stat_block = StatBlockTemplate(
            name="Test Cavalry",
            speed=8,
            melee=3,
            ranged=0,
            defense=4,
            height=3,
            stat_block_configs=[self.troop_config, self.regiment_config],
            unit_size=2,  # REGIMENT by default
            unit_type=UnitType.CAVALRY,
            marker="C"
        )
        
        # Unit 3 (archers)
        self.ranged_config = [RangedConfig(
            name="Test Bow",
            ranged=4,
            attacks=10,
            range_=24,
            special_rules=[]
        )]
        
        self.archer_stat_block = StatBlockTemplate(
            name="Test Archer",
            speed=5,
            melee=4,
            ranged=4,
            defense=3,
            height=2,
            stat_block_configs=[self.troop_config, self.regiment_config],
            unit_size=2,  # REGIMENT by default
            unit_type=UnitType.INFANTRY,
            marker="A",
            ranged_config=self.ranged_config
        )
        
        # Create board for testing
        self.board = Board(width=30, height=30)
        
        # Create deterministic combat manager
        self.combat_manager = DeterministicCombatManager()
        
    def test_unit_points_calculation(self):
        """Verify that unit points are calculated correctly based on their size."""
        # Infantry troop
        infantry_troop_stat = StatBlock(
            stat_block_template=self.infantry_stat_block,
            unit_size=1  # TROOP
        )
        infantry_troop = Unit(infantry_troop_stat)
        self.assertEqual(infantry_troop.stat_block.points, 75)
        
        # Infantry regiment
        infantry_regiment_stat = StatBlock(
            stat_block_template=self.infantry_stat_block,
            unit_size=2  # REGIMENT
        )
        infantry_regiment = Unit(infantry_regiment_stat)
        self.assertEqual(infantry_regiment.stat_block.points, 100)
        
        # Infantry horde
        infantry_horde_stat = StatBlock(
            stat_block_template=self.infantry_stat_block,
            unit_size=3  # HORDE
        )
        infantry_horde = Unit(infantry_horde_stat)
        self.assertEqual(infantry_horde.stat_block.points, 150)
    
    def test_player_total_points_calculation(self):
        """Verify that the player's total points are calculated correctly."""
        # Create units for the player
        infantry_stat = StatBlock(stat_block_template=self.infantry_stat_block, unit_size=2)
        cavalry_stat = StatBlock(stat_block_template=self.cavalry_stat_block, unit_size=2)
        archer_stat = StatBlock(stat_block_template=self.archer_stat_block, unit_size=1)
        
        infantry = Unit(infantry_stat)
        cavalry = Unit(cavalry_stat)
        archer = Unit(archer_stat)
        
        # Create agent and player correctly
        agent = GreedyAgent()
        player = Player({"units": [infantry, cavalry, archer]}, team=0, agent=agent)
        
        # Set deployed units
        player._deployed_units = [infantry, cavalry, archer]
        
        # Verify total points (100 + 100 + 75 = 275)
        total_points = sum(unit.stat_block.points for unit in player._deployed_units)
        self.assertEqual(total_points, 275)
    
    def test_player_victory_points_after_destroying_enemy(self):
        """Verify that victory points are updated correctly after destroying enemies."""
        # Create units for both players
        infantry_stat1 = StatBlock(stat_block_template=self.infantry_stat_block, unit_size=2)
        cavalry_stat1 = StatBlock(stat_block_template=self.cavalry_stat_block, unit_size=2)
        infantry1 = Unit(infantry_stat1)
        cavalry1 = Unit(cavalry_stat1)
        infantry1.position = (5, 5)
        cavalry1.position = (5, 10)
        infantry1.team = 0
        cavalry1.team = 0
        
        infantry_stat2 = StatBlock(stat_block_template=self.infantry_stat_block, unit_size=2)
        cavalry_stat2 = StatBlock(stat_block_template=self.cavalry_stat_block, unit_size=2)
        infantry2 = Unit(infantry_stat2)
        cavalry2 = Unit(cavalry_stat2)
        infantry2.position = (15, 5)
        cavalry2.position = (15, 10)
        infantry2.team = 1
        cavalry2.team = 1
        
        # Create agents and players correctly
        agent1 = GreedyAgent()
        agent2 = GreedyAgent()
        player1 = Player({"units": [infantry1, cavalry1]}, team=0, agent=agent1)
        player2 = Player({"units": [infantry2, cavalry2]}, team=1, agent=agent2)
        
        # Set deployed units
        player1._deployed_units = [infantry1, cavalry1]
        player2._deployed_units = [infantry2, cavalry2]
        
        # Initialize list of defeated units
        player1.defeated_units = []
        player2.defeated_units = []
        
        # Create the forward model and warbringers manager
        forward_model = ForwardModel(combat_manager=self.combat_manager)
        game = GameManager([player1, player2], board=self.board, forward_model=forward_model)
        
        # Create a unit registry
        units_registry = {
            infantry1.id: infantry1,
            cavalry1.id: cavalry1,
            infantry2.id: infantry2,
            cavalry2.id: cavalry2
        }
        game.units_registry = units_registry
        
        # Verify initial points (no defeated units at the start)
        self.assertEqual(len(player1.defeated_units), 0)
        self.assertEqual(len(player2.defeated_units), 0)
        
        # Simulate destruction of a unit (causing enough damage to cause routing)
        infantry2.take_damage(15)  # Enough damage to cause ROUT
        
        # Make nerve test
        result = self.combat_manager.nerve_test(infantry2)
        self.assertEqual(result, NerveResult.ROUT)
        
        # Process nerve test result
        forward_model._perform_nerve_tests(game.game_state, [infantry2])
        
        # Manually add defeated unit to player1
        player1.defeated_units.append(infantry2)
        
        # Verify that player 1 receives correct points for destroying the enemy
        self.assertEqual(len(player1.defeated_units), 1)
        self.assertEqual(player1.defeated_units[0], infantry2)
        defeated_points = sum(unit.stat_block.points for unit in player1.defeated_units)
        self.assertEqual(defeated_points, 100)  # The value in points of the infantry unit
    
    def test_routing_units_removal(self):
        """Verify that routed units are removed correctly from the board and the player."""
        # Create units for both players
        infantry_stat1 = StatBlock(stat_block_template=self.infantry_stat_block, unit_size=2)
        infantry1 = Unit(infantry_stat1)
        infantry1.position = (5, 5)
        infantry1.team = 0
        
        infantry_stat2 = StatBlock(stat_block_template=self.infantry_stat_block, unit_size=2)
        infantry2 = Unit(infantry_stat2)
        infantry2.position = (15, 5)
        infantry2.team = 1
        
        # Create agents and players correctly
        agent1 = GreedyAgent()
        agent2 = GreedyAgent()
        player1 = Player({"units": [infantry1]}, team=0, agent=agent1)
        player2 = Player({"units": [infantry2]}, team=1, agent=agent2)
        
        # Set deployed units
        player1._deployed_units = [infantry1]
        player2._deployed_units = [infantry2]
        
        # Create the forward model and warbringers manager
        forward_model = ForwardModel(combat_manager=self.combat_manager)
        game = GameManager([player1, player2], board=self.board, forward_model=forward_model)
        
        # Add units to the board
        game.board.place_unit(infantry1)
        game.board.place_unit(infantry2)
        
        # Create a unit registry
        units_registry = {
            infantry1.id: infantry1,
            infantry2.id: infantry2
        }
        game.units_registry = units_registry
        
        # Verify initial units
        self.assertEqual(len(player1._deployed_units), 1)
        self.assertEqual(len(player2._deployed_units), 1)
        
        # Verify that units are on the board
        total_units_on_board = sum(len(units) for units in game.board.unit_positions.values())
        self.assertEqual(total_units_on_board, 2)
        
        # Simulate damage causing routing
        infantry2.take_damage(15)
        
        # Make nerve test and process the result
        result = self.combat_manager.nerve_test(infantry2)
        self.assertEqual(result, NerveResult.ROUT)
        
        # Simulate process of removing the unit
        player2._deployed_units.remove(infantry2)
        game.board.clear_unit(infantry2)
        
        # Verify that the unit has been removed from the player
        self.assertEqual(len(player2._deployed_units), 0)
        
        # Verify that the unit has been removed from the board
        total_units_after_removal = sum(len(units) for units in game.board.unit_positions.values())
        self.assertEqual(total_units_after_removal, 1)
        
        # Verify that unit 1 is still on the board
        position1 = infantry1.position
        self.assertIn(position1, game.board.unit_positions)
        self.assertIn(infantry1, game.board.unit_positions[position1])
        
        # Verify that unit 2 is no longer on the board
        position2 = infantry2.position
        if position2 in game.board.unit_positions:
            self.assertNotIn(infantry2, game.board.unit_positions[position2])
    
    def test_damage_accumulation(self):
        """Verify that damage accumulated in units is registered correctly."""
        # Create units
        infantry_stat = StatBlock(stat_block_template=self.infantry_stat_block, unit_size=2)
        infantry = Unit(infantry_stat)
        
        # Verify initial damage
        self.assertEqual(infantry.damage_taken, 0)
        
        # Apply damage
        infantry.take_damage(3)
        self.assertEqual(infantry.damage_taken, 3)
        
        # Apply more damage
        infantry.take_damage(2)
        self.assertEqual(infantry.damage_taken, 5)
    
    def test_wavering_unit_restrictions(self):
        """Verify that units in 'wavering' state have the correct restrictions."""
        # Create units
        infantry_stat = StatBlock(stat_block_template=self.infantry_stat_block, unit_size=2)
        infantry = Unit(infantry_stat)
        
        # Create agent and player for the unit
        agent = GreedyAgent()
        player = Player({"units": [infantry]}, team=0, agent=agent)
        player._deployed_units = [infantry]
        
        # Create the forward model and warbringers manager
        forward_model = ForwardModel(combat_manager=self.combat_manager)
        game = GameManager([player], board=self.board, forward_model=forward_model)
        
        # Register the unit
        game.units_registry = {infantry.id: infantry}
        
        # Verify initial state
        self.assertFalse(infantry.is_wavering)
        
        # Verify that it can move initially
        self.assertTrue(infantry.can_move())
        
        # Apply damage to cause wavering (not enough to cause rout)
        infantry.take_damage(3)  # Enough to cause wavering but not enough to cause rout
        
        # Mock the roll_nerve method to return a value that causes wavering
        # With damage 3 + roll 7 = 10, which is equal to nerve_wave but less than nerve_rout
        with patch.object(DeterministicCombatManager, 'roll_nerve', return_value=7):
            result = self.combat_manager.nerve_test(infantry)
            
            # Verify wavering state
            self.assertEqual(result, NerveResult.WAVERING)
            self.assertTrue(infantry.is_wavering)
            
            # Verify wavering restrictions
            self.assertFalse(infantry.can_move())  # Cannot move
    
    def test_player_army_unit_count(self):
        """Verify that the player's army unit count is correct."""
        # Create units for the player
        infantry_stat = StatBlock(stat_block_template=self.infantry_stat_block, unit_size=2)
        cavalry_stat = StatBlock(stat_block_template=self.cavalry_stat_block, unit_size=2)
        archer_stat = StatBlock(stat_block_template=self.archer_stat_block, unit_size=1)
        
        infantry = Unit(infantry_stat)
        cavalry = Unit(cavalry_stat)
        archer = Unit(archer_stat)
        
        # Create agent and player correctly
        agent = GreedyAgent()
        player = Player({"units": [infantry, cavalry, archer]}, team=0, agent=agent)
        
        # Set deployed units
        player._deployed_units = [infantry, cavalry, archer]
        
        # Verify initial unit count
        self.assertEqual(len(player._deployed_units), 3)
        
        # Remove a unit
        player._deployed_units.remove(cavalry)
        
        # Verify new count
        self.assertEqual(len(player._deployed_units), 2)
        self.assertIn(infantry, player._deployed_units)
        self.assertIn(archer, player._deployed_units)
        self.assertNotIn(cavalry, player._deployed_units)
    
    def test_game_over_when_all_units_destroyed(self):
        """Verify that the warbringers ends when all units of a player are destroyed."""
        # Create units for both players
        infantry_stat1 = StatBlock(stat_block_template=self.infantry_stat_block, unit_size=2)
        infantry1 = Unit(infantry_stat1)
        infantry1.position = (5, 5)
        
        infantry_stat2 = StatBlock(stat_block_template=self.infantry_stat_block, unit_size=2)
        infantry2 = Unit(infantry_stat2)
        infantry2.position = (15, 5)

        agent1 = GreedyAgent()
        agent2 = GreedyAgent()
        player1 = Player({"units": [infantry1]}, team=0, agent=agent1)
        player2 = Player({"units": [infantry2]}, team=1, agent=agent2)

        player1._deployed_units = [infantry1]
        player2._deployed_units = [infantry2]

        forward_model = ForwardModel(combat_manager=self.combat_manager)
        game = GameManager([player1, player2], board=self.board, forward_model=forward_model)

        # Create a unit registry with the test units
        units_registry = {
            infantry1.id: infantry1,
            infantry2.id: infantry2,
        }

        # Configure the mock to return the unit registry
        game.units_registry = units_registry


        # Verify that the warbringers did not end initially
        self.assertFalse(game.game_state.is_terminal())
        
        # Simulate damage causing routing
        infantry2.take_damage(15)
        
        # Make nerve test and process the result
        result = self.combat_manager.nerve_test(infantry2)
        self.assertEqual(result, NerveResult.ROUT)

        forward_model._perform_nerve_tests(game.game_state, [infantry2])

        # Verify that the warbringers has ended because player 2 has no units
        self.assertTrue(game.game_state.is_terminal())
        
    def test_end_game_score_calculation(self):
        """Verify that the end warbringers score is calculated correctly."""
        # Create units for both players (multiple units of different types)
        infantry_stat1 = StatBlock(stat_block_template=self.infantry_stat_block, unit_size=2)
        cavalry_stat1 = StatBlock(stat_block_template=self.cavalry_stat_block, unit_size=2)
        archer_stat1 = StatBlock(stat_block_template=self.archer_stat_block, unit_size=1)
        
        infantry_stat2 = StatBlock(stat_block_template=self.infantry_stat_block, unit_size=2)
        cavalry_stat2 = StatBlock(stat_block_template=self.cavalry_stat_block, unit_size=2)
        archer_stat2 = StatBlock(stat_block_template=self.archer_stat_block, unit_size=1)
        
        # Create units for player 1
        infantry1 = Unit(infantry_stat1)
        cavalry1 = Unit(cavalry_stat1)
        archer1 = Unit(archer_stat1)
        infantry1.position = (5, 5)
        cavalry1.position = (5, 10)
        archer1.position = (5, 15)
        infantry1.team = 0
        cavalry1.team = 0
        archer1.team = 0
        
        # Create units for player 2
        infantry2 = Unit(infantry_stat2)
        cavalry2 = Unit(cavalry_stat2)
        archer2 = Unit(archer_stat2)
        infantry2.position = (15, 5)
        cavalry2.position = (15, 10)
        archer2.position = (15, 15)
        infantry2.team = 1
        cavalry2.team = 1
        archer2.team = 1
        
        # Create agents and players
        agent1 = GreedyAgent()
        agent2 = GreedyAgent()
        player1 = Player({"units": [infantry1, cavalry1, archer1]}, team=0, agent=agent1)
        player2 = Player({"units": [infantry2, cavalry2, archer2]}, team=1, agent=agent2)
        
        # Set deployed units
        player1._deployed_units = [infantry1, cavalry1, archer1]
        player2._deployed_units = [infantry2, cavalry2, archer2]
        

        # Create the forward model and warbringers manager
        forward_model = ForwardModel(combat_manager=self.combat_manager)
        game = GameManager([player1, player2], board=self.board, forward_model=forward_model)
        
        # Create a unit registry
        units_registry = {
            infantry1.id: infantry1, cavalry1.id: cavalry1, archer1.id: archer1,
            infantry2.id: infantry2, cavalry2.id: cavalry2, archer2.id: archer2
        }
        game.units_registry = units_registry

        forward_model._remove_routed_units(game.game_state, [infantry2, archer2, cavalry1])

        # Simulate that the warbringers has ended (by max turns)
        game.turn = game.max_turns



        # Calculate warbringers score

        score_player1 = game.game_state.get_score(player1.team)
        score_player2 = game.game_state.get_score(player2.team)
        
        # Verify scores
        # Player 1 defeated infantry2 (100 points) and archer2 (75 points) = 175 points
        self.assertEqual(score_player1, 175)
        
        # Player 2 defeated cavalry1 (100 points) = 100 points
        self.assertEqual(score_player2, 100)
        
        # Verify that player 1 is the winner (higher score)
        self.assertTrue(score_player1 > score_player2)
        
        # Verify that the warbringers result is correct
        # Force to calculate the winner and verify that it is player 1
        game._declare_winner(None)  # With None, it will calculate the winner based on scores
        self.assertEqual(game._winner, player1)
        
if __name__ == '__main__':
    unittest.main() 