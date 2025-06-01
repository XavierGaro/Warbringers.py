import unittest

from warbringers.agents.agent import MovementOrder
from warbringers.agents.osla_agent import OSLAAgent
from warbringers.agents.osla_multi_agent import OSLAMultiAgent
from warbringers.core.board import Board
from warbringers.combat.deterministic_combat_manager import DeterministicCombatManager
from warbringers.core.game_state import GameState
from warbringers.core.models import UnitType, Movement
from warbringers.core.player import Player
from warbringers.rules.stat_block import StatBlock, StatBlockConfig, StatBlockTemplate, RangedConfig
from warbringers.core.unit import Unit


class TestOSLAScoring(unittest.TestCase):
    """Tests to verify the correct score evaluation in the OSLA Agent."""
    
    def setUp(self):
        """Initial setup for the tests."""
        # Configurations for units of different sizes
        self.troop_config = StatBlockConfig(
            unit_size=1,  # TROOP
            unit_strength=1,
            attacks=6,
            nerve_wave=8,
            nerve_rout=10,
            points=100
        )
        
        self.regiment_config = StatBlockConfig(
            unit_size=2,  # REGIMENT
            unit_strength=2,
            attacks=10,
            nerve_wave=10,
            nerve_rout=12,
            points=150
        )
        
        self.horde_config = StatBlockConfig(
            unit_size=3,  # HORDE
            unit_strength=3,
            attacks=15,
            nerve_wave=12,
            nerve_rout=14,
            points=200
        )
        
        # Basic unit (infantry)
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
        
        # Fast unit (cavalry)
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
            stat_block_configs=[self.troop_config, self.regiment_config],
            unit_size=2,  # REGIMENT by default
            unit_type=UnitType.INFANTRY,
            marker="A",
            ranged_config=self.ranged_config
        )

        # Configure the OSLA agent
        self.osla = OSLAAgent()
        
        # Configure the OSLA Multi agent
        self.osla_multi = OSLAMultiAgent()

        # Create players
        self.player = Player({"units": []}, team=1, agent=self.osla)
        self.enemy = Player({"units": []}, team=2)
        
        # Board for testing
        self.board = Board(30, 30)
        
        # Deterministic combat manager
        self.combat_manager = DeterministicCombatManager()
        


    def create_infantry(self, cost=100):
        # Select configuration based on cost
        if cost == 100:
            unit_size = 1  # TROOP
        elif cost == 150:
            unit_size = 2  # REGIMENT
        else:
            unit_size = 3  # HORDE
            
        infantry_stat = StatBlock(stat_block_template=self.infantry_stat_block, unit_size=unit_size)
        return Unit(infantry_stat)
    
    def create_cavalry(self):
        cavalry_stat = StatBlock(stat_block_template=self.cavalry_stat_block, unit_size=2)
        return Unit(cavalry_stat)
    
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
        


    def test_compare_osla_vs_multi_simple_scenario(self):
        """Compares the results of OSLAAgent and OSLAMultiAgent in a simple scenario."""
        # Create units for the scenario
        unit1 = self.create_infantry()
        unit2 = self.create_infantry()
        enemy = self.create_infantry(200)  # High-value enemy
        
        # Position units
        unit1.position = (10, 10)
        unit2.position = (10, 12)
        enemy.position = (15, 11)  # Equidistant to both units
        
        # Create states for both agents
        game_state_osla = self.create_game_state([unit1, unit2], [enemy])
        
        # Clone player for multi agent
        player_multi = Player({"units": []}, team=1, agent=self.osla_multi)
        player_multi._deployed_units = [unit1, unit2]
        
        # Create state for osla_multi
        game_state_multi = GameState([player_multi, self.enemy], self.board)
        
        # Create simple movement orders
        move_orders = [
            MovementOrder(unit1.id, Movement.MOVE, source_position = (0,0), target_position =(11, 10)),
            MovementOrder(unit1.id, Movement.HALT, source_position = (0,0), target_position =unit1.position),
            MovementOrder(unit2.id, Movement.MOVE, source_position = (0,0), target_position =(11, 12)),
            MovementOrder(unit2.id, Movement.HALT, source_position = (0,0), target_position =unit2.position)
        ]
        
        # Get the best orders according to each agent
        best_orders_osla = self.osla._select_best_movement_orders(game_state_osla, move_orders)
        best_orders_multi = self.osla_multi._select_best_movement_orders(game_state_multi, move_orders)
        
        # Verify that both agents return the same number of orders
        self.assertEqual(len(best_orders_osla), len(best_orders_multi))
        
        # We cannot guarantee that they will return exactly the same orders,
        # but we can verify that all unit IDs are represented
        osla_unit_ids = [order.unit_id for order in best_orders_osla]
        multi_unit_ids = [order.unit_id for order in best_orders_multi]
        
        self.assertEqual(set(osla_unit_ids), set(multi_unit_ids))
    
    def test_compare_osla_vs_multi_complex_scenario(self):
        """Compares the results of OSLAAgent and OSLAMultiAgent in a more complex scenario."""
        # Create 3 friendly units
        infantry1 = self.create_infantry()
        infantry2 = self.create_infantry()
        archer = self.create_archer()
        
        # Create 2 enemy units
        enemy1 = self.create_infantry(150)
        enemy2 = self.create_infantry(200)
        
        # Position units
        infantry1.position = (10, 10)
        infantry2.position = (12, 10)
        archer.position = (8, 10)
        
        enemy1.position = (15, 9)
        enemy2.position = (15, 11)
        
        # Create states for both agents
        game_state_osla = self.create_game_state([infantry1, infantry2, archer], [enemy1, enemy2])
        
        # Clone player for multi agent
        player_multi = Player({"units": [infantry1, infantry2, archer]}, team=1, agent=self.osla_multi)
        player_multi._deployed_units = [infantry1, infantry2, archer]

        self.enemy.units = [enemy1, enemy2]
        
        # Create state for osla_multi
        game_state_multi = GameState([player_multi, self.enemy], self.board)
        
        # Create movement orders
        move_orders = []
        
        # Orders for infantry1
        move_orders.extend([
            MovementOrder(infantry1.id, Movement.MOVE, source_position = (0,0), target_position =(11, 10)),
            MovementOrder(infantry1.id, Movement.HALT, source_position = (0,0), target_position =infantry1.position)
        ])
        
        # Orders for infantry2
        move_orders.extend([
            MovementOrder(infantry2.id, Movement.MOVE, source_position = (0,0), target_position =(13, 10)),
            MovementOrder(infantry2.id, Movement.HALT, source_position = (0,0), target_position =infantry2.position)
        ])
        
        # Orders for the archer
        move_orders.extend([
            MovementOrder(archer.id, Movement.HALT, source_position = (0,0), target_position =archer.position)  # The archer can only stay still
        ])
        
        # Get the best orders according to each agent
        best_orders_osla = self.osla._select_best_movement_orders(game_state_osla, move_orders)
        best_orders_multi = self.osla_multi._select_best_movement_orders(game_state_multi, move_orders)
        
        # Get represented units
        osla_unit_ids = [order.unit_id for order in best_orders_osla]
        multi_unit_ids = [order.unit_id for order in best_orders_multi]
        
        # Verify that all units that can move have orders
        expected_unit_ids = {infantry1.id, infantry2.id, archer.id}
        self.assertTrue(set(osla_unit_ids).issubset(expected_unit_ids))
        self.assertTrue(set(multi_unit_ids).issubset(expected_unit_ids))
        
        # Verify order types
        osla_order_types = [order.movement_type for order in best_orders_osla]
        multi_order_types = [order.movement_type for order in best_orders_multi]
        
        # At least one agent should include a HALT (stay still to shoot with the archer)
        self.assertTrue(Movement.HALT in osla_order_types or Movement.HALT in multi_order_types)


if __name__ == '__main__':
    unittest.main() 