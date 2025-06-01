import shutil
import unittest
from pathlib import Path

from warbringers.agents import GreedyAgent
from warbringers.core.board import Board
from warbringers.combat.combat_manager import CombatManager
from warbringers.core.forward_model import ForwardModel
from warbringers.core.game_manager import GameManager
from warbringers.utils.game_stats import GameStats
from warbringers.core.models import UnitType, Movement
from warbringers.core.player import Player
from warbringers.rules.stat_block import StatBlock, StatBlockConfig, StatBlockTemplate
from warbringers.core.unit import Unit


class TestOrdersLog(unittest.TestCase):
    """Test to verify the registration of orders."""

    def setUp(self):
        """Setup for each test."""
        # Create temporary directory for logs
        self.test_dir = Path("test_output")
        self.test_dir.mkdir(exist_ok=True)

        # Create a board for testing
        self.board = Board(width=30, height=30)

        # Unit configuration for testing
        regiment_config = StatBlockConfig(
            unit_size=2,  # REGIMENT
            unit_strength=2,
            attacks=10,
            nerve_wave=10,
            nerve_rout=12,
            points=100
        )

        # Regular infantry unit
        infantry_stat = StatBlock(stat_block_template=StatBlockTemplate(
            name="Test Unit",
            speed=5,
            melee=4,
            ranged=0,
            defense=4,
            height=2,
            stat_block_configs=[regiment_config],
            unit_size=2,  # REGIMENT
            unit_type=UnitType.INFANTRY,
            marker="I"),
            unit_size=2
        )


        # Create units
        self.unit1 = Unit(infantry_stat)
        self.unit1.position = (5, 5)
        self.unit1.team = 0

        self.unit2 = Unit(infantry_stat)
        self.unit2.position = (10, 5)
        self.unit2.team = 1

        # Configure the agent and GameManager for testing
        self.agent = GreedyAgent()

        # Create players
        self.player1 = Player({"units": [self.unit1]}, 0, agent=self.agent)
        self.player2 = Player({"units": [self.unit2]}, 1)

        self.player1._deployed_units = [self.unit1]
        self.player2._deployed_units = [self.unit1]
        
        # Create warbringers manager
        self.stats = GameStats()
        self.game_manager = GameManager([self.player1, self.player2], self.board, stats_collector=self.stats)
        
        # Register units
        self.game_manager.register_unit(self.unit1)
        self.game_manager.register_unit(self.unit2)


    def tearDown(self):
        """Cleanup after each test."""
        # Remove temporary directory
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)

    def test_register_and_export_orders(self):
        """Test to register and export orders with correct names."""
        # Register simulated orders
        
        # Deployment order
        self.stats.record_order(
            turn=0, 
            order_type='DEPLOYMENT', 
            team_id=0, 
            unit_id=self.unit1.id,
            to_pos=(5, 5),
            order_details=''
        )
        
        self.stats.record_order(
            turn=0, 
            order_type='DEPLOYMENT', 
            team_id=1, 
            unit_id=self.unit2.id,
            to_pos=(10, 5),
            order_details=''
        )
        
        # Movement order
        self.stats.record_order(
            turn=1, 
            order_type='MOVEMENT', 
            team_id=1, 
            unit_id=self.unit1.id,
            from_pos=(10, 10), 
            to_pos=(11, 10),
            order_details='MOVE'
        )
        
        self.stats.record_order(
            turn=1, 
            order_type='MOVEMENT', 
            team_id=2, 
            unit_id=self.unit2.id,
            target_id=self.unit1.id,
            from_pos=(12, 10), 
            to_pos=(11, 10), 
            order_details='CHARGE'
        )
        
        self.stats.record_order(
            turn=1, 
            order_type='RANGED', 
            team_id=1, 
            unit_id=self.unit1.id,
            target_id=self.unit2.id
        )
        
        self.stats.record_order(
            turn=1, 
            order_type='MELEE', 
            team_id=1, 
            unit_id=self.unit1.id,
            target_id=self.unit2.id
        )
        
        self.stats.record_order(
            turn=1, 
            order_type='MELEE', 
            team_id=2, 
            unit_id=self.unit2.id,
            target_id=self.unit1.id
        )
        
        # Export orders
        log_file = self.test_dir / "orders_test.log"
        result = self.stats.export_orders_log(log_file, self.game_manager)
        
        # Verify that the export was successful
        self.assertTrue(result)
        self.assertTrue(log_file.exists())
        
        # Read the file content
        with open(log_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Verify that the content has the correct format
        self.assertIn("=== TURN 0 ===", content)
        self.assertIn("--- TEAM 0 ---", content)
        self.assertIn("--- TEAM 1 ---", content)
        self.assertIn(str(f"[DeploymentOrder] Test Unit[{self.unit1.id}] deployed at (5, 5)"), content)
        self.assertIn(str(f"[DeploymentOrder] Test Unit[{self.unit2.id}] deployed at (10, 5)"), content)
        
        self.assertIn("=== TURN 1 ===", content)
        self.assertIn("--- TEAM 1 ---", content)
        self.assertIn("--- TEAM 2 ---", content)
        self.assertIn(str(f"[MovementOrder] Test Unit[{self.unit1.id}] MOVE from (10, 10) to (11, 10)"), content)
        self.assertIn(str(f"[MovementOrder] Test Unit[{self.unit2.id}] CHARGE from (12, 10) to (11, 10) against Test Unit[{self.unit1.id}]"), content)
        self.assertIn(str(f"[RangedOrder] Test Unit[{self.unit1.id}] at (5, 5) shoots at Test Unit[{self.unit2.id}]"), content)
        self.assertIn(str(f"[MeleeOrder] Test Unit[{self.unit1.id}] at (5, 5) attacks Test Unit[{self.unit2.id}]"), content)
        self.assertIn(str(f"[MeleeOrder] Test Unit[{self.unit2.id}] at (10, 5) attacks Test Unit[{self.unit1.id}]"), content)

    def test_integration_with_forward_model(self):
        """Integration test with the forward model and warbringers state."""
        # Set up forward model
        forward_model = ForwardModel(combat_manager=CombatManager())
        
        # Simulate records from the forward model
        game_state = self.game_manager.game_state
        game_state.turn = 2
        
        # Register different types of orders manually
        
        # Normal movement
        forward_model._register_movement_order(
            game_state, 
            self.unit1, 
            (10, 10), # original position
            (15, 10), # destination
            Movement.MOVE,
            None
        )
        
        # Charge
        forward_model._register_movement_order(
            game_state, 
            self.unit2, 
            (12, 10), 
            (15, 10), 
            Movement.CHARGE,
            self.unit1
        )
        
        # Ranged attack
        forward_model._register_ranged_order(
            game_state, 
            self.unit1, 
            self.unit2
        )
        
        # Melee
        forward_model._register_melee_order(
            game_state, 
            self.unit1, 
            self.unit2
        )
        
        # Export orders
        log_file = self.test_dir / "orders_integration_test.log"
        result = self.stats.export_orders_log(log_file, self.game_manager)
        
        # Verify that the export was successful
        self.assertTrue(result)
        self.assertTrue(log_file.exists())
        
        # Read the file content
        with open(log_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Print content for debugging
        print(content)
        
        # Verify that the content has the correct format
        self.assertIn("=== TURN 3 ===", content)
        self.assertIn("--- TEAM 0 ---", content)
        self.assertIn("--- TEAM 1 ---", content)
        self.assertIn(str(f"[MovementOrder] Test Unit[{self.unit1.id}] MOVE"), content)
        self.assertIn(str(f"[MovementOrder] Test Unit[{self.unit2.id}] CHARGE"), content)
        self.assertIn(str(f"[RangedOrder] Test Unit[{self.unit1.id}] at (5, 5) shoots at Test Unit[{self.unit2.id}]"), content)
        self.assertIn(str(f"[MeleeOrder] Test Unit[{self.unit1.id}] at (5, 5) attacks Test Unit[{self.unit2.id}]"), content)


if __name__ == '__main__':
    unittest.main() 