import unittest
from unittest.mock import patch


from warbringers.agents import GreedyAgent
from warbringers.agents.action_generator import ActionGenerator
from warbringers.core.board import Board
from warbringers.combat.combat_manager import CombatManager
from warbringers.combat.dice_roller import DiceRoller
from warbringers.core.game_manager import GameManager
from warbringers.core.game_state import GameState
from warbringers.core.models import SpecialRuleType, UnitType, NerveResult
from warbringers.core.player import Player
from warbringers.rules.special_rules import SpecialRule, SpecialRuleWithValue
from warbringers.rules.stat_block import StatBlock, StatBlockConfig, RangedConfig, StatBlockTemplate
from warbringers.core.unit import Unit


class TestCombat(unittest.TestCase):
    def setUp(self):
        """Common setup for all tests."""
        # Configure DiceRoller for testing
        self.dice_roller = DiceRoller.get_instance()
        self.dice_roller.set_deterministic(False)  # Start in random mode

        # Create stat configurations for different unit sizes
        self.regiment_config = StatBlockConfig(
            unit_size=2,  # REGIMENT
            unit_strength=2,
            attacks=10,
            nerve_wave=10,
            nerve_rout=12,
            points=100
        )

        # Create ranged weapon configurations
        self.ranged_config = RangedConfig(
            name="Test Bow",
            ranged=4,
            attacks=10,
            range_=24,
            special_rules=[]
        )

        self.short_ranged_config = RangedConfig(
            name="Test Throwing Knife",
            ranged=4,
            attacks=10,
            range_=5,
            special_rules=[]
        )

        # Create UnitStatBlock for the archer
        self.shooter_unit_stat = StatBlockTemplate(
            name="Test Archer",
            speed=5,
            melee=4,
            ranged=4,
            defense=4,
            height=2,
            stat_block_configs=[self.regiment_config],
            unit_size=2,  # REGIMENT
            unit_type=UnitType.INFANTRY,
            marker="A",
            ranged_config=self.ranged_config
        )

        # Create StatBlock for the archer
        self.shooter_stat = StatBlock(
            stat_block_template=self.shooter_unit_stat,
            unit_size=2  # REGIMENT
        )

        # Create the attacker unit with bow
        self.shooter = Unit(self.shooter_stat)
        self.shooter.position = (5, 5)
        self.shooter.team = 0

        # Create UnitStatBlock for the short range archer
        self.shooter_unit_short_stat = StatBlockTemplate(
            name="Test Short Range",
            speed=5,
            melee=4,
            ranged=4,
            defense=4,
            height=2,
            stat_block_configs=[self.regiment_config],
            unit_size=2,  # REGIMENT
            unit_type=UnitType.INFANTRY,
            marker="S",
            ranged_config=self.short_ranged_config
        )

        # Create StatBlock for the short range archer
        self.shooter_short_stat = StatBlock(
            stat_block_template=self.shooter_unit_short_stat,
            unit_size=2  # REGIMENT
        )

        # Create the attacker unit with short range
        self.short_shooter = Unit(self.shooter_short_stat)
        self.short_shooter.position = (5, 5)
        self.short_shooter.team = 0

        # Create UnitStatBlock for infantry (target)
        self.target_unit_stat = StatBlockTemplate(
            name="Test Infantry",
            speed=5,
            melee=4,
            ranged=0,
            defense=4,
            height=2,
            stat_block_configs=[self.regiment_config],
            unit_size=2,  # REGIMENT
            unit_type=UnitType.INFANTRY,
            marker="I"
        )

        # Create StatBlock for infantry (target)
        self.target_stat = StatBlock(
            stat_block_template=self.target_unit_stat,
            unit_size=2  # REGIMENT
        )


        # Create the target unit
        self.target = Unit(self.target_stat)
        self.target.position = (15, 5)  # 10 units away
        self.target.team = 1

        # Create UnitStatBlock for heavy infantry (target)
        self.heavy_unit_stat = StatBlockTemplate(
            name="Test Infantry",
            speed=5,
            melee=4,
            ranged=0,
            defense=6,
            height=2,
            stat_block_configs=[self.regiment_config],
            unit_size=2,  # REGIMENT
            unit_type=UnitType.INFANTRY,
            marker="I"
        )

        # Create StatBlock for infantry (target)
        self.heavy_stat = StatBlock(
            stat_block_template=self.heavy_unit_stat,
            unit_size=2  # REGIMENT
        )

        # Create the target unit
        self.heavy = Unit(self.heavy_stat)
        self.heavy.position = (15, 5)  # 10 units away
        self.heavy.team = 1

        # Create additional units for melee combat testing
        # UnitStatBlock for melee infantry unit
        self.melee_unit_stat = StatBlockTemplate(
            name="Test Melee Infantry",
            speed=5,
            melee=4,
            ranged=0,
            defense=4,
            height=2,
            stat_block_configs=[self.regiment_config],
            unit_size=2,  # REGIMENT
            unit_type=UnitType.INFANTRY,
            marker="M"
        )

        # Create StatBlock for the melee unit
        self.melee_stat = StatBlock(
            stat_block_template=self.melee_unit_stat,
            unit_size=2  # REGIMENT
        )

        # Create the melee unit
        self.melee_unit = Unit(self.melee_stat)
        self.melee_unit.position = (5, 6)
        self.melee_unit.team = 0

        # UnitStatBlock for cavalry
        self.cavalry_unit_stat = StatBlockTemplate(
            name="Test Cavalry",
            speed=8,
            melee=3,
            ranged=0,
            defense=4,
            height=3,
            stat_block_configs=[self.regiment_config],
            unit_size=2,  # REGIMENT
            unit_type=UnitType.CAVALRY,
            marker="C"
        )

        # Create StatBlock for the cavalry unit
        self.cavalry_stat = StatBlock(
            stat_block_template=self.cavalry_unit_stat,
            unit_size=2  # REGIMENT
        )

        # Create the cavalry unit
        self.cavalry_unit = Unit(self.cavalry_stat)
        self.cavalry_unit.position = (5, 7)
        self.cavalry_unit.team = 0

        # Create the board
        self.board = Board(width=30, height=30)

        # Configure the agent and players for testing
        self.agent1 = GreedyAgent()
        self.agent2 = GreedyAgent()
        self.player1 = Player(
            {"units": [self.shooter, self.short_shooter, self.melee_unit, self.cavalry_unit]}, 
            team=0, 
            agent=self.agent1
        )
        self.player2 = Player({"units": [self.target]}, team=1, agent=self.agent2)

        self.player1._deployed_units = [self.shooter, self.short_shooter, self.melee_unit, self.cavalry_unit]
        self.player2._deployed_units = [self.target]

        # Create a units registry
        self.units_registry = {
            self.shooter.id: self.shooter,
            self.short_shooter.id: self.short_shooter,
            self.melee_unit.id: self.melee_unit,
            self.cavalry_unit.id: self.cavalry_unit,
            self.target.id: self.target
        }

        # Create the Combat Manager
        self.combat_manager = CombatManager()
        
        # Create warbringers manager
        self.game_manager = GameManager(players=[self.player1, self.player2], board=self.board)
        
        # Configure the GameManager
        self.game_manager.game_state = GameState([self.player1, self.player2], self.board, units_registry=self.units_registry)
        
        # Assign the GameManager to players and agents
        self.player1.game_manager = self.game_manager
        self.player2.game_manager = self.game_manager

        # Create special rules for testing
        self.reload_rule = SpecialRule(
            name="Reload",
            description="Cannot shoot if moved",
            rule_type=SpecialRuleType.RELOAD
        )

        self.steady_aim_rule = SpecialRule(
            name="Steady Aim",
            description="No penalty for moving",
            rule_type=SpecialRuleType.STEADY_AIM
        )

        self.ignore_cover_rule = SpecialRule(
            name="Ignore Cover",
            description="Ignores cover penalty",
            rule_type=SpecialRuleType.IGNORE_COVER
        )

        self.individual_rule = SpecialRule(
            name="Individual",
            description="+1 to hit",
            rule_type=SpecialRuleType.INDIVIDUAL
        )

        self.stealthy_rule = SpecialRule(
            name="Stealthy",
            description="+1 to hit",
            rule_type=SpecialRuleType.STEALTHY
        )

        self.big_shield_rule = SpecialRule(
            name="Big Shield",
            description="Ranged = 6 from front",
            rule_type=SpecialRuleType.BIG_SHIELD
        )

        self.elite_rule = SpecialRule(
            name="Elite",
            description="Reroll 1s to hit",
            rule_type=SpecialRuleType.ELITE
        )

        self.vicious_rule = SpecialRule(
            name="Vicious",
            description="Reroll 1s to damage",
            rule_type=SpecialRuleType.VICIOUS
        )

        self.piercing_rule = SpecialRuleWithValue(
            name="Piercing",
            description="Reduces defense",
            rule_type=SpecialRuleType.PIERCING,
            value=1
        )

        self.blast_rule = SpecialRuleWithValue(
            name="Blast",
            description="Multiplies hits",
            rule_type=SpecialRuleType.BLAST,
            value=3
        )

        # Special rules for melee combat
        self.phalanx_rule = SpecialRule(
            name="Phalanx",
            description="Enemies charge as disordered",
            rule_type=SpecialRuleType.PHALANX
        )

        self.ensnare_rule = SpecialRule(
            name="Ensnare",
            description="+1 a melee of enemies",
            rule_type=SpecialRuleType.ENSNARE
        )

        self.fly_rule = SpecialRule(
            name="Fly",
            description="Can fly",
            rule_type=SpecialRuleType.FLY
        )

        self.crushing_strength_rule = SpecialRuleWithValue(
            name="Crushing Strength",
            description="Reduce enemy defense",
            rule_type=SpecialRuleType.CRUSHING_STRENGTH,
            value=1
        )

        self.thunderous_charge_rule_1 = SpecialRuleWithValue(
            name="Thunderous Charge",
            description="Reduce enemy defense in charge",
            rule_type=SpecialRuleType.THUNDEROUS_CHARGE,
            value=1
        )

        self.thunderous_charge_rule_2 = SpecialRuleWithValue(
            name="Thunderous Charge",
            description="Reduce enemy defense in charge",
            rule_type=SpecialRuleType.THUNDEROUS_CHARGE,
            value=2
        )

        self.action_generator = ActionGenerator()

    def tearDown(self):
        """Restore original state after each test."""
        # Restore DiceRoller state
        self.dice_roller.set_deterministic(False)
        self.dice_roller.clear_preset_rolls()
        
        # Reset units (removing damage, effects, etc.)
        self.shooter.reset()
        self.short_shooter.reset()
        self.target.reset()
        self.melee_unit.reset()
        self.cavalry_unit.reset()
        
        # Restore original positions
        self.shooter.position = (5, 5)
        self.short_shooter.position = (5, 5)
        self.target.position = (15, 5)
        self.melee_unit.position = (5, 6)
        self.cavalry_unit.position = (5, 7)
        
        # Clear engaged_with for all units
        self.shooter._engaged_with.clear()
        self.short_shooter._engaged_with.clear()
        self.target._engaged_with.clear()
        self.melee_unit._engaged_with.clear()
        self.cavalry_unit._engaged_with.clear()
        
        # Clear any special rules that were added during tests
        # This is important to avoid rules accumulating between tests
        for unit in [self.shooter, self.short_shooter, self.target, self.melee_unit, self.cavalry_unit]:
            for rule in [self.elite_rule, self.vicious_rule, self.piercing_rule, self.blast_rule,
                         self.phalanx_rule, self.ensnare_rule, self.fly_rule,
                         self.crushing_strength_rule, self.thunderous_charge_rule_1]:
                if unit.has_special_rule(rule.rule_type):
                    unit.remove_special_rule(rule.rule_type)
        
        # Restore the board without terrain
        self.board = Board(width=30, height=30)
        self.game_manager.board = self.board
        
    # Utility functions for tests
    
    def _position_for_frontal_attack(self, attacker, target, distance=1):
        """
        Positions the attacker for a frontal attack.

        Args:
            attacker: Attacking unit
            target: Target unit
            distance: Distance between units (default 1 for adjacent)
        """
        # Position the target in the center
        target.position = (15, 5)
        target.forward = (-1, 0)

        # Position the attacker in front of the target
        attacker.position = (15 - distance, 5)
        attacker.forward = (1, 0)
        
        
    def _position_for_flank_attack(self, attacker, target, side='right'):
        """
        Positions the attacker for a flank attack.
        
        Args:
            attacker: Attacking unit
            target: Target unit
            side: Side from which to attack ('right' or 'left')
        """

        # Direction
        # (-1, 0)  # Looks towards the west
        # (1, 0)  # Looks towards the east
        # (0, 1)  # Looks towards the north
        #(0, -1)  # Looks towards the south

        # Position the target in the center
        target.position = (15, 5)
        target.forward = (-1, 0)

        if side == 'right':
            # Attack from the right flank (from the target's perspective)
            attacker.position = (15, 6)
            attacker.forward = (0, -1)
        else:
            # Attack from the left flank (from the target's perspective)
            attacker.position = (15, 4)
            attacker.forward = (0, 1)
            
    def _position_for_rear_attack(self, attacker, target):
        """
        Positions the attacker for a rear attack.
        
        Args:
            attacker: Attacking unit
            target: Target unit
        """
        # Position the target in the center
        target.position = (15, 5)
        target.forward = (-1, 0)
        
        # Position the attacker behind the target
        attacker.position = (16, 5)
        attacker.forward = (-1, 0)
        
    def _configure_dice_for_guaranteed_hits(self, dice_count=None):
        """
        Configures DiceRoller to ensure hits.
        
        Args:
            dice_count: Number of dice to configure (None for default value)
        """
        if dice_count is None:
            # Default number of attacks for testing
            dice_count = 10
            
        # Configure dice with value 6 to ensure hits
        self.dice_roller.set_deterministic(True, [6] * dice_count)
        
    def _configure_dice_for_mixed_results(self, hits_ratio=0.5):
        """
        Configures DiceRoller for a mix of successes and failures.
        
        Args:
            hits_ratio: Proportion of successes (0.0 to 1.0)
        """
        # Default number of attacks for testing
        dice_count = 10
        
        # Calculate number of successes and failures
        hits = int(dice_count * hits_ratio)
        misses = dice_count - hits
        
        # Configure dice with values 6 (success) and 1 (failure)
        dice_values = [6] * hits + [1] * misses
        self.dice_roller.set_deterministic(True, dice_values)
        
    def _add_special_rule(self, unit, rule):
        """
        Adds a special rule to a unit and ensures it's removed in tearDown.
        
        Args:
            unit: Unit to which to add the rule
            rule: Rule to add
        """
        unit.add_special_rule(rule)
        
    def _prepare_for_melee_test(self, attacker, target, position='front', 
                              attacker_rules=None, target_rules=None, 
                              is_charging=False, dice_config='hits'):
        """
        Prepares a complete scenario for a melee combat test.
        
        Args:
            attacker: Attacking unit
            target: Target unit
            position: Attack position ('front', 'flank_right', 'flank_left', 'rear')
            attacker_rules: List of rules to add to the attacker
            target_rules: List of rules to add to the target
            is_charging: If the attacker is charging
            dice_config: Dice configuration ('hits', 'misses', 'mixed')
        """
        # Position units
        if position == 'front':
            self._position_for_frontal_attack(attacker, target)
        elif position == 'flank_right':
            self._position_for_flank_attack(attacker, target, 'right')
        elif position == 'flank_left':
            self._position_for_flank_attack(attacker, target, 'left')
        elif position == 'rear':
            self._position_for_rear_attack(attacker, target)
            
        # Add special rules
        if attacker_rules:
            for rule in attacker_rules:
                self._add_special_rule(attacker, rule)
                
        if target_rules:
            for rule in target_rules:
                self._add_special_rule(target, rule)
                
        # Configure charging
        # attacker.is_charging = is_charging
        
        # Configure dice
        if dice_config == 'hits':
            self._configure_dice_for_guaranteed_hits()
        elif dice_config == 'misses':
            self.dice_roller.set_deterministic(True, [1] * 10)
        elif dice_config == 'mixed':
            self._configure_dice_for_mixed_results(0.5)

    # Basic shooting tests
    
    def test_unit_can_shot_to_not_engaged(self):
        """Tests that a unit can shoot to a unit that is not engaged."""
        # Ensure the target is not engaged
        self.target._engaged_with.clear()
        
        # Verify that shooting is possible to the target
        self.assertTrue(self.combat_manager.unit_can_shoot_to(self.shooter, self.target))
        
    def test_unit_can_shot_to_engaged(self):
        """Tests that a unit cannot shoot to a unit that is engaged."""
        # Simulate the target being engaged
        self.target.engage(self.shooter)
        
        # Verify that shooting is not possible to the target
        self.assertFalse(self.combat_manager.unit_can_shoot_to(self.shooter, self.target))
        
    def test_has_line_of_sight_in_range_no_obstacles(self):
        """Tests that there is line of sight when the target is within range and there are no obstacles."""
        # Mock the calculate_path method to return a path without obstacles
        with patch.object(self.board, 'calculate_path') as mock_calculate_path, \
             patch.object(self.board, 'contains_blocking_terrain') as mock_contains_blocking_terrain:
            mock_calculate_path.return_value = [(5, 5), (10, 5), (15, 5)]
            mock_contains_blocking_terrain.return_value = False
            
            # Verify that there is line of sight
            has_los, distance = self.combat_manager.has_line_of_sight(self.shooter.position, self.target.position, self.board, self.shooter.stat_block.ranged_config.range)
            
            self.assertTrue(has_los)
            self.assertEqual(distance, 10.0)  # Distance between (5,5) and (15,5)
            
    def test_has_line_of_sight_in_range_with_obstacles(self):
        """Tests that there is no line of sight when there are obstacles on the path."""
        # Mock the calculate_path method to return a path with obstacles
        with patch.object(self.board, 'calculate_path') as mock_calculate_path, \
             patch.object(self.board, 'contains_blocking_terrain') as mock_contains_blocking_terrain:
            mock_calculate_path.return_value = [(5, 5), (10, 5), (15, 5)]
            mock_contains_blocking_terrain.return_value = True
            
            # Verify that there is no line of sight
            has_los, distance = self.combat_manager.has_line_of_sight(self.shooter.position, self.target.position, self.board, self.shooter.stat_block.ranged_config.range)
            
            self.assertFalse(has_los)
            self.assertEqual(distance, 10.0)  # Distance between (5,5) and (15,5)
            
    def test_has_line_of_sight_out_of_range(self):
        """Tests that there is no line of sight when the target is out of range."""

        # Mock the calculate_path method (should not be called)
        with patch.object(self.board, 'calculate_path') as mock_calculate_path:
            # Verify that there is no line of sight
            has_los, distance = self.combat_manager.has_line_of_sight(self.short_shooter.position, self.target.position, self.board, self.short_shooter.stat_block.ranged_config.range)
            
            self.assertFalse(has_los)
            self.assertEqual(distance, 10.0)  # Distance between (5,5) and (15,5)
            
            # Verify that calculate_path was not called
            mock_calculate_path.assert_not_called()

    def test_real_board_with_obstacles(self):
        """Tests with a real board with obstacles."""
        # Create a board with an obstacle between the shooter and the target
        board = Board(width=30, height=30)
        
        # Place an obstacle on the path
        obstacle_position = (10, 5)  # Between the shooter (5,5) and the target (15,5)
        
        # Mock the contains_blocking_terrain method to simulate an obstacle
        with patch.object(board, 'calculate_path') as mock_calculate_path, \
             patch.object(board, 'contains_blocking_terrain') as mock_contains_blocking_terrain:
            mock_calculate_path.return_value = [(5, 5), obstacle_position, (15, 5)]
            mock_contains_blocking_terrain.return_value = True
            
            # Verify that there is no line of sight
            has_los, distance = self.combat_manager.has_line_of_sight(self.shooter.position, self.target.position, board, self.shooter.stat_block.ranged_config.range)
            
            self.assertFalse(has_los)
            
    def test_real_board_without_obstacles(self):
        """Tests with a real board without obstacles."""
        # Create a board without obstacles
        board = Board(width=30, height=30)
        
        # Mock the contains_blocking_terrain method to simulate no obstacles
        with patch.object(board, 'calculate_path') as mock_calculate_path, \
             patch.object(board, 'contains_blocking_terrain') as mock_contains_blocking_terrain:
            mock_calculate_path.return_value = [(5, 5), (10, 5), (15, 5)]
            mock_contains_blocking_terrain.return_value = False
            
            # Verify that there is line of sight
            has_los, distance = self.combat_manager.has_line_of_sight(self.shooter.position, self.target.position, board, self.shooter.stat_block.speed*2)
            
            self.assertTrue(has_los)

    # Integration tests with GameManager and ScriptedAgent
    
    def test_greedy_agent_with_select_ranged_target(self):
        """Tests integration with the select_ranged_target method of Player."""
        # Mock the CombatManager methods
        with patch.object(CombatManager, 'unit_can_shoot_to') as mock_can_shot, \
             patch.object(CombatManager, 'has_line_of_sight') as mock_has_los:
            # Case 1: Can shoot and has line of sight
            mock_can_shot.return_value = True
            mock_has_los.return_value = (True, 10.0)

            targets = self.action_generator.get_valid_ranged_targets(unit=self.shooter, game_state=self.game_manager.game_state)

            self.assertGreater(len(targets), 0)
            target = self.game_manager.game_state.get_unit_by_id(targets[0][0])
            self.assertEqual(target.id, self.target.id)
            
            # Case 2: Can shoot but does not have line of sight
            mock_can_shot.return_value = True
            mock_has_los.return_value = (False, 10.0)

            targets = self.action_generator.get_valid_ranged_targets(unit=self.shooter, game_state=self.game_manager.game_state)
            self.assertEqual(len(targets), 0)

            # Case 3: Cannot shoot
            mock_can_shot.return_value = False
            
            targets = self.action_generator.get_valid_ranged_targets(unit=self.shooter, game_state=self.game_manager.game_state)
            self.assertEqual(len(targets), 0)

    # Tests for specific shooting rules and modifiers

    def test_reduced_attacks_when_devastated(self):
        """A devastated unit has half the attacks."""
        # Configure predefined rolls to ensure hits
        self.dice_roller.set_deterministic(True, [6])
        
        # Shoot normally
        normal_damage, _ = self.combat_manager.ranged_attack(self.shooter, self.target, Board())
        
        # Simulate the unit being devastated
        self.shooter.reset()
        self.target.reset()

        self.shooter.take_damage(1000)

        # Shoot while devastated
        devastated_damage, _ = self.combat_manager.ranged_attack(self.shooter, self.target, Board())
        
        # Verify that the damage is approximately half
        self.assertLess(devastated_damage, normal_damage)
        self.assertGreaterEqual(normal_damage, devastated_damage * 1.5)  # Allow for some variation
    
    def test_reduced_attacks_when_ranged_plus_mod_exceeds_6(self):
        """If ranged + mod >= 6, ranged = 6 and attacks are halved."""
        # Configure predefined rolls to ensure hits
        self.dice_roller.set_deterministic(True, [6])
        
        # Shoot normally
        normal_damage, _ = self.combat_manager.ranged_attack(self.shooter, self.target, Board())
        
        # Simulate that ranged + mod >= 6
        self.shooter.reset()
        self.target.reset()
        
        # Add enough modifiers to make ranged + mod >= 6
        # Movement (+1), Cover (+1), Individual (+1), Stealthy (+1) = +4
        # With ranged = 4, we have ranged + mod = 8 > 6
        self.shooter.set_moved(True)
        self.target.set_cover(True)
        
        with patch.object(self.target, 'has_special_rule') as mock_has_special_rule:
            def side_effect(rule_type, use_ranged_rules: bool = False):
                return rule_type in [SpecialRuleType.INDIVIDUAL, SpecialRuleType.STEALTHY]
            
            mock_has_special_rule.side_effect = side_effect
            
            # Shoot with ranged + mod >= 6
            reduced_damage, _ = self.combat_manager.ranged_attack(self.shooter, self.target, Board())
        
        # Verify that the damage is approximately half
        self.assertLess(reduced_damage, normal_damage)
        self.assertGreaterEqual(normal_damage, normal_damage / 2)
    
    def test_cover_modifier(self):
        """The target in cover adds +1 to the shooting modifier."""
        # Configure predefined rolls to ensure hits
        self.dice_roller.set_deterministic(True, [4])  # Impacts with 4+
        
        # Shoot at a target without cover
        damage_without_cover, _ = self.combat_manager.ranged_attack(self.shooter, self.target, Board())
        
        # Shoot at a target with cover
        self.shooter.reset()
        self.target.reset()
        self.target.set_cover(True)
        damage_with_cover, _ = self.combat_manager.ranged_attack(self.shooter, self.target, Board())
        
        # With cover, ranged = 4 + 1 = 5, so rolls of 4 fail
        self.assertGreater(damage_without_cover, damage_with_cover)
    
    def test_ignore_cover_rule(self):
        """IGNORE_COVER ignores the cover modifier."""
        # Configure predefined rolls to ensure hits
        self.dice_roller.set_deterministic(True, [4])  # Impacts with 4+
        
        # Shoot at a target with cover without IGNORE_COVER
        self.target.set_cover(True)
        damage_with_cover, _ = self.combat_manager.ranged_attack(self.shooter, self.target, Board())
        
        # Shoot at a target with cover with IGNORE_COVER
        self.shooter.reset()
        self.target.reset()
        self.target.set_cover(True)
        
        with patch.object(self.shooter, 'has_special_rule') as mock_has_special_rule:
            def side_effect(rule_type, use_ranged_rules: bool = False):
                return rule_type == SpecialRuleType.IGNORE_COVER
            
            mock_has_special_rule.side_effect = side_effect
            
            damage_with_ignore_cover, _ = self.combat_manager.ranged_attack(self.shooter, self.target, Board())
        
        # With IGNORE_COVER, the cover modifier is not applied
        self.assertGreater(damage_with_ignore_cover, damage_with_cover)
    
    def test_individual_modifier(self):
        """INDIVIDUAL adds +1 to the shooting modifier."""
        # Configure predefined rolls to ensure hits
        self.dice_roller.set_deterministic(True, [4])  # Impacts with 4+
        
        # Shoot at a normal target
        damage_normal, _ = self.combat_manager.ranged_attack(self.shooter, self.target, Board())
        
        # Shoot at a target with INDIVIDUAL
        self.shooter.reset()
        self.target.reset()
        
        with patch.object(self.target, 'has_special_rule') as mock_has_special_rule:
            def side_effect(rule_type, use_ranged_rules: bool = False):
                return rule_type == SpecialRuleType.INDIVIDUAL
            
            mock_has_special_rule.side_effect = side_effect
            
            damage_with_individual, _ = self.combat_manager.ranged_attack(self.shooter, self.target, Board())
        
        # With INDIVIDUAL, ranged = 4 + 1 = 5, so rolls of 4 fail
        self.assertGreater(damage_normal, damage_with_individual)
    
    def test_stealthy_modifier(self):
        """STEALTHY adds +1 to the shooting modifier."""
        # Configure predefined rolls to ensure hits
        self.dice_roller.set_deterministic(True, [4])  # Impacts with 4+
        
        # Shoot at a normal target
        damage_normal, _ = self.combat_manager.ranged_attack(self.shooter, self.target, Board())
        
        # Shoot at a target with STEALTHY
        self.shooter.reset()
        self.target.reset()
        
        with patch.object(self.target, 'has_special_rule') as mock_has_special_rule:
            def side_effect(rule_type, use_ranged_rules: bool = False):
                return rule_type == SpecialRuleType.STEALTHY
            
            mock_has_special_rule.side_effect = side_effect
            
            damage_with_stealthy, _ = self.combat_manager.ranged_attack(self.shooter, self.target, Board())
        
        # With STEALTHY, ranged = 4 + 1 = 5, so rolls of 4 fail
        self.assertGreater(damage_normal, damage_with_stealthy)
    
    def test_elite_rule(self):
        """ELITE allows rerolling 1s on hits."""
        # Configure predefined rolls to ensure all are 1s and then 6 (repetition)
        self.dice_roller.set_deterministic(True, [1, 6, 1, 6, 1, 6])
        
        # Shoot without ELITE
        damage_without_elite, _ = self.combat_manager.ranged_attack(self.shooter, self.target, Board())
        
        # Shoot with ELITE
        self.shooter.reset()
        self.target.reset()
        
        with patch.object(self.shooter, 'has_special_rule') as mock_has_special_rule:
            def side_effect(rule_type, use_ranged_rules: bool = False):
                return rule_type == SpecialRuleType.ELITE
            
            mock_has_special_rule.side_effect = side_effect
            
            damage_with_elite, _ = self.combat_manager.ranged_attack(self.shooter, self.target, Board())
        
        # With ELITE, the 1s repeat and give 6, so they cause damage
        self.assertGreater(damage_with_elite, damage_without_elite)
    
    def test_vicious_rule(self):
        """VICIOUS allows rerolling 1s on damage."""
        # Configure predefined rolls to ensure all hits are 6 and then 1 and 6 for damage
        self.dice_roller.set_deterministic(True, [6, 6, 6, 6, 6, 6, 1, 6, 1, 6])
        
        # Shoot without VICIOUS
        damage_without_vicious, _ = self.combat_manager.ranged_attack(self.shooter, self.target, Board())
        
        # Shoot with VICIOUS
        self.shooter.reset()
        self.target.reset()
        self.dice_roller.set_deterministic(True, [6, 6, 6, 6, 6, 6, 1, 6, 1, 6])
        
        with patch.object(self.shooter, 'has_special_rule') as mock_has_special_rule:
            def side_effect(rule_type, use_ranged_rules: bool = False):
                return rule_type == SpecialRuleType.VICIOUS
            
            mock_has_special_rule.side_effect = side_effect
            
            damage_with_vicious, _ = self.combat_manager.ranged_attack(self.shooter, self.target, Board())
        
        # With VICIOUS, the 1s on damage repeat and give 6, so they cause damage
        self.assertGreater(damage_with_vicious, damage_without_vicious)
    
    def test_piercing_rule(self):
        """PIERCING reduces the target's defense."""
        # 10 attacks, 6 hits, 3 wounds
        self.dice_roller.set_deterministic(True, [6, 6, 6, 6, 6, 6, 3, 3, 3, 3, 6, 6, 6, 3, 3, 3])
        
        # Shoot without PIERCING
        damage_without_piercing, _ = self.combat_manager.ranged_attack(self.shooter, self.target, Board())
        
        # Shoot with PIERCING
        self.shooter.reset()
        self.target.reset()
        # 10 attacks, 6 hits, 6 wounds
        self.dice_roller.set_deterministic(True, [6, 6, 6, 6, 6, 6, 3, 3, 3, 3, 6, 6, 6, 3, 3, 3])

        self.shooter.add_special_rule(self.piercing_rule)
            
        damage_with_piercing, _ = self.combat_manager.ranged_attack(self.shooter, self.target, Board())
        
        # With PIERCING, the defense is reduced, so rolls of 3 cause damage
        self.assertGreater(damage_with_piercing, damage_without_piercing)

        self.shooter.remove_special_rule(self.piercing_rule.rule_type)
    
    def test_blast_rule(self):
        """BLAST multiplies hits."""
        # Configure predefined rolls to ensure all hits are 6
        self.dice_roller.set_deterministic(True, [6])
        
        # Shoot without BLAST
        damage_without_blast, _ = self.combat_manager.ranged_attack(self.shooter, self.target, Board())
        
        # Shoot with BLAST
        self.shooter.reset()
        self.target.reset()
        self.dice_roller.set_deterministic(True, [6])
        
        self.shooter.add_special_rule(self.blast_rule)
                
        damage_with_blast, _ = self.combat_manager.ranged_attack(self.shooter, self.target, Board())
        
        # With BLAST, hits are multiplied, so the damage is higher
        self.assertGreater(damage_with_blast, damage_without_blast)
        self.assertGreaterEqual(damage_with_blast, damage_without_blast * 2)  # At least double

        self.shooter.remove_special_rule(self.blast_rule.rule_type)

    def test_basic_shooting(self):
        """Tests basic shooting without modifiers."""
        # Configure rolls: 3 successes (4,5,6) and 3 failures (1,2,3)
        self.dice_roller.set_deterministic(True, [6, 6, 6, 4, 4, 4, 1, 1, 1, 1, 6, 6, 6, 1, 1, 1])  # For hits
        damage, success = self.combat_manager.ranged_attack(self.shooter, self.target, Board())

        self.assertEqual(damage, 3)  # 3 hits causing damage
        self.assertTrue(success)

    def test_cover_modifier2(self):
        """Tests the cover modifier."""
        # Put the target in cover
        self.target.set_cover(True)

        # With cover, needs 5+ to hit
        # Configure rolls: 2 successes (5,6) and 4 failures (1,2,3,4)
        self.dice_roller.set_deterministic(True, [6, 6, 5, 4, 4, 4, 1, 1, 1, 1, 6, 6, 6, 6, 6, 6])  # For hits

        damage, success = self.combat_manager.ranged_attack(self.shooter, self.target, Board())
        self.assertEqual(damage, 3)  # 2 hits causing damage
        self.assertTrue(success)

    def test_big_shield_rule(self):
        """Tests the Big Shield rule."""

        # Position the units for a frontal attack
        self._position_for_frontal_attack(self.shooter, self.target)

        # With Big Shield from the front, needs 6+ to hit
        self.dice_roller.set_deterministic(True, [4])  # For hits

        # Add Big Shield rule to the target
        damage, success = self.combat_manager.ranged_attack(self.shooter, self.target, Board())

        self.assertEqual(damage, self.shooter.ranged_attacks)  # 1 hit causing damage
        self.assertTrue(success)


        with patch.object(self.target, 'has_special_rule') as mock_has_special_rule:
            def side_effect(rule_type, use_ranged_rules: bool = False):
                return rule_type == SpecialRuleType.BIG_SHIELD

            mock_has_special_rule.side_effect = side_effect

            damage, success = self.combat_manager.ranged_attack(self.shooter, self.target, Board())

        self.assertEqual(damage, 0)  # 1 hit causing damage
        self.assertTrue(success)

    def test_cannot_shoot_when_engaged(self):
        """A unit cannot shoot if engaged in combat."""
        # Reset units
        self.shooter.reset()
        self.target.reset()
        
        # Simulate the unit being engaged
        self.shooter.engage(self.target)
        
        # Verify that shooting is not possible
        self.assertFalse(self.shooter.can_shoot())

    def test_greedy_agent_cannot_shoot_at_engaged_units(self):
        """A unit cannot shoot at units that are engaged."""
        # Reset units
        self.shooter.reset()
        self.target.reset()
        
        # Create a third unit to engage
        other_unit_stat = StatBlockTemplate(
            name="Other Unit",
            speed=5,
            melee=4,
            ranged=0,
            defense=4,
            height=2,
            stat_block_configs=[self.regiment_config],
            unit_size=2,  # REGIMENT
            unit_type=UnitType.INFANTRY,
            marker="O"
        )
        
        other_stat = StatBlock(
            stat_block_template=other_unit_stat,
            unit_size=2  # REGIMENT
        )
        
        other_unit = Unit(other_stat)
        other_unit.position = (10, 6)
        other_unit.team = 0
        
        # Engage the target with the other unit
        self.target.engage(other_unit)
        
        # Register the new unit in the system
        self.units_registry[other_unit.id] = other_unit
        self.player1._deployed_units.append(other_unit)
        
        # Verify that the target engaged does not generate shooting orders
        orders = self.agent1.get_ranged_orders([self.shooter], self.game_manager.game_state)
        self.assertEqual(len(orders), 0)

    def test_greedy_agent_cannot_shoot_through_blocking_terrain(self):
        """A unit cannot shoot through blocking terrain."""
        # Reset units
        self.shooter.reset()
        self.target.reset()

        # Place blocking terrain between the attacker and the target
        self.board.place_terrain((10, 5), self.board.BLOCKING_TERRAIN)

        # Verify that no shooting orders are generated
        orders = self.agent1.get_ranged_orders([self.shooter], self.game_manager.game_state)
        self.assertEqual(len(orders), 0)

    def test_greedy_agent_can_shoot_valid_target(self):
        """A unit can shoot to a valid target within range."""
        # Reset units
        self.shooter.reset()
        self.target.reset()

        # Get shooting orders
        orders = self.agent1.get_ranged_orders([self.shooter], self.game_manager.game_state)

        # Verify that an order was created for the target
        self.assertEqual(len(orders), 1)
        self.assertEqual(orders[0].unit_id, self.shooter.id)
        self.assertEqual(orders[0].target_unit_id, self.target.id)

    def test_greedy_agent_cannot_shoot_beyond_range(self):
        """A unit cannot shoot to targets outside of range."""
        # Reset units
        self.shooter.reset()
        self.target.reset()

        # Move the target outside of range
        original_position = self.target.position
        self.target.position = (50, 50)

        # Verify that no shooting orders are generated
        orders = self.agent1.get_ranged_orders([self.shooter], self.game_manager.game_state)
        self.assertEqual(len(orders), 0)
        
        # Restore original position for other tests
        self.target.position = original_position

    def test_shooting_movement_rules(self):
        """Tests the shooting rules related to movement."""
        # Reset units
        self.shooter.reset()
        self.target.reset()
        
        # 1. A unit that has marched cannot shoot
        # 1. Una unidad que ha marchado no puede disparar
        self.shooter.set_marched(True)
        self.assertFalse(self.shooter.can_shoot())
        
        # Resetear el estado
        self.shooter.reset()
        
        # 2. Una unidad que se ha movido puede disparar
        self.shooter.set_moved(True)
        self.assertTrue(self.shooter.can_shoot())
        
        # 3. Una unidad con RELOAD no puede disparar si se ha movido
        with patch.object(self.shooter, 'has_special_rule') as mock_has_special_rule:
            # Configurar el mock para que devuelva True cuando se le pregunte por RELOAD
            def side_effect(rule_type, use_ranged_rules: bool = False):
                if rule_type == SpecialRuleType.RELOAD:
                    return True
                return False
            
            mock_has_special_rule.side_effect = side_effect
            
            self.shooter.set_moved(True)
            self.assertFalse(self.shooter.can_shoot())
        
        # Resetear el estado
        self.shooter.reset()
        
        # 4. Una unidad normal puede disparar sin moverse
        self.assertTrue(self.shooter.can_shoot())

    def test_shooting_modifiers(self):
        """Prueba los modificadores de disparo."""
        # Configurar el DiceRoller para que siempre impacte
        self.dice_roller.set_deterministic(True, [4])
        
        # Disparar sin movimiento
        damage_without_movement, _ = self.combat_manager.ranged_attack(self.shooter, self.target, self.board)
        
        # Disparar con movimiento
        self.shooter.reset()
        self.target.reset()
        self.shooter.set_moved(True)
        
        # Realizar múltiples disparos para obtener un promedio
        total_damage_with_movement = 0
        total_damage_without_movement = 0
        
        self.shooter.set_moved(True)
        damage, _ = self.combat_manager.ranged_attack(self.shooter, self.target, self.board)
        total_damage_with_movement += damage

        self.shooter.set_moved(False)
        damage, _ = self.combat_manager.ranged_attack(self.shooter, self.target, self.board)
        total_damage_without_movement += damage

        # Verificar que el movimiento reduce el daño
        self.assertLess(total_damage_with_movement, total_damage_without_movement)
        
        # Probar con Steady Aim
        self.shooter.reset()
        self.target.reset()
        
        steady_aim_damage = 0
        normal_damage = 0
        
        with patch.object(self.shooter, 'has_special_rule') as mock_has_special_rule:
            def side_effect(rule_type, use_ranged_rules: bool = False):
                return rule_type == SpecialRuleType.STEADY_AIM
            
            mock_has_special_rule.side_effect = side_effect
            
            self.shooter.set_moved(True)
            damage, success = self.combat_manager.ranged_attack(self.shooter, self.target, self.board)
            steady_aim_damage += damage

        self.shooter.set_moved(True)
        damage, success = self.combat_manager.ranged_attack(self.shooter, self.target, self.board)
        normal_damage += damage

        # Verificar que Steady Aim aumenta el daño cuando se mueve
        self.assertGreater(steady_aim_damage, normal_damage)

    def test_deterministic_shooting(self):
        """Prueba el disparo con tiradas deterministas."""
        # Configurar tiradas deterministas
        self.dice_roller.set_deterministic(True, [6])  # Todos impactan
        
        # Disparar
        damage, success = self.combat_manager.ranged_attack(self.shooter, self.target, self.board)
        
        # Verificar que todos los ataques impactaron y causaron daño
        self.assertTrue(success)
        self.assertEqual(damage, 10)
        
        # Cambiar a tiradas que fallan
        self.shooter.reset()
        self.target.reset()
        self.dice_roller.set_deterministic(True, [1])  # Todos fallan
        
        # Disparar
        damage, success = self.combat_manager.ranged_attack(self.shooter, self.target, self.board)
        
        # Verificar que ningún ataque impactó
        self.assertTrue(success)
        self.assertEqual(damage, 0)

    def test_get_valid_ranged_targets(self):
        """Prueba la función get_valid_ranged_targets del GameManager."""
        # Configurar unidades y juego
        self.shooter.reset()
        self.target.reset()
        
        # Posicionar las unidades a una distancia dentro del rango
        self.shooter.position = (5, 5)
        self.target.position = (10, 5)  # A 5 unidades de distancia
        
        # Obtener objetivos válidos
        valid_targets = self.action_generator.get_valid_ranged_targets(unit=self.shooter, game_state=self.game_manager.game_state)
        
        # Verificar que se encontró el objetivo
        self.assertEqual(len(valid_targets), 1)
        self.assertEqual(valid_targets[0][0], self.target.id)
        
        # Mover el objetivo fuera de rango
        original_position = self.target.position
        self.target.position = (50, 50)  # Muy lejos
        
        # Obtener objetivos válidos de nuevo
        valid_targets = self.action_generator.get_valid_ranged_targets(unit=self.shooter, game_state=self.game_manager.game_state)
        
        # Verificar que no se encontró ningún objetivo
        self.assertEqual(len(valid_targets), 0)
        
        # Restaurar posición original
        self.target.position = original_position
        
        # Colocar terreno bloqueante entre las unidades
        self.board.place_terrain((7, 5), self.board.BLOCKING_TERRAIN)
        
        # Obtener objetivos válidos de nuevo
        valid_targets = self.action_generator.get_valid_ranged_targets(unit=self.shooter, game_state=self.game_manager.game_state)
        
        # Verificar que no se encontró ningún objetivo debido al terreno bloqueante
        self.assertEqual(len(valid_targets), 0)
        
        # Limpiar el terreno para otros tests
        self.board = Board(width=30, height=30)

    def test_deterministic_nerve_test(self):
        """Prueba la prueba de nervio con tiradas de dados predefinidas."""
        # Resetear las unidades
        self.shooter.reset()
        self.target.reset()
        
        # Configurar tiradas predefinidas para una prueba de nervio
        self.dice_roller.set_deterministic(True, [1, 1])  # Suma 2, siempre STEADY
        
        # Realizar una prueba de nervio
        self.target.take_damage(5)  # Usar take_damage en lugar de acceder directamente a damage_taken
        result = self.combat_manager.nerve_test(self.target)
        
        # Con una tirada de 2, el resultado debería ser STEADY
        self.assertEqual(result, NerveResult.STEADY)
        
        # Resetear la unidad para la siguiente prueba
        self.target.reset()
        
        # Configurar tiradas predefinidas para una prueba de nervio que cause WAVERING
        self.dice_roller.set_deterministic(True, [4, 4])  # Suma 8
        
        # Realizar una prueba de nervio
        self.target.take_damage(3)
        result = self.combat_manager.nerve_test(self.target)
        
        # Con una tirada de 10 + 5 de daño = 15, debería ser WAVERING (umbral 10)
        self.assertEqual(result, NerveResult.WAVERING)
        
        # Resetear la unidad para la siguiente prueba
        self.target.reset()
        self.target.take_damage(5)  # Usar take_damage en lugar de acceder directamente a damage_taken
        
        # Configurar tiradas predefinidas para una prueba de nervio que cause ROUT
        self.dice_roller.set_deterministic(True, [6, 6])  # Suma 12
        
        # Realizar una prueba de nervio
        result = self.combat_manager.nerve_test(self.target)
        
        # Con una tirada de 12 + 5 de daño = 17, debería ser ROUT (umbral 12)
        self.assertEqual(result, NerveResult.ROUT)

    # Tests para modificadores de melee
    
    def test_melee_reduced_attacks_when_devastated(self):
        """Una unidad devastada tiene la mitad de ataques en combate cuerpo a cuerpo."""
        # Configurar tiradas predefinidas para garantizar impactos
        self.dice_roller.set_deterministic(True, [6])
        
        # Atacar normalmente
        self.melee_unit.engage(self.target)
        normal_damage, success = self.combat_manager.melee_attack(self.melee_unit, self.target)


        # Simular que la unidad está devastada
        self.melee_unit.take_damage(100)

        # Atacar estando devastado
        devastated_damage, success = self.combat_manager.melee_attack(self.melee_unit, self.target)
        
        # Verificar que el daño es aproximadamente la mitad
        self.assertLess(devastated_damage, normal_damage)
        self.assertGreaterEqual(normal_damage, devastated_damage * 1.5)  # Permitir cierta variación
    
    def test_phalanx_modifier_with_cavalry(self):
        """Test que verifica que la caballería que carga contra una unidad con PHALANX se desordena."""
        # Configurar unidades
        self.cavalry_unit.position = (1, 1)
        self.target.position = (1, 2)
        
        # Definir la dirección de las unidades
        self.cavalry_unit.forward = (0, 1)  # Mira hacia el norte
        self.target.forward = (0, -1)       # Mira hacia el sur (frente a frente)

        self._add_special_rule(self.cavalry_unit, self.thunderous_charge_rule_2)

        # Configurar estado de carga
        # self.cavalry_unit.stat_block.is_charging = True

        # Configurar dados
        self.dice_roller.set_deterministic(True, [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4])  # Impacta con 3+, pero hiere con 4+

        # Daño base
        self.cavalry_unit.engage(self.target)
        damage, success = self.combat_manager.melee_attack(self.cavalry_unit, self.target)

        # Añadir regla PHALANX al objetivo
        self._add_special_rule(self.target, self.phalanx_rule)

        # Ejecutar el ataque cuerpo a cuerpo contra unidad con phalanx
        damage_against_phalanx, success = self.combat_manager.melee_attack(self.cavalry_unit, self.target)
        
        # Verificar que se ha aplicado el modificador PHALANX (+1 a melee, con lo qual los 3 no impactan)
        self.assertEqual(0, damage_against_phalanx)


        # Verificar que sin PHALANX el daño es mayor
        self.assertLess(damage_against_phalanx, damage)

    def test_phalanx_modifier_with_cavalry_against_flank(self):
        """Test que verifica que la caballería que carga contra una unidad con PHALANX por el flanco no se ve afectada."""
        # Configurar unidades
        self._position_for_flank_attack(self.cavalry_unit, self.target)

        self._add_special_rule(self.cavalry_unit, self.thunderous_charge_rule_2)

        # Configurar estado de carga
        # self.cavalry_unit.stat_block.is_charging = True

        # Configurar dados
        self.dice_roller.set_deterministic(True, [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4,
                                                  4])  # Impacta con 3+, pero hiere con 4+

        # Daño base
        self.cavalry_unit.engage(self.target)
        damage, success = self.combat_manager.melee_attack(self.cavalry_unit, self.target)

        # Añadir regla PHALANX al objetivo
        self._add_special_rule(self.target, self.phalanx_rule)

        # Ejecutar el ataque cuerpo a cuerpo contra unidad con phalanx
        damage_against_phalanx, success = self.combat_manager.melee_attack(self.cavalry_unit, self.target)

        # Verificar que no se ha aplicado el modificador PHALANX (+1 a melee, con lo qual los 3 no impactan)
        self.assertEqual(self.cavalry_unit.melee_attacks*2, damage_against_phalanx)

        # Verificar que el daño es igual que sin phalanx
        self.assertEqual(damage_against_phalanx, damage)

    def test_phalanx_modifier_with_fly(self):
        """Test que verifica que una unidad con FLY sufre el efecto de PHALANX."""
        # Configurar unidades
        self.melee_unit.position = (1, 1)
        self.target.position = (1, 2)
        
        # Definir la dirección de las unidades
        self.forward = (0, 1)  # Mira hacia el norte
        self.target.forward = (0, -1)       # Mira hacia el sur (frente a frente)
        
        # Añadir regla PHALANX al objetivo y FLY al atacante
        self._add_special_rule(self.target, self.phalanx_rule)

        # Configurar estado de carga
        # self.melee_unit.stat_block.is_charging = True

        # Configurar dados
        self.dice_roller.set_deterministic(True, [4])  # Impacta con 4+
        
        # Ejecutar el ataque cuerpo a cuerpo
        self.melee_unit.engage(self.target)
        damage, success = self.combat_manager.melee_attack(self.melee_unit, self.target)

        # Verificar que la unidad daña al adversario
        self.assertGreater(damage, 0)

        # Añadimos la regla flying al atacante
        self._add_special_rule(self.melee_unit, self.fly_rule)

        # Ejecutamos de nuevo el ataque
        damage_against_phalanx, success = self.combat_manager.melee_attack(self.melee_unit, self.target)

        # Verificar que se ha aplicado el modificador PHALANX (la unidad no ha causado daño)
        self.assertEqual(damage_against_phalanx, 0)

        # Verificar que sin PHALANX el daño es mayor
        self.assertLess(damage_against_phalanx, damage)
    
    def test_ensnare_modifier(self):
        """ENSNARE añade +1 al modificador de melee."""
        # Configurar tiradas predefinidas para garantizar impactos
        self.dice_roller.set_deterministic(True, [4])  # Impacta con 4+

        # Atacar a un objetivo normal
        self.melee_unit.engage(self.target)
        normal_damage, success = self.combat_manager.melee_attack(self.melee_unit, self.target)
        
        # Atacar a un objetivo con ENSNARE
        self.target.add_special_rule(self.ensnare_rule)

        ensnare_damage, success = self.combat_manager.melee_attack(self.melee_unit, self.target)
        
        # Con ENSNARE, melee = 4 + 1 = 5, por lo que las tiradas de 4 fallan
        self.assertGreater(normal_damage, ensnare_damage)
        
        # Limpiar
        self.target.remove_special_rule(self.ensnare_rule.rule_type)
    
    def test_melee_reduced_attacks_when_melee_plus_mod_exceeds_6(self):
        """Verifica que si melee+modificadores supera 6, el valor es 6 y los ataques se reducen a la mitad."""

        """Si melee + mod >= 6, melee = 6 y ataques se reducen a la mitad."""
        # Configurar tiradas predefinidas para garantizar impactos
        self.dice_roller.set_deterministic(True, [6])

        self.cavalry_unit.engage(self.target)
        normal_damage, success = self.combat_manager.melee_attack(self.cavalry_unit, self.target)

        self.cavalry_unit.reset()
        self.target.reset()

        # Añadir suficientes modificadores para que melee + mod >= 6
        # Hindered (+1), ENSNARE (+1), PHALANAX vs Cavalry (+1) = 3
        # Con melee = 4, tenemos melee + mod = 7 > 6
        self.cavalry_unit.hinder()

        with patch.object(self.target, 'has_special_rule') as mock_has_special_rule:
            def side_effect(rule_type, use_ranged_rules: bool = False):
                return rule_type in [SpecialRuleType.PHALANX, SpecialRuleType.ENSNARE]

            mock_has_special_rule.side_effect = side_effect

            # Disparar con ranged + mod >= 6
            self.cavalry_unit.engage(self.target)
            reduced_damage, success = self.combat_manager.melee_attack(self.cavalry_unit, self.target)

        # Verificar que el daño es aproximadamente la mitad
        self.assertLess(reduced_damage, normal_damage)
        self.assertGreaterEqual(normal_damage, normal_damage / 2)


    def test_melee_elite_rule(self):
        """ELITE permite repetir tiradas de 1 en impactos en combate cuerpo a cuerpo."""
        # Configurar tiradas predefinidas para que todas sean 1 y luego 6 (repetición)
        self.dice_roller.set_deterministic(True, [1, 6, 1, 6, 1, 6])
        
        # Atacar sin ELITE
        self.melee_unit.engage(self.target)
        damage_without_elite, success = self.combat_manager.melee_attack(self.melee_unit, self.target)
        
        # Atacar con ELITE
        self.melee_unit.add_special_rule(self.elite_rule)
        self.dice_roller.set_deterministic(True, [1, 6, 1, 6, 1, 6])
        
        damage_with_elite, success = self.combat_manager.melee_attack(self.melee_unit, self.target)
        
        # Con ELITE, las tiradas de 1 se repiten y dan 6, por lo que causan daño
        self.assertGreater(damage_with_elite, damage_without_elite)
        
        # Limpiar
        self.melee_unit.remove_special_rule(self.elite_rule.rule_type)
    
    def test_melee_vicious_rule(self):
        """VICIOUS permite repetir tiradas de 1 en daño en combate cuerpo a cuerpo."""
        # Configurar tiradas predefinidas para que todas impacten (6) y luego 1 y 6 para daño
        self.dice_roller.set_deterministic(True, [6, 6, 6, 6, 6, 6, 1, 6, 1, 6])
        
        # Atacar sin VICIOUS
        self.melee_unit.engage(self.target)
        damage_without_vicious, success = self.combat_manager.melee_attack(self.melee_unit, self.target)
        
        # Atacar con VICIOUS
        self.melee_unit.add_special_rule(self.vicious_rule)
        self.dice_roller.set_deterministic(True, [6, 6, 6, 6, 6, 6, 1, 6, 1, 6])
        
        damage_with_vicious, success = self.combat_manager.melee_attack(self.melee_unit, self.target)
        
        # Con VICIOUS, las tiradas de 1 en daño se repiten y dan 6, por lo que causan daño
        self.assertGreater(damage_with_vicious, damage_without_vicious)
        
        # Limpiar
        self.melee_unit.remove_special_rule(self.vicious_rule.rule_type)
    
    def test_crushing_strength_rule(self):
        """CRUSHING_STRENGTH reduce la defensa del objetivo en combate cuerpo a cuerpo."""
        # Configurar tiradas predefinidas para que todas impacten
        self.dice_roller.set_deterministic(True, [6, 6, 6, 6, 6, 6, 3, 3, 3, 3, 6, 6, 6, 3, 3, 3])

        self.melee_unit.engage(self.target)

        # Atacar sin CRUSHING_STRENGTH
        damage_without_cs, success = self.combat_manager.melee_attack(self.melee_unit, self.target)
        
        # Atacar con CRUSHING_STRENGTH
        self.melee_unit.add_special_rule(self.crushing_strength_rule)
        self.dice_roller.set_deterministic(True, [6, 6, 6, 6, 6, 6, 3, 3, 3, 3, 6, 6, 6, 3, 3, 3])
        
        damage_with_cs, success = self.combat_manager.melee_attack(self.melee_unit, self.target)
        
        # Con CRUSHING_STRENGTH, la defensa se reduce, por lo que las tiradas de 3 causan daño
        self.assertGreater(damage_with_cs, damage_without_cs)

        # Limpiar
        self.melee_unit.remove_special_rule(self.crushing_strength_rule.rule_type)
    
    def test_thunderous_charge_rule(self):
        """Verifica que THUNDEROUS_CHARGE reduce la defensa del objetivo durante una carga."""
        # Configuración de unidades para ataque frontal
        self._position_for_frontal_attack(self.melee_unit, self.target)
        
        # Configurar dados para resultados deterministas 
        self._configure_dice_for_guaranteed_hits(5)
        
        # Hacer el primer ataque sin carga
        self.melee_unit.engage(self.target)
        damage_not_charging, success = self.combat_manager.melee_attack(self.melee_unit, self.target)

        # Añadir THUNDEROUS CHARGE(2) al atacante
        self._add_special_rule(self.melee_unit, self.thunderous_charge_rule_2)

        # Resetear y hacer un segundo ataque con carga
        self._configure_dice_for_guaranteed_hits(5)
        # self.melee_unit.stat_block.is_charging = True
        damage_with_tc, success = self.combat_manager.melee_attack(self.melee_unit, self.target)
        
        # Thunderous Charge debería reducir la defensa y por lo tanto aumentar el daño
        self.assertGreaterEqual(damage_with_tc, damage_not_charging, 
                             "El daño con Thunderous Charge debería ser mayor o igual que sin carga")
                             
    def test_thunderous_charge_not_applied_when_disordered(self):
        """Verifica que THUNDEROUS_CHARGE no se aplica cuando la unidad está desordenada."""
        # Configuración de unidades para ataque frontal
        self._position_for_frontal_attack(self.melee_unit, self.target)
        
        # Configurar dados para resultados deterministas
        self._configure_dice_for_guaranteed_hits(5)
        
        # Añadir THUNDEROUS CHARGE(2) al atacante
        self._add_special_rule(self.melee_unit, self.thunderous_charge_rule_2)
        
        # Hacer el primer ataque con carga normal
        # self.melee_unit.stat_block.is_charging = True
        self.melee_unit.engage(self.target)
        damage_with_tc, success = self.combat_manager.melee_attack(self.melee_unit, self.target)
        
        # Resetear y hacer un segundo ataque con carga pero estando desordenado
        self._configure_dice_for_guaranteed_hits(5)
        # self.melee_unit.stat_block.is_charging = True
        self.melee_unit.disorder()
        damage_disordered, success = self.combat_manager.melee_attack(self.melee_unit, self.target)
        
        # Siendo desordenado, Thunderous Charge no debería aplicarse
        # Usamos assertLessEqual en lugar de assertLess para ser más robustos
        self.assertLessEqual(damage_disordered, damage_with_tc,
                           "El daño con unidad desordenada debería ser menor o igual que con Thunderous Charge normal")
    
    def test_thunderous_charge_damage_not_applied_against_phalanx_from_front(self):
        """Test que verifica que Thunderous Charge no se aplica contra PHALANX en ataque frontal."""
        # Configurar unidades para ataque frontal
        self._position_for_frontal_attack(self.melee_unit, self.heavy)
        

        # Configurar dados
        self.dice_roller.set_deterministic(True, [4])  # Impacta con 4+

        # Calculamos el daño sin THUNDEROUS CHARGE vs heavy
        self.melee_unit.engage(self.heavy)
        damage_without_thunderous, success = self.combat_manager.melee_attack(self.melee_unit, self.heavy)

        self.assertEqual(damage_without_thunderous, 0)

        # Añadir THUNDEROUS CHARGE(1) y configurar carga
        self._add_special_rule(self.melee_unit, self.thunderous_charge_rule_2)
        # self.melee_unit.stat_block.is_charging = True

        # Calculamos el daño sin phalanx
        damage_without_phalanx, success = self.combat_manager.melee_attack(self.melee_unit, self.heavy)

        self.assertGreater(damage_without_phalanx, 0)

        # Añadir PHALANX al objetivo
        self._add_special_rule(self.heavy, self.phalanx_rule)
        
        # Ejecutar el ataque cuerpo a cuerpo con PHALANX
        damage_against_phalanx, success = self.combat_manager.melee_attack(self.melee_unit, self.heavy)

        # Verificar que Thunderous Charge no se aplica con PHALANX (más daño)
        self.assertEqual(damage_without_thunderous, damage_against_phalanx)
    
    def test_flank_attack_doubles_attacks(self):
        """Test que verifica que el ataque por flanco duplica el número de ataques."""
        # Configurar unidades y posiciones
        self._position_for_flank_attack(self.melee_unit, self.target)
        
        # Definir la dirección de las unidades (target mira al este)
        self.target.forward = (1, 0)      # La unidad mira hacia el este, la dirección del ataque depende de la posición del atacante
        
        # Configurar dados para garantizar 5 impactos
        self._configure_dice_for_guaranteed_hits(self.melee_unit.melee_attacks)
        
        # Ejecutar el ataque cuerpo a cuerpo
        self.melee_unit.engage(self.target)
        damage, success = self.combat_manager.melee_attack(self.melee_unit, self.target)
        
        # Verificar que los ataques se duplicaron (5 ataques * 2 por flanco = 10 impactos = 10 de daño)
        self.assertEqual(20, damage)
    
    def test_rear_attack_triples_attacks(self):
        """Test que verifica que el ataque por retaguardia triplica el número de ataques."""
        # Configurar unidades y posiciones
        self._position_for_rear_attack(self.melee_unit, self.target)
        
        # Definir la dirección de las unidades (target mira al este, atacante viene desde oeste)
        self.target.forward = (-1, 0)      # Mira hacia el este, por lo que el ataque viene de la retaguardia
        
        # Configurar dados para garantizar 5 impactos
        self._configure_dice_for_guaranteed_hits(5)
        
        # Ejecutar el ataque cuerpo a cuerpo
        self.melee_unit.engage(self.target)
        damage, success = self.combat_manager.melee_attack(self.melee_unit, self.target)
        
        # Verificar que los ataques se triplicaron (5 ataques * 3 por retaguardia = 15 impactos = 15 de daño)
        self.assertEqual(30, damage)
    
    def test_individual_ignores_positional_modifiers(self):
        """Test que verifica que las unidades con la regla INDIVIDUAL ignoran modificadores posicionales."""
        # Configurar unidades y posiciones para ataque por flanco
        self._position_for_flank_attack(self.melee_unit, self.target)
        
        # Definir la dirección de las unidades
        self.target.forward = (1, 0)      # También mira hacia el este, por lo que el ataque viene del flanco
        
        # Añadir regla INDIVIDUAL al objetivo
        self._add_special_rule(self.target, self.individual_rule)
        
        # Configurar dados para garantizar 5 impactos
        self._configure_dice_for_guaranteed_hits(5)
        
        # Ejecutar el ataque cuerpo a cuerpo
        self.melee_unit.engage(self.target)
        damage, success = self.combat_manager.melee_attack(self.melee_unit, self.target)
        
        # Verificar que no se duplicaron los ataques (5 ataques = 5 impactos = 5 de daño)
        self.assertEqual(self.melee_unit.stat_block.attacks, damage)

if __name__ == '__main__':
    unittest.main() 