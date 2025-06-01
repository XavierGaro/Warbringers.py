import unittest
from unittest.mock import Mock, patch

from warbringers.core.board import Board
from warbringers.combat.combat_manager import CombatManager
from warbringers.combat.deterministic_combat_manager import DeterministicCombatManager
from warbringers.core.models import UnitType, NerveResult, SpecialRuleType
from warbringers.rules.special_rules import SpecialRuleWithValue
from warbringers.rules.stat_block import StatBlock, StatBlockConfig, RangedConfig, StatBlockTemplate
from warbringers.core.unit import Unit


class TestDeterministicCombatManager(unittest.TestCase):
    """Tests for the DeterministicCombatManager class."""

    def setUp(self):
        """Setup for each test."""
        # Set up a deterministic combat manager
        self.combat_manager = DeterministicCombatManager()
        
        # Configure units for testing
        regiment_config = StatBlockConfig(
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

        # Create archer unit
        self.shooter_unit_stat = StatBlockTemplate(
            name="Test Archer",
            speed=5,
            melee=4,
            ranged=4,
            defense=4,
            height=2,
            stat_block_configs=[regiment_config],
            unit_size=2,  # REGIMENT
            unit_type=UnitType.INFANTRY,
            marker="A",
            ranged_config=self.ranged_config
        )

        self.shooter_stat = StatBlock(
            stat_block_template=self.shooter_unit_stat,
            unit_size=2  # REGIMENT
        )

        self.shooter = Unit(self.shooter_stat)
        self.shooter.position = (5, 5)
        self.shooter.team = 0

        # Create target unit
        self.target_unit_stat = StatBlockTemplate(
            name="Test Infantry",
            speed=5,
            melee=4,
            ranged=0,
            defense=4,
            height=2,
            stat_block_configs=[regiment_config],
            unit_size=2,  # REGIMENT
            unit_type=UnitType.INFANTRY,
            marker="I"
        )

        self.target_stat = StatBlock(
            stat_block_template=self.target_unit_stat,
            unit_size=2  # REGIMENT
        )

        self.target = Unit(self.target_stat)
        self.target.position = (15, 5)  # 10 units distance
        self.target.team = 1

        # Create the board
        self.board = Board(width=30, height=30)
        
        # Crear mock para el tablero con línea de visión
        self.mock_board = Mock(spec=Board)
        self.mock_board.contains_blocking_terrain.return_value = False
        self.mock_board.calculate_path.return_value = [(5, 5), (10, 5), (15, 5)]

    def tearDown(self):
        """Cleanup after each test."""
        # Clean up unit state
        self.shooter.reset()
        self.target.reset()

    def test_is_subclass_of_combat_manager(self):
        """Verificar que DeterministicCombatManager es subclase de CombatManager."""
        self.assertTrue(issubclass(DeterministicCombatManager, CombatManager))
        
    def test_calculate_hit_probability(self):
        """Prueba el cálculo de probabilidades de impacto."""
        # Probar diferentes valores de ranged
        self.assertEqual(DeterministicCombatManager.calculate_hit_probability(4), 0.5)  # Con 4+, golpea el 50% de las veces
        self.assertEqual(DeterministicCombatManager.calculate_hit_probability(5), 1/3)  # Con 5+, golpea el 33.33% de las veces
        self.assertEqual(DeterministicCombatManager.calculate_hit_probability(6), 1/6)  # Con 6+, golpea el 16.67% de las veces
        self.assertEqual(DeterministicCombatManager.calculate_hit_probability(3), 2/3)  # Con 3+, golpea el 66.67% de las veces
        self.assertEqual(DeterministicCombatManager.calculate_hit_probability(2), 5/6)  # Con 2+, golpea el 83.33% de las veces
        

    @patch.object(Board, 'calculate_path')
    @patch.object(Board, 'contains_blocking_terrain')
    def test_ranged_attack_basic(self, mock_contains_blocking_terrain, mock_calculate_path):
        """Prueba un ataque a distancia básico."""
        # Configurar mocks
        mock_calculate_path.return_value = [(5, 5), (10, 5), (15, 5)]
        mock_contains_blocking_terrain.return_value = False
        
        # Para ranged 4+ y defense 4+, la probabilidad de daño debería ser:
        # P(hit) * P(wound) = 0.5 * 0.5 = 0.25
        # Con 10 ataques, deberíamos esperar 2.5 heridas

        damage, nerve_tests = DeterministicCombatManager.ranged_attack(self.combat_manager, self.shooter, self.target, self.board)
        
        # Comprobar que el daño está cerca del valor esperado (2.5)
        # Para 10 ataques, con 4+ para impactar y 4+ para herir: 10 * 0.5 * 0.5 = 2.5
        self.assertAlmostEqual(damage, 2.5, delta=0.01)

        
    @patch.object(Board, 'calculate_path')
    @patch.object(Board, 'contains_blocking_terrain')
    def test_ranged_attack_with_modifiers(self, mock_contains_blocking_terrain, mock_calculate_path):
        """Prueba un ataque a distancia con modificadores."""
        # Configurar mocks
        mock_calculate_path.return_value = [(5, 5), (10, 5), (15, 5)]
        mock_contains_blocking_terrain.return_value = False
        
        # Configurar modificadores
        self.shooter.set_moved(True)  # +1 a ranged
        self.target.set_cover(True) # +1 a ranged
        
        # Para ranged 6+ y defense 4+, la probabilidad de daño debería ser:
        # P(hit) * P(wound) = 1/6 * 0.5 = 1/12
        # Con 10 ataques, deberíamos esperar 0.833 heridas

        damage, nerve_tests = DeterministicCombatManager.ranged_attack(self.combat_manager, self.shooter, self.target, self.board)
        
        # Comprobar que el daño está cerca del valor esperado (0.833)
        self.assertAlmostEqual(damage, 0.833, delta=0.01)

        
    def test_melee_attack_basic(self):
        """Prueba un ataque cuerpo a cuerpo básico."""
        # Restablecer el daño previo
        self.target.reset()
        
        # Para melee 4+ y defense 4+, la probabilidad de daño debería ser:
        # P(hit) * P(wound) = 0.5 * 0.5 = 0.25
        # Con 10 ataques, deberíamos esperar 2.5 heridas

        self.shooter.engage(self.target)
        damage, success = DeterministicCombatManager.melee_attack(self.combat_manager, self.shooter, self.target)
        
        # Comprobar que el daño está cerca del valor esperado (2.5)
        self.assertAlmostEqual(damage, 2.5, delta=0.01)
        

    def test_nerve_test_deterministic(self):
        """Test that nerve tests are deterministic."""
        # Set up damage
        damage_amount = 5
        self.target.take_damage(damage_amount)
        
        # Perform multiple nerve tests
        results = []
        for _ in range(5):
            result = self.combat_manager.nerve_test(self.target)
            results.append(result)
            
            # Reset target between tests
            self.target.reset()
            self.target.take_damage(damage_amount)
        
        # All results should be the same
        self.assertEqual(len(set(results)), 1, f"Expected all identical results, got: {results}")
        
        # The result should be as expected
        expected_value = damage_amount + 10.5  # Average of 2d6 is 7
        
        # Check against nerve thresholds
        if expected_value >= self.target.nerve_rout:
            expected_result = NerveResult.ROUT
        elif expected_value >= self.target.nerve_wave:
            expected_result = NerveResult.WAVERING
        else:
            expected_result = NerveResult.HOLD
        
        self.assertEqual(results[0], expected_result)

    def test_calculate_expected_hits(self):
        """Prueba el cálculo de impactos esperados."""
        # Sin Elite
        expected_hits = self.combat_manager.calculate_hits(10, 4, False)
        self.assertAlmostEqual(expected_hits, 5.0, delta=0.01)  # 10 * 0.5 = 5.0
        
        # Con Elite (rerolls 1s)
        expected_hits = self.combat_manager.calculate_hits(10, 4, True)
        self.assertAlmostEqual(expected_hits, 5.83, delta=0.01)  # 10 * (0.5 + 1/6 * 0.5) = 5.83
        
    def test_calculate_expected_damage(self):
        """Prueba el cálculo de daño esperado."""
        # Sin Vicious
        expected_damage = self.combat_manager.calculate_damage(10, 4, False)
        self.assertAlmostEqual(expected_damage, 5.0, delta=0.01)  # 10 * 0.5 = 5.0
        
        # Con Vicious (rerolls 1s)
        expected_damage = self.combat_manager.calculate_damage(10, 4, True)
        self.assertAlmostEqual(expected_damage, 5.83, delta=0.01)  # 10 * (0.5 + 1/6 * 0.5) = 5.83 

    def test_special_rules_deterministic(self):
        """Test that special rules like elite, vicious, etc. work deterministically."""
        # Create a special rule with value
        piercing_rule = SpecialRuleWithValue(
            rule_type=SpecialRuleType.PIERCING,
            name="Piercing", 
            description="Reduces target's defense", 
            value=1
        )
        
        # Add the rule to the attacker
        self.shooter.add_special_rule(piercing_rule)
        
        # Perform multiple ranged attacks
        results_with_rule = []
        for _ in range(5):
            damage, _ = self.combat_manager.ranged_attack(self.shooter, self.target, self.board)
            results_with_rule.append(damage)
            
            # Reset units between attacks
            self.shooter.reset()
            self.target.reset()
            
            # Re-add the rule
            self.shooter.add_special_rule(piercing_rule)
        
        # All results should be the same
        self.assertEqual(len(set(results_with_rule)), 1, 
                        f"Expected all identical results with special rule, got: {results_with_rule}")
        
        # Remove the rule
        self.shooter.remove_special_rule(piercing_rule.rule_type)
        
        # Perform multiple ranged attacks without the rule
        results_without_rule = []
        for _ in range(5):
            damage, _ = self.combat_manager.ranged_attack(self.shooter, self.target, self.board)
            results_without_rule.append(damage)
            
            # Reset units between attacks
            self.shooter.reset()
            self.target.reset()
        
        # All results should be the same
        self.assertEqual(len(set(results_without_rule)), 1, 
                        f"Expected all identical results without special rule, got: {results_without_rule}")
        
        # Results with piercing rule should be greater than without it
        self.assertGreater(results_with_rule[0], results_without_rule[0],
                          "Expected more damage with piercing rule") 