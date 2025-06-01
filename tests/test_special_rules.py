import unittest


from warbringers.core.models import SpecialRuleType, UnitType
from warbringers.rules.special_rules import SpecialRule, SpecialRuleWithValue
from warbringers.rules.stat_block import StatBlock, StatBlockConfig, StatBlockTemplate, RangedConfig
from warbringers.core.unit import Unit


class TestSpecialRules(unittest.TestCase):
    """Tests to verify the correct functioning of special rules in StatBlock and UnitStatBlock."""

    def setUp(self):
        """Initial setup for the tests."""
        # Create special rules for testing
        self.thunderous_charge = SpecialRuleWithValue(
            name="Thunderous Charge",
            description="Adds to Crushing Strength when charging",
            rule_type=SpecialRuleType.THUNDEROUS_CHARGE,
            value=1
        )

        self.phalanx = SpecialRule(
            name="Phalanx",
            description="Enemies charging this unit's front cannot use the Thunderous Charge special rule",
            rule_type=SpecialRuleType.PHALANX
        )

        self.crushing_strength = SpecialRuleWithValue(
            name="Crushing Strength",
            description="Reduces enemy Defense by the rule's value",
            rule_type=SpecialRuleType.CRUSHING_STRENGTH,
            value=2
        )

        # Create configurations for UnitStatBlock
        self.stat_block_config = StatBlockConfig(
            unit_size=2,
            unit_strength=1,
            attacks=5,
            nerve_wave=10,
            nerve_rout=12,
            points=100
        )

    def test_add_special_rule_to_stat_block(self):
        """Test that special rules are correctly added to StatBlock."""
        # Create a basic StatBlock
        stat_block = StatBlock(stat_block_template=StatBlockTemplate(
            name="Test Unit",
            speed=5,
            melee=4,
            ranged=0,
            defense=4,
            height=2,
            stat_block_configs=[self.stat_block_config],
            unit_size=2,  # REGIMENT
            unit_type=UnitType.CAVALRY,
            marker="T"),
            unit_size=2
        )

        unit = Unit(stat_block)

        # Verify that initially it has no special rules
        self.assertFalse(unit.has_special_rule(SpecialRuleType.THUNDEROUS_CHARGE))

        # Add a special rule
        unit.add_special_rule(self.thunderous_charge)

        # Verify that it now has the special rule
        self.assertTrue(unit.has_special_rule(SpecialRuleType.THUNDEROUS_CHARGE))

        # Verify that it doesn't have other special rules
        self.assertFalse(unit.has_special_rule(SpecialRuleType.PHALANX))

    def test_add_multiple_special_rules_to_stat_block(self):
        """Test that multiple special rules can be added to StatBlock."""
        # Create a basic StatBlock
        stat_block = StatBlock(stat_block_template=StatBlockTemplate(
            name="Test Unit",
            speed=5,
            melee=4,
            ranged=0,
            defense=4,
            height=2,
            stat_block_configs=[self.stat_block_config],
            unit_size=2,  # REGIMENT
            unit_type=UnitType.INFANTRY,
            marker="T"),
            unit_size=2
        )

        unit = Unit(stat_block)

        # Add multiple special rules
        unit.add_special_rule(self.thunderous_charge)
        unit.add_special_rule(self.phalanx)

        # Verify that it has both rules
        self.assertTrue(unit.has_special_rule(SpecialRuleType.THUNDEROUS_CHARGE))
        self.assertTrue(unit.has_special_rule(SpecialRuleType.PHALANX))

    def test_remove_special_rule_from_stat_block(self):
        """Test that special rules can be removed from StatBlock."""
        # Create a StatBlock with a special rule
        stat_block = StatBlock(stat_block_template=StatBlockTemplate(
            name="Test Infantry",
            speed=5,
            melee=4,
            ranged=0,
            defense=4,
            height=2,
            stat_block_configs=[self.stat_block_config],
            unit_size=2,  # REGIMENT
            unit_type=UnitType.INFANTRY,
            marker="I"),
            unit_size=2
        )

        unit = Unit(stat_block)

        unit.add_special_rule(self.thunderous_charge)

        # Verify that it has the rule
        self.assertTrue(unit.has_special_rule(SpecialRuleType.THUNDEROUS_CHARGE))

        # Remove the rule
        unit.remove_special_rule(self.thunderous_charge.rule_type)

        # Verify that it no longer has the rule
        self.assertFalse(unit.has_special_rule(SpecialRuleType.THUNDEROUS_CHARGE))

    def test_special_rules_in_unit_stat_block(self):
        """Test that special rules are handled correctly in UnitStatBlock."""
        # Create a UnitStatBlock with special rules

        stat_block = StatBlock(stat_block_template=StatBlockTemplate(
            name="Test Cavalry",
            speed=5,
            melee=4,
            ranged=0,
            defense=4,
            height=2,
            stat_block_configs=[self.stat_block_config],
            unit_size=2,  # REGIMENT
            unit_type=UnitType.CAVALRY,
            marker="C",
            special_rules=[self.thunderous_charge]),
            unit_size=2
        )

        unit = Unit(stat_block)

        # Create a StatBlock from the UnitStatBlock
        # stat_block = StatBlock.from_unit_stat_block(unit_stat_block)

        # Verify that the StatBlock has the special rule from the UnitStatBlock
        self.assertTrue(unit.has_special_rule(SpecialRuleType.THUNDEROUS_CHARGE))

        # Add another rule to the StatBlock
        unit.add_special_rule(self.crushing_strength)

        # Verify that it now has both rules
        self.assertTrue(unit.has_special_rule(SpecialRuleType.THUNDEROUS_CHARGE))
        self.assertTrue(unit.has_special_rule(SpecialRuleType.CRUSHING_STRENGTH))

    def test_get_special_rule_value(self):
        """Test that the value of a special rule can be obtained."""
        # Create a StatBlock with special rules with values
        stat_block = StatBlock(stat_block_template=StatBlockTemplate(
            name="Test Unit",
            speed=5,
            melee=4,
            ranged=0,
            defense=4,
            height=2,
            stat_block_configs=[self.stat_block_config],
            unit_size=2,  # REGIMENT
            unit_type=UnitType.INFANTRY,
            marker="T"),
            unit_size=2
        )

        unit = Unit(stat_block)

        unit.add_special_rule(self.thunderous_charge)  # Value 1
        unit.add_special_rule(self.crushing_strength)  # Value 2

        # Verify that the correct values are obtained
        self.assertEqual(unit.get_special_rule_value(SpecialRuleType.THUNDEROUS_CHARGE), 1)
        self.assertEqual(unit.get_special_rule_value(SpecialRuleType.CRUSHING_STRENGTH), 2)

        # Verify that for a rule it doesn't have, it returns 0
        self.assertEqual(unit.get_special_rule_value(SpecialRuleType.PHALANX), 0)

    def test_extra_rules_parameter(self):
        """Test that the extra_rules parameter works correctly in has_special_rule."""

        # Create a RangedConfig with special rules
        ranged_config = RangedConfig(
            name="Test Catapult",
            ranged=4,
            attacks=10,
            range_=60,
            special_rules=[
                SpecialRule(
                    name="Ignore Cover",
                    description="Ignores cover penalty",
                    rule_type=SpecialRuleType.IGNORE_COVER
                ),
                SpecialRuleWithValue(
                    name="Blast",
                    description="Multiplies hits",
                    rule_type=SpecialRuleType.BLAST,
                    value=3
                )]
        )

        # Create a StatBlock without special rules
        stat_block = StatBlock(stat_block_template=StatBlockTemplate(
            name="Test Unit",
            speed=5,
            melee=4,
            ranged=0,
            defense=4,
            height=2,
            stat_block_configs=[self.stat_block_config],
            unit_size=2,  # REGIMENT
            unit_type=UnitType.INFANTRY,
            marker="T",
            ranged_config=ranged_config),
            unit_size=2
        )

        unit = Unit(stat_block)

        # Verify that it doesn't have the Phalanx rule
        self.assertFalse(unit.has_special_rule(SpecialRuleType.IGNORE_COVER))
        self.assertFalse(unit.has_special_rule(SpecialRuleType.BLAST))

        # Verify that with ranged config, the rule is detected
        self.assertTrue(unit.has_special_rule(SpecialRuleType.IGNORE_COVER, True))
        self.assertTrue(unit.has_special_rule(SpecialRuleType.BLAST, True))



if __name__ == '__main__':
    unittest.main()
