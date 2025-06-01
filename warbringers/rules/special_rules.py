from typing import Optional, Union

from warbringers.combat.dice_roller import DiceRoller
from warbringers.core.dice import Dice
from warbringers.core.models import SpecialRuleType


class SpecialRule():
    """Base class for special rules."""

    def __init__(self, name: str, description: str, rule_type: SpecialRuleType, range: Optional[int] = None,
                 can_stack: bool = False, max_stacks: int = 0):
        """
        Initializes a special rule.
        
        Args:
            name: Rule name
            description: Rule description
            rule_type: Type of special rule
            range: Effect range (optional) TODO: Not used, currently we use constant values for the range when needed
            can_stack: Whether the rule can stack with others of the same type
            max_stacks: Maximum number of stacks allowed
        """
        self._name = name
        self.description = description
        self.rule_type = rule_type
        self.range = range
        self.can_stack = can_stack
        self.max_stacks = max_stacks

    @property
    def value(self) -> int:
        """
        Base value of the rule (default is 0).
        
        Returns:
            Rule value (integer)
        """
        return 0

    @property
    def expected_value(self) -> float:
        """
        Expected value of the rule.
        
        Returns:
            Expected value (float)
        """
        return 0

    @property
    def name(self) -> str:
        """
        Name of the special rule.
        
        Returns:
            Rule name
        """
        return self._name

    def __str__(self):
        return self.name


class SpecialRuleWithValue(SpecialRule):
    """Special rule with a fixed value."""

    def __init__(self, name: str, description: str, rule_type: SpecialRuleType, value: int, **kwargs):
        """
        Initializes a special rule with a fixed value.
        
        Args:
            name: Rule name
            description: Rule description
            rule_type: Type of special rule
            value: Fixed value for the rule
            **kwargs: Additional arguments passed to parent class
        """
        super().__init__(name, description, rule_type, **kwargs)
        self._value = value

    @property
    def value(self) -> int:
        """
        Value of the rule.
        
        Returns:
            Fixed rule value
        """
        return self._value

    @property
    def name(self) -> str:
        """
        Name of the special rule with its value.
        
        Returns:
            Formatted rule name including value
        """
        return f"{self._name} ({self._value})"


class SpecialRuleWithRandom(SpecialRule):
    """Special rule with a random value based on dice."""

    def __init__(self, name: str, description: str, rule_type: SpecialRuleType, dice_config: dict, **kwargs):
        """
        Initializes a special rule with a random value.
        
        Args:
            name: Rule name
            description: Rule description
            rule_type: Type of special rule
            dice_config: Dice configuration for random value generation
            **kwargs: Additional arguments passed to parent class
        """
        super().__init__(name, description, rule_type, **kwargs)
        self.dice = Dice(**dice_config)

    @property
    def value(self) -> int:
        """
        Generates a random value using dice.
        
        Returns:
            Random value based on dice roll
        """
        dice_roller = DiceRoller.get_instance()
        return dice_roller.roll(1, self.dice.max_val, self.dice.mod_val)

    @property
    def expected_value(self) -> float:
        """
        Calculates the expected (average) value.
        
        Returns:
            Expected value of the dice roll
        """
        return (self.dice.max_val + 1) / 2 + self.dice.mod_val

    @property
    def name(self) -> str:
        """
        Name of the special rule with dice description.
        
        Returns:
            Formatted rule name including dice notation
        """
        mod = ""
        if self.dice.mod_val < 0:
            mod = str(self.dice.mod_val)  # Negative modifier
        elif self.dice.mod_val > 0:
            mod = f"+{self.dice.mod_val}"  # Positive modifier

        return f"{self._name} ({self.dice.num}D{self.dice.max_val}{mod})"


class SpecialRuleFactory:
    """Factory for creating special rule instances based on JSON data."""

    @staticmethod
    def create_rule(data: dict) -> SpecialRule:
        """
        Creates a special rule instance from the provided data.
        
        Args:
            data: Dictionary with rule configuration or rule name string
            
        Returns:
            SpecialRule instance
            
        Raises:
            ValueError: If rule type or class is unknown
        """
        if isinstance(data, str):
            # Map string to a SpecialRuleType (assumes string matches enum name)
            try:
                rule_type = SpecialRuleType[data.upper().replace(" ", "_")]
            except KeyError:
                raise ValueError(f"Unknown rule type: {data}")

            # Create a basic rule with the mapped type
            return SpecialRule(
                name=data,
                description=f"{data} special rule.",
                rule_type=rule_type
            )

        rule_type = SpecialRuleType[data['rule'].upper().replace(" ", "_")]

        # Map strings to classes
        rule_type_mapping = {
            "SpecialRule": SpecialRule,
            "SpecialRuleWithValue": SpecialRuleWithValue,
            "SpecialRuleWithRandom": SpecialRuleWithRandom,
        }

        # Get rule type from JSON
        rule_class_name = data.get("type")
        if rule_class_name not in rule_type_mapping:
            raise ValueError(f"Unknown rule type: {rule_class_name}")

        # Get corresponding class
        rule_class = rule_type_mapping[rule_class_name]

        # Create rule instance
        if rule_class == SpecialRule:
            return rule_class(
                name=data["name"],
                description=data.get("description", ""),
                rule_type=rule_type,
                can_stack=data.get("can_stack", False),
                max_stacks=data.get("max_stacks", 0)
            )
        elif rule_class == SpecialRuleWithValue:
            return rule_class(
                name=data["name"],
                description=data.get("description", ""),
                rule_type=rule_type,
                value=data["value"]
            )
        elif rule_class == SpecialRuleWithRandom:
            return rule_class(
                name=data["name"],
                description=data.get("description", ""),
                rule_type=rule_type,
                dice_config=data["dice"]
            )
        else:
            raise ValueError(f"Unhandled rule class: {rule_class_name}")


def create_special_rule(rule_type: SpecialRuleType, value: Union[int, bool] = True) -> SpecialRule:
    """
    Factory for creating special rules.
    
    Args:
        rule_type: Type of special rule
        value: Value associated with the rule
        
    Returns:
        SpecialRule: Appropriate special rule instance
    """
    # Create a base class instance with the rule type
    return SpecialRule(
        name=rule_type.name.replace('_', ' ').title(),
        description=f"{rule_type.name} special rule.",
        rule_type=rule_type
    )
