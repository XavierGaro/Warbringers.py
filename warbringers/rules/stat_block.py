from collections import defaultdict
from typing import Optional, List, DefaultDict

from warbringers.core.models import UnitType, SpecialRuleType
from warbringers.rules.special_rules import SpecialRule, SpecialRuleFactory


class RangedConfig:
    """Class representing the configuration of a ranged attack."""
    def __init__(self, name: str, ranged: int, attacks: int, range_: int,
                 vfx: Optional[str] = None, special_rules: Optional[List[SpecialRule]] = None):
        """
        Initializes a ranged attack configuration.
        
        Args:
            name: Attack name
            ranged: Attack accuracy
            attacks: Number of attacks
            range_: Maximum range in measurement units
            vfx: Path to associated visual effect (optional)
            special_rules: Special rules applied to the attack (optional)
        """
        self._name = name
        self._ranged = ranged  # Attack accuracy
        self._attacks = attacks  # Number of attacks
        self._range = range_  # Maximum range in measurement units
        self.vfx = vfx  # Path to associated visual effect
        self._special_rules = special_rules if special_rules else []  # Special rules applied to the attack

    # Properties
    @property
    def name(self) -> str:
        """
        Name of the ranged attack.
        
        Returns:
            Attack name
        """
        return self._name

    @property
    def ranged(self) -> int:
        """
        Ranged attack accuracy.
        
        Returns:
            Accuracy value
        """
        return self._ranged

    @property
    def attacks(self) -> int:
        """
        Number of attacks performed.
        
        Returns:
            Number of attacks
        """
        return self._attacks

    @property
    def range(self) -> int:
        """
        Maximum range of the attack.
        
        Returns:
            Maximum range
        """
        return self._range

    @property
    def special_rules(self) -> List[SpecialRule]:
        """
        List of special rules associated with the attack.
        
        Returns:
            List of special rules
        """
        return self._special_rules

    @property
    def detail(self) -> str:
        """
        Returns attack details, including range and special rules.
        
        Returns:
            Formatted string with attack details
        """
        # If no special rules, show only name and range
        if not self._special_rules:
            return f"{self._name} (Range: {self._range}\")"

        # Build list of special rule names
        rules = [rule.name for rule in self._special_rules]
        detail = ", ".join(rules)

        # Include range and special rules in the detail
        return f"{self._name} (Range: {self._range}\", {detail})"

    def __str__(self):
        return f"RangedConfig(name={self._name}, ranged={self._ranged}, attacks={self._attacks}, range={self._range})"

class RangedConfigFactory:
    """Factory for creating ranged attack configurations."""

    @staticmethod
    def create_ranged_config(data: dict, special_rule_factory: SpecialRuleFactory) -> RangedConfig:
        """
        Creates a RangedConfig instance from the provided data.
        
        Args:
            data: Dictionary with ranged configuration data
            special_rule_factory: Factory for creating special rules
            
        Returns:
            RangedConfig instance
        """
        special_rules = [
            special_rule_factory.create_rule(rule_data)
            for rule_data in data.get("special_rules", [])
        ]

        return RangedConfig(
            name=data["name"],
            ranged=data["ranged"],
            attacks=data["attacks"],
            range_=data["range"],
            vfx=data.get("vfx"),
            special_rules=special_rules
        )

class StatBlockConfig:
    """
    Specific configuration for a unit size.
    """

    def __init__(self, unit_size: int, unit_strength: int, attacks: int,
                 nerve_wave: int, nerve_rout: int, points: int):
        """
        Initializes a stat block configuration for a specific unit size.
        
        Args:
            unit_size: Size of the unit
            unit_strength: Strength of the unit (useful in advanced phases)
            attacks: Number of attacks
            nerve_wave: Nerve value for wavering
            nerve_rout: Nerve value for routing
            points: Point cost
        """
        self.unit_size = unit_size
        self.unit_strength = unit_strength
        self.attacks = attacks
        self.nerve_wave = nerve_wave
        self.nerve_rout = nerve_rout
        self.points = points

    def __str__(self):
        return (f"StatBlockConfig(Size={self.unit_size}, Strength={self.unit_strength}, "
                f"Attacks={self.attacks}, Nerve={self.nerve_wave}/{self.nerve_rout}, Points={self.points})")


class StatBlockTemplate:
    def __init__(self, name: str, speed: int, melee: int, ranged: int, defense: int, height: int,
                 stat_block_configs: List[StatBlockConfig], unit_size: int, unit_type: UnitType, hero: bool = False,
                 marker: str = "?", special_rules: Optional[List[SpecialRule]] = None,
                 ranged_config: Optional[RangedConfig] = None, keywords: Optional[List[str]] = None):
        """
        Initializes a stat block template.
        
        Args:
            name: Unit name
            speed: Movement speed
            melee: Melee attack value
            ranged: Ranged attack value
            defense: Defense value
            height: Unit height
            stat_block_configs: List of configurations for different unit sizes
            unit_size: Default unit size
            unit_type: Unit type
            hero: Whether the unit is a hero
            marker: Visual marker for the unit
            special_rules: List of special rules
            ranged_config: Ranged attack configuration
            keywords: List of keywords for the unit
        """
        # General metadata
        self.name = name
        self.unit_type = unit_type
        self.hero = hero
        self.marker = marker

        # Basic constant statistics
        self.speed = speed
        self.melee = melee
        self.ranged = ranged
        self.defense = defense
        self.height = height

        # Size-specific configurations
        self.stat_block_configs = stat_block_configs
        self.unit_size = unit_size

        # Special rules and other configurations
        self.special_rules: DefaultDict[SpecialRuleType, List[SpecialRule]] = defaultdict(list)
        if special_rules:
            for rule in special_rules:
                self.special_rules[rule.rule_type].append(rule)

        self.ranged_config = ranged_config
        self.keywords = keywords if keywords else []

    def __str__(self):

        # Keywords
        keywords = ", ".join(self.keywords) if self.keywords else "None"

        # Special Rules
        special_rules = ", ".join(rule.name for rule in self.special_rules) if self.special_rules else "None"

        # Ranged Config
        ranged_config_detail = self.ranged_config.detail if self.ranged_config else "None"

        # Build line
        line = (
            f"{self.name:<20} | "
            f"Sp: {self.speed:<2} | Me: {self.melee:<2} | Ra: {self.ranged or '-':<2} | "
            f"Df: {self.defense:<2} | Hgt: {self.height:<2} | "
            f"Keywords: {keywords} | "
            f"Special Rules: {special_rules}"
        )

        # Add Ranged Config if it exists
        if self.ranged_config:
            line += f" | Ranged: {ranged_config_detail}"

        return line

class StatBlock:
    # Unit size name mapping
    _unit_size_names = {
        0: "Single",
        1: "Troop",
        2: "Regiment",
        3: "Horde",
        4: "Legion"
    }

    """Class representing the dynamic statistics and state of a unit."""

    def __init__(self, stat_block_template: StatBlockTemplate, unit_size: int):
        """
        Initializes a stat block with a template and unit size.
        
        Args:
            stat_block_template: Reference to the template
            unit_size: Size of the unit
            
        Raises:
            ValueError: If no configuration exists for the specified unit size
        """
        # Reference to template
        self.stat_block_template = stat_block_template
        self.unit_size = unit_size

        config = self._get_config_for_size(unit_size)
        if not config:
            raise ValueError(f"No configuration exists for unit size: {unit_size}")
        self.attacks = config.attacks
        self.nerve_wave = config.nerve_wave
        self.nerve_rout = config.nerve_rout
        self.points = config.points

        # Configuration for selected size
        self._current_config = self._get_config_for_size(unit_size)

    # Properties that access UnitStatBlock

    @property
    def name(self) -> str:
        """
        Unit name.
        
        Returns:
            Unit name
        """
        return self.stat_block_template.name

    @property
    def unit_type(self) -> UnitType:
        """
        Unit type.
        
        Returns:
            Unit type enumeration
        """
        return self.stat_block_template.unit_type

    @property
    def marker(self) -> str:
        """
        Visual marker for the unit.
        
        Returns:
            Marker character
        """
        return self.stat_block_template.marker

    @property
    def melee(self) -> int:
        """
        Melee attack value.
        
        Returns:
            Melee value
        """
        return self.stat_block_template.melee

    @property
    def ranged(self) -> int:
        """
        Ranged attack value.
        
        Returns:
            Ranged value
        """
        return self.stat_block_template.ranged

    @property
    def defense(self) -> int:
        """
        Defense value.
        
        Returns:
            Defense value
        """
        return self.stat_block_template.defense

    @property
    def speed(self) -> int:
        """
        Movement speed.
        
        Returns:
            Speed value
        """
        return self.stat_block_template.speed

    @property
    def height(self) -> int:
        """
        Unit height.
        
        Returns:
            Height value
        """
        return self.stat_block_template.height

    @property
    def ranged_config(self) -> Optional[RangedConfig]:
        """
        Ranged attack configuration of the unit.
        
        Returns:
            RangedConfig object or None
        """
        return self.stat_block_template.ranged_config

    @property
    def special_rules(self):
        """
        Special rules for the unit.
        
        Returns:
            Dictionary of special rules by type
        """
        return self.stat_block_template.special_rules

    def _get_config_for_size(self, unit_size: int) -> Optional[StatBlockConfig]:
        """
        Gets the configuration for a specific size.
        
        Args:
            unit_size: Size to look for
            
        Returns:
            StatBlockConfig for the size or None if not found
        """
        for config in self.stat_block_template.stat_block_configs:
            if config.unit_size == unit_size:
                return config
        return None

    @property
    def unit_size_name(self) -> str:
        """
        Gets the name for the current unit size.
        
        Returns:
            Size name (e.g., "Troop", "Regiment")
        """
        return self._unit_size_names[self.unit_size]

    def __str__(self):
        config = self._get_config_for_size(self.unit_size)
        if not config:
            raise ValueError(f"No configuration available for unit size {self.unit_size}")

        # Keywords
        keywords = ", ".join(self.stat_block_template.keywords) if self.stat_block_template.keywords else "None"

        # Special Rules
        special_rules = ", ".join(rule.name for rule in
                                  self.stat_block_template.special_rules) if self.stat_block_template.special_rules else "None"

        # Ranged Config
        ranged_config_detail = self.ranged_config.detail if self.ranged_config else "None"

        # Build line
        line = (
            f"{self.name:<20} | "
            f"Size: {self.unit_size_name:<10} | "
            f"Sp: {self.speed:<2} | Me: {self.melee:<2} | Ra: {self.ranged or '-':<2} | "
            f"Df: {self.defense:<2} | Atk: {self.attacks:<2} | Hgt: {self.height:<2} | "
            f"Nerve: {self.nerve_wave:<2}/{config.nerve_rout:<2} | "
            f"Pts: {self.points:<3} | "
            f"Keywords: {keywords} | "
            f"Special Rules: {special_rules}"
        )

        # Add Ranged Config if it exists
        if self.ranged_config:
            line += f" | Ranged: {ranged_config_detail}"

        return line
