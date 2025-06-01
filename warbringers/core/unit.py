from collections import defaultdict
from typing import Set, List, DefaultDict

import numpy as np

from warbringers.core.models import SpecialRuleType
from warbringers.rules.special_rules import SpecialRule
from warbringers.rules.stat_block import StatBlock

# Counter for auto-incrementing IDs
_next_unit_id = 0


class Unit:
    """Class representing a unit on the board."""

    def __init__(self, stat_block: StatBlock):
        """
        Initializes a unit with a stat block.
        
        Args:
            stat_block: StatBlock with the unit's statistics
        """
        global _next_unit_id

        # immutable
        self.id = _next_unit_id
        _next_unit_id += 1
        self.stat_block = stat_block

        # The team is not immutable because units are created at different times, and the team is assigned later
        self.team = -1

        # mutable state
        self.forward = (0, 1)
        self.position = (0, 0)
        self._engaged_with: Set[int] = set()
        self._damage_taken = 0

        self._inspired = False
        self._frightened = False
        self._shattering = False
        self._in_cover = False  # updated after move

        # Resets every turn
        self._marched = False
        self._moved = False
        self._hindered = False
        self._disordered = False
        self._wavering = False

        # Unit-specific special rules
        self._added_special_rules: DefaultDict[SpecialRuleType, List[SpecialRule]] = defaultdict(list)

    @property
    def ranged_config(self):
        """
        Ranged attack configuration of the unit.
        
        Returns:
            RangedConfig of the unit
        """
        return self.stat_block.ranged_config

    @property
    def marker(self) -> str:
        """
        Visual marker for the unit.
        
        Returns:
            Marker character
        """
        return self.stat_block.marker

    def can_run(self) -> bool:
        """
        Determines if the unit can run.
        
        Returns:
            True if the unit can run, False otherwise
        """
        return self.can_move() and not self.has_special_rule(SpecialRuleType.SHAMBLING)

    def can_move(self) -> bool:
        """
        Determines if the unit can move.
        
        Returns:
            True if the unit can move, False otherwise
        """
        return self.stat_block.speed > 0 and not self.is_engaged and not self.is_wavering

    @staticmethod
    def look_at(self, look_position: tuple[int, int]):
        """
        Updates the forward vector to point towards a position.
        
        Args:
            self: Unit whose forward vector will be updated
            look_position: Position to look at
        """
        if self.position == look_position:
            return

        # Calculate new forward vector based on movement direction
        direction = np.array(look_position) - np.array(self.position)
        direction_norm = np.linalg.norm(direction)
        if direction_norm != 0:  # Avoid division by zero
            self.forward = direction / direction_norm

    def engage(self, other_unit: "Unit"):
        """
        Engage with another unit. Engagement is mutual: if A engages B, B is also engaged with A.
        
        Args:
            other_unit: Unit to engage with
        """
        self._engaged_with.add(other_unit.id)
        other_unit._engaged_with.add(self.id)

    def take_damage(self, amount: int):
        """
        Applies damage to the unit.
        
        Args:
            amount: Amount of damage to apply
            
        Raises:
            ValueError: If damage amount is negative
        """
        if amount < 0:
            raise ValueError("Taken damagen can't be negative")

        self._damage_taken += amount

    def heal_damage(self, amount):
        """
        Heals damage from the unit.
        
        Args:
            amount: Amount of damage to heal
            
        Returns:
            Actual amount of damage healed
        """
        effective_heal = min(self.damage_taken, amount)
        self._damage_taken -= effective_heal
        return effective_heal

    def clear_start(self):
        """Clears states that reset at the start of the turn."""
        # Reset movement states
        self._marched = False
        self._moved = False
        self._hindered = False

        self._frightened = False
        self._inspired = False

    def clear_end(self):
        """Clears states that reset at the end of the turn."""
        self._disordered = False
        self._wavering = False
        self._shattering = False
        self._frightened = False

    @property
    def is_engaged(self) -> bool:
        """
        Determines if the unit is in combat.
        
        Returns:
            True if the unit is engaged in combat, False otherwise
        """
        return len(self._engaged_with) > 0

    def get_engaged_units(self):
        """
        Gets the set of units this unit is engaged with.
        
        Returns:
            Set of unit IDs this unit is engaged with
        """
        return self._engaged_with

    def can_shoot(self, ignore_move: bool = False) -> bool:
        """
        Determines if the unit can shoot.
        
        A unit can shoot if:
        - Not engaged in combat
        - Has a ranged weapon (ranged_config)
        - Has not marched
        - If it has RELOAD, it cannot have moved or marched
        
        Args:
            ignore_move: If True, ignores movement restrictions
            
        Returns:
            True if the unit can shoot, False otherwise
        """
        if not self.ranged_config:
            return False

        if self.is_engaged:
            return False

        if self._disordered:
            return False

        if ignore_move:
            return True

        # Movement restrictions:

        # If it has marched, it cannot shoot
        if self.has_marched:
            return False

        # If it has RELOAD, it cannot have moved or marched to shoot
        if (self.has_special_rule(SpecialRuleType.RELOAD, True) and
                self.has_moved):
            return False

        return True

    @property
    def has_ranged_attack(self) -> bool:
        """
        Checks if the unit has ranged attacks.
        
        Returns:
            True if the unit has ranged attacks, False otherwise
        """
        return self.ranged_config is not None

    @staticmethod
    def _generate_id():
        """
        Generates a unique ID for the unit.
        
        Returns:
            Unique ID
        """
        # Simple implementation incrementing a counter
        Unit._next_id += 1
        return Unit._next_id

    def __repr__(self):
        return f"Unit({self.stat_block}, pos={self.position}, forward={self.forward})"

    @property
    def name(self):
        """
        Gets the unit name with ID.
        
        Returns:
            Formatted unit name with ID
        """
        return f"{self.stat_block.name}[{self.id}]"

    def __str__(self):
        return self.name

    def reset(self):
        """
        Resets all unit states to their initial values.
        
        Returns:
            Self for method chaining
        """
        # Reset unit states
        self.forward = (0, 0)
        self._engaged_with.clear()

        # Reset states
        self._damage_taken = 0
        self._inspired = False
        self._frightened = False
        self._shattering = False
        self._hindered = False
        self._disordered = False
        self._in_cover = False
        self._moved = False
        self._marched = False
        self._wavering = False

        # Reset special rules
        self._added_special_rules.clear()

        return self

    @property
    def unit_type(self):
        """
        Gets the unit type.
        
        Returns:
            Unit type enumeration
        """
        return self.stat_block.unit_type

    @property
    def speed(self) -> int:
        """
        Gets the unit's speed.
        
        Returns:
            Speed value
        """
        return self.stat_block.speed

    @property
    def ranged(self) -> int:
        """
        Gets the unit's ranged attack value.
        
        Returns:
            Ranged attack value
        """
        return self.ranged_config.ranged if self.ranged_config else self.stat_block.ranged

    @property
    def melee(self) -> int:
        """
        Gets the unit's melee attack value.
        
        Returns:
            Melee attack value
        """
        return self.stat_block.melee

    @property
    def defense(self) -> int:
        """
        Gets the unit's defense value.
        
        Returns:
            Defense value
        """
        return self.stat_block.defense

    @property
    def ranged_attacks(self) -> int:
        """
        Gets the number of ranged attacks the unit can make.
        
        Returns:
            Number of ranged attacks
        """
        return self.ranged_config.attacks if self.ranged_config and self.ranged_config.attacks > 0 else self.melee_attacks

    @property
    def melee_attacks(self) -> int:
        """
        Gets the number of melee attacks the unit can make.
        
        Returns:
            Number of melee attacks
        """
        return self.stat_block.attacks

    @property
    def nerve_rout(self) -> int:
        """
        Gets the unit's nerve value for routing.
        
        Returns:
            Nerve rout value
        """
        return self.stat_block.nerve_rout

    @property
    def nerve_wave(self) -> int:
        """
        Gets the unit's nerve value for wavering.
        
        Returns:
            Nerve wave value
        """
        return self.stat_block.nerve_wave

    @property
    def points(self) -> int:
        """
        Gets the unit's point cost.
        
        Returns:
            Point cost
        """
        return self.stat_block.points

    def set_marched(self, has_marched: bool):
        """
        Sets whether the unit has marched.
        
        Args:
            has_marched: True if the unit has marched, False otherwise
        """
        self._marched = has_marched

    @property
    def has_marched(self) -> bool:
        """
        Checks if the unit has marched.
        
        Returns:
            True if the unit has marched, False otherwise
        """
        return self._marched

    def set_moved(self, has_moved: bool):
        """
        Sets whether the unit has moved.
        
        Args:
            has_moved: True if the unit has moved, False otherwise
        """
        self._moved = has_moved

    @property
    def has_moved(self) -> bool:
        """
        Checks if the unit has moved.
        
        Returns:
            True if the unit has moved, False otherwise
        """
        return self._moved

    def set_wavering(self, wavering: bool):
        """
        Sets whether the unit is wavering.
        
        Args:
            wavering: True if the unit is wavering, False otherwise
        """
        self._wavering = wavering

    @property
    def is_wavering(self):
        """
        Checks if the unit is wavering.
        
        Returns:
            True if the unit is wavering, False otherwise
        """
        return self._wavering

    @property
    def damage_taken(self) -> int:
        """
        Gets the amount of damage taken by the unit.
        
        Returns:
            Amount of damage taken
        """
        return self._damage_taken

    def set_cover(self, has_cover: bool):
        """
        Sets whether the unit has cover.
        
        Args:
            has_cover: True if the unit has cover, False otherwise
        """
        self._in_cover = has_cover

    @property
    def has_cover(self) -> bool:
        """
        Checks if the unit has cover.
        
        Returns:
            True if the unit has cover, False otherwise
        """
        return self._in_cover

    def hinder(self):
        """Marks the unit as hindered."""
        self._hindered = True

    @property
    def is_hindered(self) -> bool:
        """
        Checks if the unit is hindered.
        
        Returns:
            True if the unit is hindered, False otherwise
        """
        return self._hindered

    def disorder(self):
        """Marks the unit as disordered."""
        self._disordered = True

    @property
    def is_disordered(self) -> bool:
        """
        Checks if the unit is disordered.
        
        Returns:
            True if the unit is disordered, False otherwise
        """
        return self._disordered

    @property
    def is_devastated(self) -> bool:
        """
        Checks if the unit is devastated (damage exceeds nerve_rout).
        
        Returns:
            True if the unit is devastated, False otherwise
        """
        return self._damage_taken > self.stat_block.nerve_rout

    def inspire(self):
        """Increases inspiration."""
        self._inspired = True

    @property
    def is_inspired(self) -> bool:
        """
        Checks if the unit is inspired.
        
        Returns:
            True if the unit is inspired, False otherwise
        """
        return self.has_special_rule(SpecialRuleType.INSPIRING) or self._inspired > 0

    def has_special_rule(self, rule_type: SpecialRuleType, use_ranged_rules: bool = False) -> bool:
        """
        Checks if the unit has a special rule.
        
        Args:
            rule_type: Type of rule to check
            use_ranged_rules: If True, also checks rules from ranged_config
            
        Returns:
            True if the unit has the rule, False otherwise
        """
        # First check locally added rules
        if rule_type in self._added_special_rules and self._added_special_rules[rule_type]:
            return True

        # Check in ranged_config if requested
        if use_ranged_rules and self.ranged_config and self.ranged_config.special_rules:
            if any(rule.rule_type == rule_type for rule in self.ranged_config.special_rules):
                return True

        # Finally check in stat_block
        return rule_type in self.stat_block.special_rules

    def _gather_special_rules(
            self,
            rule_type: SpecialRuleType,
            use_ranged_rules: bool = False
    ) -> List[SpecialRule]:
        """
        Gathers all special rules of a given type, combining:
          1. Rules defined in the stat_block template
          2. Rules dynamically added in _added_special_rules
          3. (Optional) Rules from ranged_config if use_ranged_rules is True

        Args:
            rule_type: The rule type to gather
            use_ranged_rules: If True, also include rules from ranged_config, default False

        Returns:
            List of all SpecialRule instances that match rule_type
        """
        base_rules = self.stat_block.stat_block_template.special_rules.get(rule_type, [])
        added_rules = self._added_special_rules.get(rule_type, [])
        ranged_rules = []
        if use_ranged_rules and getattr(self, "ranged_config", None):
            ranged_rules = [
                r for r in self.ranged_config.special_rules
                if r.rule_type == rule_type
            ]
        return base_rules + added_rules + ranged_rules

    def _compute_special_rule(
            self,
            rules: List[SpecialRule],
            value_attr: str
    ) -> int:
        """
        Aggregates a list of rules: if any can stack, sum their stack_attr
        up to a maximum of max_stacks; if not, return the highest .value of the non-stackable ones.

        Args:
            rules: Already filtered and combined rules
            value_attr: Name of the attribute to accumulate in stackable rules
                ('value' or 'expected_value')

        Returns:
            Aggregated value according to stacking policy or maximum
        """
        if not rules:
            return 0

        max_nonstack = 0
        sum_stack = 0
        max_stacks = 0
        can_stack = False

        for rule in rules:
            if rule.can_stack:
                can_stack = True
                max_stacks = rule.max_stacks
                sum_stack += getattr(rule, value_attr)
            else:
                max_nonstack = max(max_nonstack, getattr(rule, value_attr))

        return min(sum_stack, max_stacks) if can_stack else max_nonstack

    def get_special_rule_value(
            self,
            rule_type: SpecialRuleType,
            use_ranged_rules: bool = False
    ) -> int:
        """
        Gets the value of a special rule, applying the stacking logic
        or maximum on the `value` attribute.

        Args:
            rule_type: Rule type to query
            use_ranged_rules: If True, also include rules from ranged_config, default False

        Returns:
            Calculated rule value (`.value`)
        """
        rules = self._gather_special_rules(rule_type, use_ranged_rules)
        return self._compute_special_rule(rules, value_attr="value")

    def get_special_rule_expected_value(
            self,
            rule_type: SpecialRuleType,
            use_ranged_rules: bool = False
    ) -> int:
        """
        Gets the expected value of a special rule, applying the stacking logic
        or maximum on the `expected_value` attribute.

        Args:
            rule_type: Rule type to query
            use_ranged_rules: If True, also include rules from ranged_config, default False

        Returns:
            Calculated rule value (`.expected_value`)
        """
        rules = self._gather_special_rules(rule_type, use_ranged_rules)
        return self._compute_special_rule(rules, value_attr="expected_value")

    def add_special_rule(self, rule: SpecialRule):
        """
        Adds a special rule to the unit.
        
        Args:
            rule: Special rule to add
        """
        self._added_special_rules[rule.rule_type].append(rule)

    def remove_special_rule(self, rule_type: SpecialRuleType):
        """
        Removes all rules of a specific type.
        
        Args:
            rule_type: Type of rule to remove
        """
        if rule_type in self._added_special_rules:
            self._added_special_rules[rule_type].clear()

    def dread(self):
        """Sets the fear effect."""
        self._frightened = True

    @property
    def is_frightened(self) -> bool:
        """
        Checks if the unit is under the effect of fear.
        
        Returns:
            True if the unit is frightened, False otherwise
        """
        return self._frightened

    # Methods related to states
    @property
    def is_shattered(self) -> bool:
        """
        Indicates if the unit is in a shattered state.
        
        Returns:
            True if the unit is shattered, False otherwise
        """
        return self._shattering

    def shatter(self):
        """Activates the shattered state if applicable."""
        self._shattering = True

    @staticmethod
    def reset_unit_ids():
        """Resets the unit ID counter. Useful for testing and simulations."""
        global _next_unit_id
        _next_unit_id = 1

    def __copy__(self):
        global _next_unit_id

        next_unit_id_backup = _next_unit_id
        new_unit = Unit(self.stat_block)
        _next_unit_id = next_unit_id_backup

        new_unit.team = self.team
        new_unit.id = self.id

        # mutable state
        new_unit.forward = self.forward
        new_unit.position = self.position
        new_unit._engaged_with = self._engaged_with.copy()
        new_unit._damage_taken = self._damage_taken
        new_unit._inspired = self._inspired
        new_unit._frightened = self._frightened
        new_unit._shattering = self._shattering
        new_unit._shattering = self._in_cover
        new_unit._marched = self._marched
        new_unit._moved = self._moved
        new_unit._hindered = self._hindered
        new_unit._disordered = self._disordered
        new_unit._wavering = self._wavering
        new_unit._added_special_rules = self._added_special_rules.copy()

        return new_unit

    def __eq__(self, other):
        return self.id == other.id

    def __hash__(self):
        return hash(self.id)
