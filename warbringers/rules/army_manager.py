import json
from typing import Optional, Dict, List

from warbringers.core.models import Faction, UnitSize, UnitType
from warbringers.core.unit import Unit
from warbringers.rules.special_rules import SpecialRuleFactory
from warbringers.rules.stat_block import StatBlock, RangedConfig
from warbringers.rules.stat_block import StatBlockTemplate, StatBlockConfig


class ArmyRow:
    """Represents a row in an army (unit, size and quantity)."""
    def __init__(self, unit_id: str, size: UnitSize, number: int):
        """
        Initialize an army row.
        
        Args:
            unit_id: Unique identifier for the unit
            size: Size of the unit (TROOP, REGIMENT, HORDE, etc.)
            number: Quantity of units of this type
        """
        self.unit_id = unit_id
        self.size = size
        self.number = number

    def __str__(self):
        return f"ArmyRow(UnitID={self.unit_id}, Size={self.size}, Number={self.number})"


class Army:
    """Represents an army."""
    def __init__(self, name: str):
        """
        Initialize an army.
        
        Args:
            name: Name of the army
        """
        self.name = name
        self.army_rows: List[ArmyRow] = []

    def add_unit(self, unit_id: str, size: UnitSize, number: int):
        """
        Adds a row to the army.
        
        Args:
            unit_id: Unique identifier for the unit
            size: Size of the unit (TROOP, REGIMENT, HORDE, etc.)
            number: Quantity of units of this type
        """
        self.army_rows.append(ArmyRow(unit_id, size, number))

    def __str__(self):
        return f"Army(Name={self.name}, Rows={len(self.army_rows)})"



class ArmyManager:
    """Class to manage armies and configurations."""

    def __init__(self):
        """Initialize the army manager with empty collections."""
        self.preconfigured_armies: List[Army] = []  # Map faction to armies
        self.unit_stat_blocks: Dict[Faction, Dict[str, StatBlockTemplate]] = {}  # Map faction to UnitStatBlocks
        self.army_index: Dict[Faction, Dict[str, StatBlockTemplate]] = {}

    def add_unit_stat_block(self, faction: Faction, unit_id: str, unit_stat_block: StatBlockTemplate):
        """
        Adds a UnitStatBlock to a faction's index.
        
        Args:
            faction: The faction to add the unit to
            unit_id: Unique identifier for the unit
            unit_stat_block: Template with the unit's stats
        """
        if faction not in self.unit_stat_blocks:
            self.unit_stat_blocks[faction] = {}
        self.unit_stat_blocks[faction][unit_id] = unit_stat_block


    def get_stat_block(self, faction: Faction, unit_id: str, size: int) -> Optional[StatBlock]:
        """
        Gets the static configuration of a unit based on its UnitID, size and faction.
        
        Args:
            faction: The faction of the unit
            unit_id: The unit identifier
            size: The unit size
            
        Returns:
            A StatBlock for the specified unit or None if not found
            
        Raises:
            ValueError: If the faction or unit is not found
        """
        if faction not in self.army_index:
            raise ValueError(f"Faction {faction} has no configured units.")

        unit_stat_block = self.army_index[faction].get(unit_id)
        if not unit_stat_block:
            raise ValueError(f"Unit {unit_id} not found in faction {faction}.")

        return StatBlock(unit_stat_block, size)


    def get_preconfigured_army(self, team: int) -> Optional[Army]:
        """
        Gets a preconfigured army for a team within a faction.

        Args:
            team: The team identifier

        Returns:
            The preconfigured army for the team or None if not found

        Raises:
            IndexError: If the team doesn't exist
        """
        if team >= len(self.preconfigured_armies):
            raise IndexError(f"Team {team} doesn't exist.")
        return self.preconfigured_armies[team]


    def add_preconfigured_army(self, army: Army):
        """
        Adds a preconfigured army to a faction.

        Args:
            army: The army to add to the preconfigured list
        """
        self.preconfigured_armies.append(army)

    def load_faction_units_from_json(self, json_file: str):
        """
        Loads faction units from a JSON file.
        
        Args:
            json_file: Path to the JSON file
        """
        with open(json_file, 'r') as file:
            data = json.load(file)

        faction_name = data["faction"]
        faction = Faction[faction_name.upper()]  # Convert faction name to enum

        if faction not in self.army_index:
            self.army_index[faction] = {}

        for unit_data in data["units"]:
            unit_stat_block = self._create_unit_stat_block(unit_data)
            self.army_index[faction][unit_data["unit_id"]] = unit_stat_block

    def _create_unit_stat_block(self, unit_data: dict) -> StatBlockTemplate:
        """
        Creates a UnitStatBlock from JSON data.
        
        Args:
            unit_data: Dictionary with unit data from JSON
            
        Returns:
            A StatBlockTemplate created from the data
        """
        stat_block_configs = [
            StatBlockConfig(
                unit_size= UnitSize.from_string(config["unit_size"]),
                unit_strength=config["unit_strength"],
                attacks=config["attacks"],
                nerve_wave=config["nerve_wave"],
                nerve_rout=config["nerve_rout"],
                points=config["points"]
            )
            for config in unit_data["stat_block_configs"]
        ]

        # Create special rules using the factory
        special_rules = [
            SpecialRuleFactory.create_rule(rule_data)
            for rule_data in unit_data.get("special_rules", [])
        ]

        # Process ranged attack configuration
        ranged_config = None
        if "ranged_config" in unit_data and unit_data["ranged_config"]:
            ranged_data = unit_data["ranged_config"]
            ranged_config = RangedConfig(
                name=ranged_data["name"],
                ranged=ranged_data["ranged"],
                attacks=ranged_data["attacks"],
                range_=ranged_data["range"],
                vfx=ranged_data.get("vfx"),
                special_rules=[
                    SpecialRuleFactory.create_rule(rule_data)
                    for rule_data in ranged_data.get("special_rules", [])
                ]
            )

        return StatBlockTemplate(
            name=unit_data["name"],
            speed=unit_data["speed"],
            melee=unit_data["melee"],
            ranged=unit_data["ranged"],
            defense=unit_data["defense"],
            height=unit_data["height"],
            stat_block_configs=stat_block_configs,
            unit_size=stat_block_configs[0].unit_size,
            ranged_config=ranged_config,
            keywords=unit_data.get("keywords", []),
            special_rules=special_rules,
            unit_type=UnitType.from_string(unit_data["type"]),
            marker=unit_data["marker"],
        )

    def load_army_list_from_json(self, json_file: str) -> Dict:
        """
        Loads an army list from a JSON file.
        
        Args:
            json_file: Path to the JSON file
            
        Returns:
            Dictionary with the army list containing 'name' and 'units' keys
            
        Raises:
            ValueError: If the faction or unit is not found
        """
        with open(json_file, 'r') as file:
            data = json.load(file)

        faction_name = data["faction"]
        faction = Faction[faction_name.upper()]  # Convert name to enum

        if faction not in self.army_index:
            raise ValueError(f"Faction {faction_name} not found in ArmyIndex.")

        army_list = {
            "name": data["name"],
            "units": []
        }

        for row in data["army_rows"]:
            unit_id = row["unit_id"]
            unit_size = UnitSize.from_string(row["unit_size"])
            number = row["number"]

            if unit_id not in self.army_index[faction]:
                raise ValueError(f"Unit {unit_id} not found in faction {faction_name}.")

            # Get the base UnitStatBlock
            base_stat_block = self.army_index[faction][unit_id]

            # Clone the unit for each specified size
            for _ in range(number):
                stat_block = StatBlock(base_stat_block, unit_size)
                unit_clone = Unit(stat_block)
                army_list["units"].append(unit_clone)

        return army_list

    @staticmethod
    def clone_army_list(army_list):
        """
        Creates a copy of the army_list where each unit has a new ID
        
        Args:
            army_list: Dictionary with 'name' and 'units'
            
        Returns:
            A new dictionary with cloned units (new IDs) or None if army_list is None
        """
        if army_list is None:
            return None

        new_army_list = {
            'name': army_list['name'] + " (copy)",
            'units': []
        }

        # For each unit in the original list
        for unit in army_list['units']:
            # This will automatically assign a new ID
            new_unit = Unit(unit.stat_block)

            # Copy the other attributes
            new_unit.forward = unit.forward
            new_unit.position = unit.position
            new_unit.team = unit.team
            # We don't copy engaged_with, this function is for cloning army lists in a pre-simulation state

            new_army_list['units'].append(new_unit)

        return new_army_list

    def __str__(self):
        return f"ArmyManager with factions: {list(self.army_index.keys())}"


