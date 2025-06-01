from enum import Enum, auto

class Constants:
    """Constants used throughout the warbringers system."""
    FLOAT_COMPARISON_EPSILON = 1e-6
    AURA_RADIUS = 6

class AttackDirection(Enum):
    """Enum representing attack direction."""
    FRONT = auto()
    FLANK = auto()
    REAR = auto()



class SpecialRuleType(Enum):
    """Enum representing all special rules that affect units or attacks."""
    BLAST = auto()
    #BRUTAL = auto() # Not implemented
    BIG_SHIELD = auto()
    #CLOAK_OF_DEATH = auto() # Not implemented
    CRUSHING_STRENGTH = auto()
    DREAD = auto()
    DUELIST = auto()
    ELITE = auto()
    ENSNARE = auto()
    FLY = auto()
    #HEADSTRONG = auto() # Not implemented
    IGNORE_COVER = auto()
    INDIVIDUAL = auto()
    INSPIRING = auto()
    IRON_RESOLVE = auto()
    LIFELEECH = auto()
    PATHFINDER = auto()
    PHALANX = auto()
    PIERCING = auto()
    #RADIANCE_OF_LIFE = auto() # Not implemented
    #RALLYING = auto() # Not implemented
    REGENERATION = auto()
    RELOAD = auto()
    SHAMBLING = auto()
    SHATTERING = auto()
    STEADY_AIM = auto()
    STRIDER = auto()
    THUNDEROUS_CHARGE = auto()
    VICIOUS = auto()
    STEALTHY = auto()

class UnitSize:
    """Unit size constants and conversion utilities."""
    SINGLE = 0
    TROOP = 1
    REGIMENT = 2
    HORDE = 3
    LEGION = 4

    @staticmethod
    def from_string(size: str) -> int:
        """
        Converts a size string to its corresponding integer value.
        
        Args:
            size: Size string (e.g., "TROOP", "REGIMENT")
            
        Returns:
            Integer value for the unit size
        """
        size_map = {
            "SINGLE": UnitSize.SINGLE,
            "TROOP": UnitSize.TROOP,
            "REGIMENT": UnitSize.REGIMENT,
            "HORDE": UnitSize.HORDE,
            "LEGION": UnitSize.LEGION
        }
        return size_map[size]


class Faction(Enum):
    """Enum representing available factions in the warbringers."""
    ELVES = "Elves"
    ORCS = "Orcs"
    UNDEAD = "Undead"
    HUMANS = "Humans"

    TEST = "Test"


from enum import Enum, auto

class UnitType(Enum):
    """Enum representing unit types in the warbringers."""
    INFANTRY = auto()
    HEAVY_INFANTRY = auto()
    CAVALRY = auto()
    CHARIOT = auto()
    LARGE_INFANTRY = auto()
    MONSTROUS_INFANTRY = auto()
    SWARM = auto()
    LARGE_CAVALRY = auto()
    WAR_ENGINE = auto()
    MONSTER = auto()
    TITAN = auto()

    @staticmethod
    def from_string(unit_type: str) -> "UnitType":
        """
        Converts a unit type string to its corresponding enum value.
        
        Args:
            unit_type: Unit type string (e.g., "infantry", "large cavalry")
            
        Returns:
            UnitType enum value
            
        Raises:
            ValueError: If the unit type is unknown
        """
        # Map of normalized strings to enum values
        type_map = {
            "infantry": UnitType.INFANTRY,
            "heavy infantry": UnitType.HEAVY_INFANTRY,
            "cavalry": UnitType.CAVALRY,
            "chariot": UnitType.CHARIOT,
            "large infantry": UnitType.LARGE_INFANTRY,
            "monstrous infantry": UnitType.MONSTROUS_INFANTRY,
            "swarm": UnitType.SWARM,
            "large cavalry": UnitType.LARGE_CAVALRY,
            "war engine": UnitType.WAR_ENGINE,
            "monster": UnitType.MONSTER,
            "titan": UnitType.TITAN,
        }

        # Normalize string for lookup
        normalized_type = unit_type.strip().replace("_", " ").lower()
        if normalized_type not in type_map:
            raise ValueError(f"Unknown unit type: {unit_type}")

        return type_map[normalized_type]


class NerveResult(Enum):
    """Enum representing the results of a nerve test."""
    STEADY = auto()
    WAVERING = auto()
    ROUT = auto()

class Movement(Enum):
    """Enum representing movement types in the warbringers."""
    HALT = auto()
    MOVE = auto()
    MARCH = auto()
    CHARGE = auto()