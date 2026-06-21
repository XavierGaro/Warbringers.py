
import numpy as np

from warbringers.combat.dice_roller import DiceRoller
from warbringers.core.models import AttackDirection, NerveResult, SpecialRuleType, UnitType, Constants
from warbringers.utils.game_logger import GameLogger, LogCategory
from warbringers.utils.utils import Utils


class CombatManager:
    def roll_nerve(self, first_roll: bool = False) -> int:
        """Simulates a nerve roll (2d6).
        
        Args:
            first_roll: Whether this is the first roll or a reroll.
            
        Returns:
            int: Result of the 2d6 roll.
        """
        dice_roller = DiceRoller.get_instance()
        return dice_roller.roll(1, 6) + dice_roller.roll(1, 6)

    def nerve_test(self, unit: "Unit", first_roll=True) -> NerveResult:
        """Simulates a nerve test for the unit.
        
        Args:
            unit: The unit to test.
            first_roll: Whether this is the first roll or a reroll.
            
        Returns:
            NerveResult: The result of the nerve test.
        """
        # Get nerve roll result
        roll = self.roll_nerve(not first_roll)

        nerve = NerveResult.STEADY
        roll_modifier = 0
        nerve_modifier = 0

        # Nerve modifiers
        if unit.is_frightened:
            nerve_modifier -= 2  # increased to 2 for more dramatic effect
        elif unit.is_shattered:
            roll_modifier += 2  # increased to 2 for more dramatic effect

        # Special cases: 2 (double 1) and 12 (double 6)
        if roll == 2:
            nerve = NerveResult.STEADY
        elif roll == 12:
            if roll + roll_modifier + unit.damage_taken >= unit.nerve_rout + nerve_modifier:
                nerve = NerveResult.ROUT
            else:
                nerve = NerveResult.WAVERING
        elif roll + roll_modifier + unit.damage_taken >= unit.nerve_rout + nerve_modifier:
            nerve = NerveResult.ROUT
        elif roll + roll_modifier + unit.damage_taken >= unit.nerve_wave + nerve_modifier:
            nerve = NerveResult.WAVERING

        GameLogger.result(
            f"  • Roll: {roll}+{roll_modifier}: {roll+roll_modifier}, damage: {unit.damage_taken:.2f}, total: {roll + roll_modifier + unit.damage_taken:.2f}, Modified Nerve: {unit.nerve_wave + nerve_modifier}/{unit.nerve_rout + nerve_modifier}",
            unit.team)
            
        # Apply result
        if nerve == NerveResult.WAVERING:
            unit.set_wavering(True)

        elif nerve == NerveResult.ROUT:
            # Reroll if inspired
            if unit.is_inspired and first_roll:
                GameLogger.result(f"{unit} is inspired and repeats the nerve test", unit.team)
                return self.nerve_test(unit, first_roll=False)

        if nerve == NerveResult.STEADY and unit.has_special_rule(SpecialRuleType.IRON_RESOLVE) and unit.damage_taken > 0:
            effective_heal = unit.heal_damage(1)
            GameLogger.combat(f"  → {unit} reinforces its resolve and recovers {effective_heal:.2f} wounds.", unit.team)

        return nerve

    def ranged_attack(self, attacker_unit: "Unit", target_unit: "Unit", board: "Board") -> (int, bool):
        """Calculates the damage from a ranged attack.

        Args:
            attacker_unit: The unit performing the attack.
            target_unit: The target unit of the attack.
            board: The warbringers board.

        Returns:
            tuple: Damage caused by the attack and whether the attack was executed.
        """
        # Check if unit can shoot
        if not attacker_unit.can_shoot():
            GameLogger.combat(f"{attacker_unit} cannot shoot", attacker_unit.team)
            return 0, False

        if not CombatManager.unit_can_shoot_to(attacker_unit, target_unit):
            GameLogger.combat(f"{attacker_unit} cannot shoot at {target_unit} (enemy engaged)",
                              attacker_unit.team)
            return 0, False

        # Calculate distance between units
        distance = Utils.calculate_distance(attacker_unit.position, target_unit.position)

        GameLogger.combat(f"{attacker_unit} shoots at {target_unit} at {round(distance, 1)} units distance",
                          attacker_unit.team)

        has_los, real_distance = CombatManager.has_line_of_sight(attacker_unit.position, target_unit.position, board,
                                                     max_distance=distance, calculated_distance=distance)

        if real_distance > distance:
            GameLogger.combat(f"  → {target_unit} is out of range {real_distance:.2f}", attacker_unit.team)
            return 0, False
        elif not has_los:
            GameLogger.combat(f"  → No line of sight to {target_unit}", attacker_unit.team)
            return 0, False

        if distance > 0:
            # Update forward to point at target
            attacker_unit.look_at(attacker_unit, target_unit.position)

        # Get attack and ranged values
        attacks = attacker_unit.ranged_attacks
        ranged = attacker_unit.ranged

        # Apply Big Shield special rule
        if target_unit.has_special_rule(SpecialRuleType.BIG_SHIELD):
            # Calculate attack direction
            attack_direction = CombatManager.calculate_attack_direction(attacker_unit, target_unit)
            if attack_direction == AttackDirection.FRONT:
                ranged = 6

        # Reduce attacks if devastated
        if attacker_unit.is_devastated:
            attacks //= 2

        # Modifiers
        hit_modifier = 0

        # Cover
        if target_unit.has_cover and not attacker_unit.has_special_rule(SpecialRuleType.IGNORE_COVER, True):
            hit_modifier += 1
            GameLogger.debug(f"  • Modifier +1 for cover", LogCategory.COMBAT)

        # Movement
        if attacker_unit.has_moved and not attacker_unit.has_special_rule(SpecialRuleType.STEADY_AIM, True):
            hit_modifier += 1
            GameLogger.debug(f"  • Modifier +1 for movement", LogCategory.COMBAT)

        # Individual
        if target_unit.has_special_rule(SpecialRuleType.INDIVIDUAL):
            hit_modifier += 1
            GameLogger.debug(f"  • Modifier +1 for individual", LogCategory.COMBAT)

        # Stealthy
        if target_unit.has_special_rule(SpecialRuleType.STEALTHY):
            hit_modifier += 1
            GameLogger.debug(f"  • Modifier +1 for stealthy", LogCategory.COMBAT)

        to_hit_value = ranged + hit_modifier

        # If to_hit > 6, reduce attacks by half and fix to_hit at 6
        if to_hit_value > 6:
            to_hit_value = 6
            attacks //= 2

        GameLogger.debug(
            f"  • Attacks: {attacks}, Skill: {ranged}{'+' + str(hit_modifier) if hit_modifier else ''}, To Hit: {to_hit_value}+",
            LogCategory.COMBAT)

        # Calculate hits
        hits = self.calculate_hits(attacks, to_hit_value,
                                             attacker_unit.has_special_rule(SpecialRuleType.ELITE))
        GameLogger.debug(f"  • Hits obtained: {hits}", LogCategory.COMBAT)

        # Apply BLAST rule
        blast_hits = self.calculate_blast_hits(attacker_unit, hits, True)
        if blast_hits > 0:
            GameLogger.debug(f"  • Total hits with blast: {blast_hits}", LogCategory.COMBAT)
            hits = blast_hits

        # Damage modifiers
        damage_modifier = 0

        # Piercing
        if attacker_unit.has_special_rule(SpecialRuleType.PIERCING, True):
            damage_modifier += attacker_unit.get_special_rule_value(SpecialRuleType.PIERCING, True)

        # Calculate damage
        defense_value = target_unit.defense - damage_modifier
        GameLogger.debug(
            f"  • Target defense: {target_unit.defense}{' -' + str(damage_modifier) if damage_modifier else ''} = {defense_value}+",
            LogCategory.COMBAT)

        damage = self.calculate_damage(hits, defense_value,
                                                 attacker_unit.has_special_rule(SpecialRuleType.VICIOUS, True))

        if damage > 0:
            extra = ""

            if attacker_unit.has_special_rule(SpecialRuleType.SHATTERING, True):
                target_unit.shatter()
                extra = " (Shattered)"

            GameLogger.combat(f"  → {target_unit} takes {damage:.2f} wounds{extra}.", target_unit.team)

        else:
            GameLogger.combat(f"  → {target_unit} takes no damage", target_unit.team)

        return damage, True

    def melee_attack(self, attacker_unit: "Unit", target_unit: "Unit") -> (int, bool):
        """Calculates the damage from a melee attack.

        Args:
            attacker_unit: The unit performing the attack.
            target_unit: The target unit of the attack.

        Returns:
            tuple: Damage caused by the attack and whether the attack was executed.
        """
        if target_unit.id not in attacker_unit.get_engaged_units():
            GameLogger.error(f"{attacker_unit.name} has not engaged {target_unit.name}", LogCategory.COMBAT)
            return 0, False

        # Calculate distance between units
        distance = Utils.calculate_distance(attacker_unit.position, target_unit.position)

        if distance > 0:
            # Update forward to point at target
            attacker_unit.look_at(attacker_unit, target_unit.position)

        # Get attack and melee values
        attacks = attacker_unit.melee_attacks
        melee = attacker_unit.melee

        # Apply Big Shield special rule
        if target_unit.has_special_rule(SpecialRuleType.BIG_SHIELD):
            # Calculate attack direction
            attack_direction = CombatManager.calculate_attack_direction(attacker_unit, target_unit)
            if attack_direction == AttackDirection.FRONT:
                melee = 6

        # Reduce attacks if devastated
        if attacker_unit.is_devastated:
            attacks //= 2

        # Calculate attack direction
        attack_direction = CombatManager.calculate_attack_direction(attacker_unit, target_unit)

        # Adjust attacks by unit type and attack direction
        any_individual = (
                attacker_unit.has_special_rule(SpecialRuleType.INDIVIDUAL) or
                target_unit.has_special_rule(SpecialRuleType.INDIVIDUAL)
        )
        if target_unit.unit_type == UnitType.WAR_ENGINE:
            attacks *= 3
        elif attack_direction == AttackDirection.REAR and not any_individual:
            attacks *= 3
        elif attack_direction == AttackDirection.FLANK and not any_individual:
            attacks *= 2

        # Modifiers
        hit_modifier = 0

        # Phalanx
        if (attack_direction == AttackDirection.FRONT and
                target_unit.has_special_rule(SpecialRuleType.PHALANX) and
                (attacker_unit.unit_type in [UnitType.CAVALRY, UnitType.LARGE_CAVALRY] or
                 attacker_unit.has_special_rule(SpecialRuleType.FLY))):
            hit_modifier += 1

        # Ensnare
        if target_unit.has_special_rule(SpecialRuleType.ENSNARE):
            hit_modifier += 1

        # Charge Hindered
        if attacker_unit.is_hindered:
            hit_modifier += 1

        # Adjust extreme values
        if melee + hit_modifier >= 6:
            melee = 6
            attacks //= 2
            hit_modifier = 0

        # Adjustment for Duelist special rule
        if (attacker_unit.has_special_rule(SpecialRuleType.DUELIST) and
                target_unit.has_special_rule(SpecialRuleType.INDIVIDUAL)):
            attacks *= 2

        # Log attack start and initial details
        GameLogger.combat(f"{attacker_unit} attacks {target_unit} from the {attack_direction.name}", attacker_unit.team)

        to_hit_value = melee + hit_modifier

        # If to_hit > 6, reduce attacks by half and fix to_hit at 6
        if to_hit_value > 6:
            to_hit_value = 6
            attacks //= 2

        GameLogger.debug(
            f"  • Attacks: {attacks}, Skill: {melee}{'+' + str(hit_modifier) if hit_modifier else ''}, To Hit: {to_hit_value}+",
            LogCategory.COMBAT)

        # Calculate hits
        hits = self.calculate_hits(attacks, to_hit_value,
                                             attacker_unit.has_special_rule(SpecialRuleType.ELITE))
        GameLogger.debug(f"  • Hits obtained: {hits}", LogCategory.COMBAT)

        # Apply BLAST rule
        blast_hits = self.calculate_blast_hits(attacker_unit, hits, True)
        if blast_hits > 0:
            GameLogger.debug(f"  • Total hits with blast: {blast_hits}", LogCategory.COMBAT)
            hits = blast_hits

        # Damage modifiers
        damage_modifier = attacker_unit.get_special_rule_value(SpecialRuleType.CRUSHING_STRENGTH)

        # Thunderous Charge
        if (attacker_unit.has_special_rule(SpecialRuleType.THUNDEROUS_CHARGE) and
                not attacker_unit.is_disordered and
                (attack_direction != AttackDirection.FRONT or
                 not target_unit.has_special_rule(SpecialRuleType.PHALANX))):
            damage_modifier += attacker_unit.get_special_rule_value(SpecialRuleType.THUNDEROUS_CHARGE)

            if attacker_unit.is_hindered:
                damage_modifier -= 1

        # Calculate damage
        defense_value = target_unit.defense - damage_modifier
        GameLogger.debug(
            f"  • Target defense: {target_unit.defense}{' -' + str(damage_modifier) if damage_modifier else ''} = {defense_value}+",
            LogCategory.COMBAT)

        damage = self.calculate_damage(hits, defense_value,
                                                 attacker_unit.has_special_rule(SpecialRuleType.VICIOUS))

        # If damage is dealt, update target state
        if damage > 0:
            target_unit.disorder()  # Mark as disordered

            GameLogger.combat(f"  → {target_unit} takes {damage:.2f} wounds (Disordered).", target_unit.team)
        else:
            GameLogger.combat(f"  → {target_unit} takes no damage", target_unit.team)

        # If unit has Lifeleech, drain health points
        if damage > 0 and attacker_unit.has_special_rule(SpecialRuleType.LIFELEECH):
            lifeleech_value = attacker_unit.get_special_rule_value(SpecialRuleType.LIFELEECH)
            max_amount = min(lifeleech_value, damage)
            effective_heal = attacker_unit.heal_damage(max_amount)
            GameLogger.combat(f"  → {attacker_unit} drains {effective_heal:.2f} wounds.", attacker_unit.team)

        return damage, True

    def calculate_blast_hits(self, attacker_unit, hits, is_ranged: bool = False) -> int:
        """Calculates additional hits from the BLAST rule.

        Args:
            attacker_unit: The attacker's unit.
            hits: Number of initial hits achieved.
            is_ranged: Whether this is a ranged attack.

        Returns:
            int: Number of additional hits generated by BLAST.
        """
        if not attacker_unit.has_special_rule(SpecialRuleType.BLAST, is_ranged):
            return 0

        extra_hits = 0
        for hit in range(hits):
            extra_hits += attacker_unit.get_special_rule_value(SpecialRuleType.BLAST, True)
        return extra_hits

    def calculate_hits(self, attacks: int, to_hit: int, is_elite: bool) -> int:
        """Calculates the number of successful hits based on the attacks made.
        
        Args:
            attacks: Total number of attacks to make.
            to_hit: Minimum value needed on the die to hit (4+ means you need a 4, 5, or 6).
            is_elite: Whether the unit has the Elite rule, which allows rerolling 1s.
            
        Returns:
            int: Total number of successful hits.
        """
        dice_roller = DiceRoller.get_instance()
        hits = 0

        # Detailed log for each roll
        rolls_log = []

        for i in range(attacks):
            roll = dice_roller.roll(1, 6)
            roll_result = ""

            if roll >= to_hit:
                hits += 1
                roll_result = f"{roll}✓"
            elif is_elite and roll == 1:
                # Elite allows rerolling 1s
                roll_result = f"{roll}→"
                reroll = dice_roller.roll(1, 6)
                if reroll >= to_hit:
                    hits += 1
                    roll_result += f"{reroll}✓"
                else:
                    roll_result += f"{reroll}✗"
            else:
                roll_result = f"{roll}✗"

            rolls_log.append(roll_result)

        # Only show detailed logs if there are rolls
        if attacks > 0:
            roll_details = ", ".join(rolls_log)
            GameLogger.debug(f"    Rolls: {roll_details}", LogCategory.COMBAT)

        return hits

    def calculate_damage(self, hits: int, defense: int, is_vicious: bool) -> int:
        """Calculates the final damage based on successful hits and target defense.
        
        Args:
            hits: Number of successful hits that can potentially cause damage.
            defense: Target's defense value (possibly modified by abilities like Crushing Strength or Piercing).
                     Represents the minimum value needed on the die to cause damage.
            is_vicious: Whether the unit has the Vicious rule, which allows rerolling 1s for damage.
            
        Returns:
            int: Total amount of damage caused.
        """
        dice_roller = DiceRoller.get_instance()
        damage = 0

        # Detailed log for each roll
        rolls_log = []

        for i in range(hits):
            roll = dice_roller.roll(1, 6)
            roll_result = ""

            if roll == 1:
                if is_vicious:
                    # Vicious allows rerolling 1s for damage
                    roll_result = f"{roll}→"
                    reroll = dice_roller.roll(1, 6)
                    if reroll >= defense:
                        damage += 1
                        roll_result += f"{reroll}✓"
                    else:
                        roll_result += f"{reroll}✗"
                else:
                    roll_result = f"{roll}✗"
            elif roll >= defense:
                damage += 1
                roll_result = f"{roll}✓"
            else:
                roll_result = f"{roll}✗"

            rolls_log.append(roll_result)

        # Only show detailed logs if there are rolls
        if hits > 0:
            roll_details = ", ".join(rolls_log)
            GameLogger.debug(f"    Damage rolls: {roll_details}", LogCategory.COMBAT)

        return damage

    @staticmethod
    def calculate_attack_direction(attacker: "Unit", target: "Unit") -> AttackDirection:
        """
        Calculates the attack direction between an attacker and a target based on their positions and directions.

        Args:
            attacker: Attacking unit (contains position and normalized forward).
            target: Target unit (contains position and normalized forward).
            
        Returns:
            AttackDirection: Direction of attack (Front, Rear, Flank).
        """
        if target.position == attacker.position:
            return AttackDirection.FRONT

        # Direction vector from attacker to target
        direction_to_target = np.array(target.position) - np.array(attacker.position)

        # Avoid division by zero if units are in the same position
        direction_norm = np.linalg.norm(direction_to_target)
        if direction_norm == 0:
            return AttackDirection.FRONT

        direction_to_target = direction_to_target / direction_norm  # Normalize

        # Check if target's forward vector is valid
        target_forward = np.array(target.forward)
        target_forward_norm = np.linalg.norm(target_forward)
        if target_forward_norm == 0:
            # If forward is not initialized, assume it's looking at the attacker
            # This is a temporary solution for tests
            target_forward = -direction_to_target
        else:
            # Normalize the forward vector
            target_forward = target_forward / target_forward_norm

        # Dot product between direction to target and target's forward
        # This tells us if the attacker is in front, behind, or beside the target
        attack_angle = np.dot(direction_to_target, target_forward)

        # Determine attack direction using 90-degree quadrants centered on the
        # target's facing. The boundary is at +-45 degrees, i.e. cos(45) = sqrt(0.5).
        # Using +-0.5 (cos(60)) would yield 120-degree front/rear arcs and 60-degree
        # flanks instead of the four equal 90-degree quadrants.
        #   cosine < -cos(45): attacker is in front (frontal attack)
        #   cosine >  cos(45): attacker is behind (rear attack)
        #   otherwise:         attacker is beside (flank attack)
        quadrant_threshold = np.sqrt(0.5)  # cos(45 degrees) ~= 0.7071
        if attack_angle < -quadrant_threshold:
            return AttackDirection.FRONT
        elif attack_angle > quadrant_threshold:
            return AttackDirection.REAR
        else:
            return AttackDirection.FLANK

    @staticmethod
    def has_line_of_sight(unit_position: tuple[float, float], target_position: tuple[float, float], board,
                          max_distance: float, calculated_distance: float = None) -> tuple[bool, float]:
        """
        Checks if a unit has line of sight to another unit.
        
        Args:
            unit_position: "Unit" trying to see.
            target_position: Target unit to be seen.
            board: Game board to calculate path.
            max_distance: Maximum vision distance.
            calculated_distance: Pre-calculated distance (optional)
            
        Returns:
            tuple: (has_line_of_sight, distance) - A boolean indicating if there is line of sight
                  and the distance between units.
        """
        # Calculate distance
        if calculated_distance is not None:
            distance = calculated_distance
        else:
            distance = Utils.calculate_distance(unit_position, target_position)

        # Check if within range, with tolerance
        if distance <= max_distance + Constants.FLOAT_COMPARISON_EPSILON:
            # Check line of sight (no obstacles in the way)
            path = board.calculate_path(unit_position, target_position)
            if not board.contains_blocking_terrain(path):
                return True, distance

        return False, distance

    @staticmethod
    def unit_can_shoot_to(unit: "Unit", enemy: "Unit") -> bool:
        """
        Checks if a unit can shoot at another based on warbringers rules.

        TODO: Improve this check if necessary, there are other checks for range and line of sight
        
        Args:
            unit: "Unit" trying to shoot.
            enemy: Target unit to shoot at.
            
        Returns:
            bool: True if the unit can shoot at the target unit, False otherwise.
        """
        # Cannot shoot at engaged units
        return not enemy.is_engaged

    def apply_regeneration(self, unit: "Unit", value: int):
        """Applies regeneration to a unit based on its damage taken.
        
        Args:
            unit: The unit to regenerate.
            value: The minimum value needed on a d6 to regenerate 1 point of damage.
        """
        dice_roller = DiceRoller.get_instance()
        regenerated_damage = 0

        # Standard Combat Manager works with ints
        for i in range(int(unit.damage_taken)):
            roll = dice_roller.roll(1, 6)
            GameLogger.debug(f"  - {unit.name} attempts to regenerate with +{value}: {roll}", LogCategory.COMBAT)
            if roll >= value:
                regenerated_damage += 1

        if regenerated_damage > 0:
            unit.heal_damage(regenerated_damage)
            GameLogger.result(f"  - {unit.name} regenerates {regenerated_damage} damage points", unit.team)



