import math
from typing import override

from warbringers.combat.combat_manager import CombatManager
from warbringers.core.models import SpecialRuleType, NerveResult
from warbringers.utils.game_logger import GameLogger, LogCategory


class DeterministicCombatManager(CombatManager):
    """
    Deterministic version of the combat manager that calculates statistical results instead of using random dice rolls.
    This version calculates expected results based on probabilities.
    """

    REROLL_BONUS = 2.5 # Estimated value for 2D6 roll with reroll
    
    # Precalculated probabilities for success in rolls (including rerolls for Elite/Vicious)
    PROBABILITIES = {
        2: 0.9722222222222223,  # Target 2+
        3: 0.7777777777777777,  # Target 3+
        4: 0.5833333333333334,  # Target 4+
        5: 0.38888888888888884, # Target 5+
        6: 0.19444444444444442  # Target 6+
    }

    # Precalculate 2d6 distribution for efficiency
    PROBABILITIES_2D6 = {
        2: 1 / 36, 3: 2 / 36, 4: 3 / 36, 5: 4 / 36, 6: 5 / 36, 7: 6 / 36,
        8: 5 / 36, 9: 4 / 36, 10: 3 / 36, 11: 2 / 36, 12: 1 / 36
    }
    
    @staticmethod
    def calculate_hit_probability(to_hit: int) -> float:
        """
        Calculates the probability of success for a die roll given a "to_hit" value.
        
        Args:
            to_hit: The minimum value needed for success (1-6)
            
        Returns:
            float: Probability of success (0.0-1.0)
        """
        # Ensure value is between 1 and 6
        to_hit = max(1, min(6, to_hit))
        
        # Calculate how many values on a d6 are successes
        success_count = 7 - to_hit
        
        # Divide by the total number of possible results (6)
        return success_count / 6.0
    
    @staticmethod
    def get_average_dice(num_dice: float, to_hit: int) -> float:
        """
        Calculates the expected number of successes when rolling multiple dice.
        
        Args:
            num_dice: Number of dice to roll
            to_hit: Minimum value for success (1-6)
            
        Returns:
            float: Expected number of successes
        """
        hit_probability = DeterministicCombatManager.calculate_hit_probability(to_hit)
        return num_dice * hit_probability

    @override
    def nerve_test(self, unit: "Unit", first_roll=True) -> NerveResult:  # Keeping first_roll for Inspiring internal logic
        """
        Calculates the expected result of a nerve test deterministically based on probabilities.
        
        Args:
            unit: The unit to test
            first_roll: Whether this is the first roll (affects Inspiring ability)
            
        Returns:
            NerveResult: The most probable nerve test result
        """
        GameLogger.debug(f"Deterministic nerve test for {unit.name}", LogCategory.COMBAT)

        # 1. Calculate Modifiers and Effective Thresholds
        roll_modifier = 0
        nerve_modifier = 0
        is_inspired_for_this_test = unit.is_inspired and first_roll  # Inspiration only applies in the first "roll"

        if unit.is_frightened:
            nerve_modifier -= 2
            GameLogger.debug(f"  - Mod Nerve: -2 (Frightened)", LogCategory.COMBAT)
        # NOTE: Shattered now directly affects the result (below)
        # We don't use mod_roll here, we'll apply it when comparing with the target.

        eff_rout_nerve = unit.nerve_rout + nerve_modifier
        eff_wave_nerve = unit.nerve_wave + nerve_modifier
        GameLogger.debug(f"  - Effective Nerve: {eff_wave_nerve}/{eff_rout_nerve}", LogCategory.COMBAT)
        GameLogger.debug(f"  - Damage Taken: {unit.damage_taken:.2f}", LogCategory.COMBAT)

        # 2. Calculate Base Probabilities (Without Inspiring Reroll)
        prob_steady_base = 0.0
        prob_waver_base = 0.0
        prob_rout_base = 0.0

        for roll, prob in self.PROBABILITIES_2D6.items():
            current_mod_roll = roll_modifier  # Reset for each possible roll
            if unit.is_shattered:
                current_mod_roll += 2  # Apply shattered effect to the hypothetical roll

            effective_roll = roll + current_mod_roll
            total_check_value = effective_roll + unit.damage_taken

            result = NerveResult.STEADY  # Assume success by default

            if roll == 2:
                result = NerveResult.STEADY
            elif roll == 12:
                # Double 6 is always at least Wavering
                result = NerveResult.WAVERING
                if total_check_value >= eff_rout_nerve:
                    result = NerveResult.ROUT
            elif total_check_value >= eff_rout_nerve:
                result = NerveResult.ROUT
            elif total_check_value >= eff_wave_nerve:
                result = NerveResult.WAVERING
            # else: remains STEADY

            # Accumulate base probabilities
            if result == NerveResult.STEADY:
                prob_steady_base += prob
            elif result == NerveResult.WAVERING:
                prob_waver_base += prob
            else:  # ROUT
                prob_rout_base += prob

        GameLogger.debug(
            f"  - Base Probabilities: Steady={prob_steady_base:.3f}, Waver={prob_waver_base:.3f}, Rout={prob_rout_base:.3f}",
            LogCategory.COMBAT)
        GameLogger.debug(
            f"  - Expected result with roll==7: 7+{roll_modifier}+{unit.damage_taken:.2f}={(7+roll_modifier+unit.damage_taken):.2f} vs {eff_wave_nerve}/{eff_rout_nerve}",
            LogCategory.COMBAT)

        # 3. Adjust Probabilities for Inspiring (if applicable)
        prob_steady_final = prob_steady_base
        prob_waver_final = prob_waver_base
        prob_rout_final = prob_rout_base

        if is_inspired_for_this_test and prob_rout_base > 0:
            GameLogger.debug(f"  - Applying Inspiring reroll effect (Base Rout Prob: {prob_rout_base:.3f})",
                             LogCategory.COMBAT)
            # If the first roll is Rout (with prob_rout_base), we force a second roll
            # The probabilities of the *result* of that second roll are the P_base we already calculated
            # (because the second roll doesn't benefit from Inspiring).
            # P_final(Rout) = P_base(Rout) * P_base(Rout) # Fail twice
            # P_final(Waver) = P_base(Waver) + P_base(Rout) * P_base(Waver) # Pass Waver 1st OR Fail 1st and Pass Waver 2nd
            # P_final(Steady) = P_base(Steady) + P_base(Rout) * P_base(Steady) # Pass Steady 1st OR Fail 1st and Pass Steady 2nd

            prob_rout_final = prob_rout_base * prob_rout_base
            prob_waver_final = prob_waver_base + (prob_rout_base * prob_waver_base)
            prob_steady_final = prob_steady_base + (prob_rout_base * prob_steady_base)

            GameLogger.debug(
                f"  - Final Probabilities (Inspiring): Steady={prob_steady_final:.3f}, Waver={prob_waver_final:.3f}, Rout={prob_rout_final:.3f}",
                LogCategory.COMBAT)

        # 4. Determine the Most Probable Result
        deterministic_result = NerveResult.STEADY  # Default or tie-breaker

        if prob_waver_final > prob_steady_final and prob_waver_final >= prob_rout_final:
            deterministic_result = NerveResult.WAVERING
        # Prioritize Rout if it's more probable than Steady and at least as probable as Waver
        elif prob_rout_final > prob_steady_final and prob_rout_final >= prob_waver_final:
            deterministic_result = NerveResult.ROUT
        # If Waver and Rout have same prob > Steady, which to choose? Choose Waver (less bad)
        elif prob_waver_final == prob_rout_final and prob_waver_final > prob_steady_final:
            deterministic_result = NerveResult.WAVERING
        # If Steady is most probable (or ties as the best result)
        elif prob_steady_final >= prob_waver_final and prob_steady_final >= prob_rout_final:
            deterministic_result = NerveResult.STEADY
        # Unlikely case of three-way tie or tie-break logic not explicitly covered before
        # (The logic above should cover all cases, but just in case)
        # Re-evaluate the tie-break: Maybe the most probable, and in a tie, the worst?
        # Or the most probable, and in a tie, the best? Let's use "the best result in case of a tie".
        else:
            probs = {
                NerveResult.STEADY: prob_steady_final,
                NerveResult.WAVERING: prob_waver_final,
                NerveResult.ROUT: prob_rout_final
            }
            max_prob = max(probs.values())
            most_probable_results = [res for res, prob in probs.items() if math.isclose(prob, max_prob)]
            # Tie break: Steady > Wavering > Rout
            if NerveResult.STEADY in most_probable_results:
                deterministic_result = NerveResult.STEADY
            elif NerveResult.WAVERING in most_probable_results:
                deterministic_result = NerveResult.WAVERING
            else:
                deterministic_result = NerveResult.ROUT

        GameLogger.result(f"  • Determined Result: {deterministic_result.name}.", unit.team)

        # 5. Apply Secondary Effects of the Determined Result
        if deterministic_result == NerveResult.WAVERING:
            unit.set_wavering(True)
        elif deterministic_result == NerveResult.STEADY:
            # Apply Iron Resolve if applicable
            if unit.has_special_rule(SpecialRuleType.IRON_RESOLVE) and unit.damage_taken > 0:
                effective_heal = unit.heal_damage(1)
                GameLogger.combat(f"  → {unit} (Iron Resolve) recovers {effective_heal:.2f} wounds.", unit.team)

        return deterministic_result

    @override
    def calculate_blast_hits(self, attacker_unit: "Unit", hits: int, is_ranged: bool = False) -> float:
        """Calculates additional hits from the BLAST rule deterministically.
        
        Args:
            attacker_unit: The attacking unit's stat block.
            hits: Number of initial hits achieved.
            is_ranged: Whether this is a ranged attack.
            
        Returns:
            float: Number of additional hits generated by BLAST.
        """
        value = 0

        if attacker_unit.has_special_rule(SpecialRuleType.BLAST, is_ranged):
            blast_value = attacker_unit.get_special_rule_expected_value(SpecialRuleType.BLAST, attacker_unit.ranged_config.special_rules)
            value = hits * blast_value

        return value
    
    @override
    def calculate_hits(self, attacks: int, to_hit: int, is_elite: bool) -> float:
        """Calculates the expected number of successful hits.
        
        Args:
            attacks: Total number of attacks to make.
            to_hit: Minimum value needed on the die to hit.
            is_elite: Whether the unit has the Elite rule.
            
        Returns:
            float: Expected number of successful hits.
        """
        # Limit to_hit value between 2 and 6
        to_hit = max(2, min(6, to_hit))
        
        # If unit has Elite, use precalculated probability that includes rerolling 1s
        if is_elite:
            return attacks * DeterministicCombatManager.PROBABILITIES[to_hit]
        else:
            return DeterministicCombatManager.get_average_dice(attacks, to_hit)
    
    @override
    def calculate_damage(self, hits: int, defense: int, is_vicious: bool) -> float:
        """Calculates the expected damage based on hits and defense.
        
        Args:
            hits: Number of successful hits.
            defense: Defense value (minimum value to cause damage).
            is_vicious: Whether the unit has the Vicious rule.
            
        Returns:
            float: Expected amount of damage.
        """
        # Limit defense value between 2 and 6
        defense = max(2, min(6, defense))
        
        # If unit has Vicious, use precalculated probability that includes rerolling 1s
        if is_vicious:
            return hits * DeterministicCombatManager.PROBABILITIES[defense]
        else:
            return DeterministicCombatManager.get_average_dice(hits, defense)

    @override
    def apply_regeneration(self, unit: "Unit", value: int):
        """Applies regeneration to a unit based on damage taken, using deterministic calculation.
        
        Args:
            unit: The unit to regenerate.
            value: The minimum value needed on a d6 to regenerate 1 point of damage.
        """
        regenerated_damage = unit.damage_taken * (7 - value) / 6.0
        unit.heal_damage(regenerated_damage)
        if regenerated_damage > 0:
            GameLogger.result(f"  - {unit.name} regenerates {regenerated_damage:.2f} damage points", unit.team)
