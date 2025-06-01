from dataclasses import dataclass
from typing import List, override

from warbringers.agents.EvaluationStrategies.EvaluationStrategy import EvaluationStrategy, EvaluationStrategyConfig
from warbringers.combat.combat_manager import CombatManager
from warbringers.core.game_state import GameState
from warbringers.core.models import SpecialRuleType, AttackDirection, UnitType
from warbringers.core.unit import Unit
from warbringers.utils.game_logger import LogCategory, GameLogger
from warbringers.utils.utils import Utils


@dataclass
class TacticalEvaluationConfig(EvaluationStrategyConfig):
    """
    Configuration for tactical evaluation strategy.
    
    Attributes:
        tactical_score_weight: Global weight of the tactical component in the final score
        
        charge_threat_base_multiplier: Base multiplier for charge threat
        charge_threat_flank_multiplier: Additional multiplier for flank charges
        charge_threat_rear_multiplier: Additional multiplier for rear charges
        charge_threat_phalanx_reduction: Reduction factor against phalanx units
        
        charge_danger_base_multiplier: Base multiplier for charge danger
        charge_danger_flank_multiplier: Additional multiplier for flank charges (danger)
        charge_danger_rear_multiplier: Additional multiplier for rear charges (danger)
        charge_danger_phalanx_reduction: Reduction factor for phalanx units against charges
        
        shoot_threat_base_multiplier: Base multiplier for shooting threat
        shoot_target_cover_reduction: Reduction factor for targets in cover
        
        assessing_unit_cover_bonus: Bonus for units in cover
        target_wavering_bonus: Bonus against wavering targets
        target_damage_factor: Weight factor for (damage/nerve_wave)
        
        assessing_inspired_multiplier: Multiplier for inspired units
        assessing_frightened_multiplier: Multiplier for frightened units
        assessing_wavering_multiplier: Multiplier for wavering units
        
        proximity_penalty_radius_factor: Factor to multiply by speed
        proximity_penalty_value: Penalty value for proximity
    """
    # Global weight of the tactical component in the final score
    tactical_score_weight: float = 1.0

    # Charge
    charge_threat_base_multiplier: float = 1.5
    charge_threat_flank_multiplier: float = 1.5
    charge_threat_rear_multiplier: float = 2.0
    charge_threat_phalanx_reduction: float = 0.5

    charge_danger_base_multiplier: float = 1.5
    charge_danger_flank_multiplier: float = 2.0
    charge_danger_rear_multiplier: float = 3.0
    charge_danger_phalanx_reduction: float = 0.5

    # Shooting
    shoot_threat_base_multiplier: float = 1.0
    shoot_target_cover_reduction: float = 0.7

    # Position / Status
    assessing_unit_cover_bonus: float = 0.2
    target_wavering_bonus: float = 0.5
    target_damage_factor: float = 0.3  # Weight of (damage / nerve_wave)

    assessing_inspired_multiplier: float = 1.1
    assessing_frightened_multiplier: float = 0.8
    assessing_wavering_multiplier: float = 0.5

    proximity_penalty_radius_factor: float = 1.0  # Factor to multiply by speed
    proximity_penalty_value: float = 0.5


class TacticalAdvantageEvaluationStrategy(EvaluationStrategy):
    """
    Evaluation strategy that focuses on tactical advantage assessment.
    
    Evaluates warbringers states based on tactical positioning, threats, and unit status
    in addition to basic material advantage.
    """

    # Now self.config is of type TacticalEvaluationConfig
    config: TacticalEvaluationConfig

    def __init__(self, config: TacticalEvaluationConfig = TacticalEvaluationConfig()):
        """
        Initialize the tactical advantage evaluation strategy.
        
        Args:
            config: Configuration parameters for tactical evaluation
        """
        super().__init__(config)

    @override
    def evaluate(self, game_state: GameState, team_id: int) -> float:
        """
        Evaluates the warbringers state considering:
        1. Terminal conditions (victory/defeat)
        2. Material advantage (score for eliminations and partial damage)
        3. Tactical advantage (positioning, threats, cover, flanking)
        
        Args:
            game_state: Current warbringers state
            team_id: ID of the team from whose perspective to evaluate
            
        Returns:
            A float score representing the evaluation of the state
        """
        opponent_team_id = game_state.current_player.team if game_state.other_player.team == team_id else game_state.other_player.team
        friendly_units, enemy_units = game_state.get_active_opponent_units(team_id)

        player_score = game_state.get_score(team_id)
        enemy_score = game_state.get_score(opponent_team_id)

        # 1. Terminal Conditions
        if not enemy_units:
            return 10000.0 + player_score  # Add score just in case
        if not friendly_units:
            return -10000.0 - enemy_score  # Add negative score

        # 2. Advantage
        player_score_partial = 0.0
        enemy_score_partial = 0.0

        # Partial score for damage
        for enemy_unit in enemy_units:
            partial_damage = (enemy_unit.points / max(1,
                                                     enemy_unit.nerve_rout)) * enemy_unit.damage_taken * self.config.partial_score_weight
            player_score_partial += partial_damage

        for friend_unit in friendly_units:
            partial_damage = (friend_unit.points / max(1,
                                                      friend_unit.nerve_rout)) * friend_unit.damage_taken * self.config.partial_score_weight
            enemy_score_partial += partial_damage

        material_advantage = (player_score + player_score_partial) - (enemy_score + enemy_score_partial)
        GameLogger.debug(
            f"  - Material Advantage: {material_advantage:.2f} (P: {player_score + player_score_partial:.2f} vs E: {enemy_score + enemy_score_partial:.2f})",
            LogCategory.SCORE)

        # 3. Tactical Advantage
        tactical_score = self._calculate_tactical_advantage(game_state, friendly_units, enemy_units)
        GameLogger.debug(f"  - Tactical Advantage: {tactical_score:.2f}", LogCategory.SCORE)

        # 4. Final Combination (using tactical_score_weight from configuration)
        final_score = material_advantage + tactical_score * self.config.tactical_score_weight

        GameLogger.debug(f"  - Final Score: {final_score:.2f}", LogCategory.SCORE)
        return final_score

    def _calculate_tactical_advantage(self, game_state: GameState, friendly_units: List[Unit],
                                      enemy_units: List[Unit]) -> float:
        """
        Calculates tactical advantage based on relative positioning,
        threats, cover, and other factors.
        
        Args:
            game_state: Current warbringers state
            friendly_units: List of friendly units
            enemy_units: List of enemy units
            
        Returns:
            A float score representing the tactical advantage
        """
        own_tactical_value = 0.0
        enemy_tactical_value = 0.0

        # Evaluate tactical value of each friendly unit against enemy units
        for friendly_unit in friendly_units:
            if friendly_unit.is_engaged: continue  # We could add value for advantageous engagement
            for enemy_unit in enemy_units:
                own_tactical_value += self._assess_unit_vs_unit_tactics(friendly_unit, enemy_unit, game_state,
                                                                        is_friendly_pov=True)

        # Evaluate tactical value of each enemy unit against friendly units (danger)
        for enemy_unit in enemy_units:
            if enemy_unit.is_engaged: continue
            for friendly_unit in friendly_units:
                # Use the same function but invert the POV to calculate danger
                enemy_tactical_value += self._assess_unit_vs_unit_tactics(enemy_unit, friendly_unit, game_state,
                                                                          is_friendly_pov=False)

        # Weight threat vs danger
        tactical_advantage = own_tactical_value * self.config.threat_weight - enemy_tactical_value * self.config.danger_weight

        return tactical_advantage

    def _assess_unit_vs_unit_tactics(self, assessing_unit: Unit, target_unit: Unit, game_state: GameState,
                                     is_friendly_pov: bool) -> float:
        """
        Evaluates the tactical value of assessing_unit's position relative to target_unit.
        If is_friendly_pov is True, evaluates the 'threat' of assessing (friendly) over target (enemy).
        If is_friendly_pov is False, evaluates the 'danger' of assessing (enemy) over target (friendly).
        
        Args:
            assessing_unit: The unit being assessed
            target_unit: The target unit to assess against
            game_state: Current warbringers state
            is_friendly_pov: Whether we're evaluating from friendly perspective
            
        Returns:
            A float score representing the tactical value
        """
        value = 0.0
        distance = Utils.calculate_distance(assessing_unit.position, target_unit.position)
        # IMPORTANT: base_points_factor is based on the unit that 'acts' or 'projects' value/danger
        base_points_factor = assessing_unit.points / max(1, self.config.cost_divisor)

        # Penalty/Bonus for Intrinsic Proximity (can be adjusted/removed)
        # Penalize friendly Ranged units for being close to enemies
        proximity_penalty_radius = assessing_unit.speed * self.config.proximity_penalty_radius_factor
        if is_friendly_pov and assessing_unit.has_ranged_attack and not assessing_unit.melee_attacks > 0 and distance < proximity_penalty_radius:
            value -= base_points_factor * self.config.proximity_penalty_value  # Penalty for being too close as a pure ranged unit

        # 1. Direct Charge Threat/Danger (Potential)
        charge_distance = assessing_unit.speed * 2
        can_potentially_charge = assessing_unit.melee_attacks > 0 and distance <= charge_distance  # + Constants.FLOAT_COMPARISON_EPSILON
        if can_potentially_charge:
            # Use the same function to calculate direction if 'assessing' would charge 'target'
            attack_direction = CombatManager.calculate_attack_direction(assessing_unit, target_unit)

            # 1.a) Evaluate THREAT (Friendly POV: assessing=friendly, target=enemy)
            if is_friendly_pov:
                charge_threat_value = base_points_factor * self.config.charge_threat_base_multiplier  # Potential charge has high value
                if attack_direction == AttackDirection.FLANK:
                    charge_threat_value *= self.config.charge_threat_flank_multiplier
                elif attack_direction == AttackDirection.REAR:
                    charge_threat_value *= self.config.charge_threat_rear_multiplier
                # Reduction if target has Phalanx and we attack from the front
                if attack_direction == AttackDirection.FRONT and target_unit.has_special_rule(
                        SpecialRuleType.PHALANX) and assessing_unit.unit_type in [UnitType.CAVALRY,
                                                                                  UnitType.LARGE_CAVALRY]:
                    charge_threat_value *= self.config.charge_threat_phalanx_reduction
                value += charge_threat_value
                GameLogger.debug(
                    f"  - THREAT: {assessing_unit.name} potential charge ({attack_direction.name}) on {target_unit.name} (Value: {charge_threat_value:.2f})",
                    LogCategory.SCORE)

            # 1.b) Evaluate DANGER (Enemy POV: assessing=enemy, target=friendly)
            #    This is where we evaluate the VULNERABILITY of our unit!!
            else:
                # Calculate base danger value for potential charge
                charge_danger_value = base_points_factor * self.config.charge_danger_base_multiplier  # Base danger for potential charge

                if attack_direction == AttackDirection.FLANK:
                    charge_danger_value *= self.config.charge_danger_flank_multiplier
                    GameLogger.debug(
                        f"  - DANGER: {target_unit.name} vulnerable to FLANK charge from {assessing_unit.name} (Multiplier: {self.config.charge_danger_flank_multiplier})",
                        LogCategory.SCORE)
                elif attack_direction == AttackDirection.REAR:
                    charge_danger_value *= self.config.charge_danger_rear_multiplier
                    GameLogger.debug(
                        f"  - DANGER: {target_unit.name} vulnerable to REAR charge from {assessing_unit.name} (Multiplier: {self.config.charge_danger_rear_multiplier})",
                        LogCategory.SCORE)
                # Danger reduction if *our* unit (target) has Phalanx and charge is frontal
                elif attack_direction == AttackDirection.FRONT and target_unit.has_special_rule(
                        SpecialRuleType.PHALANX) and assessing_unit.unit_type in [UnitType.CAVALRY,
                                                                                  UnitType.LARGE_CAVALRY]:
                    charge_danger_value *= self.config.charge_danger_phalanx_reduction  # Phalanx reduces danger from frontal cavalry charge
                    GameLogger.debug(
                        f"  - DANGER REDUCTION: {target_unit.name} Phalanx vs {assessing_unit.name} charge",
                        LogCategory.SCORE)

                value += charge_danger_value
                GameLogger.debug(
                    f"  - DANGER: {assessing_unit.name} potential charge on {target_unit.name} (Danger Value: {charge_danger_value:.2f})",
                    LogCategory.SCORE)

            # 2. Shooting Threat/Danger
            if assessing_unit.has_ranged_attack and assessing_unit.can_shoot():
                ranged_config = assessing_unit.ranged_config
                if ranged_config:
                    has_los, _ = CombatManager.has_line_of_sight(
                        assessing_unit.position, target_unit.position, game_state.board, ranged_config.range
                    )
                    if has_los:  # Has LoS, is in range AND CAN shoot based on movement
                        shoot_value = base_points_factor * self.config.shoot_threat_base_multiplier  # Base value for being able to shoot

                        # Adjustment for target cover
                        target_has_cover = target_unit.has_cover
                        if target_has_cover:
                            shoot_value *= self.config.shoot_target_cover_reduction  # Shooting at cover is less effective/dangerous

                        # Specific log for POV
                        if is_friendly_pov:
                            GameLogger.debug(
                                f"  - THREAT (Ranged): {assessing_unit.name} CAN shoot {target_unit.name} (Value: {shoot_value:.2f}, TargetCover: {target_has_cover})",
                                LogCategory.SCORE)
                        else:
                            GameLogger.debug(
                                f"  - DANGER (Ranged): {assessing_unit.name} CAN shoot {target_unit.name} (Value: {shoot_value:.2f}, TargetCover: {target_has_cover})",
                                LogCategory.SCORE)


            # Add log if CANNOT shoot due to movement/status
            elif assessing_unit.has_ranged_attack and not assessing_unit.can_shoot():
                movement_restriction = ""
                if assessing_unit.has_marched:
                    movement_restriction = "marched"
                elif assessing_unit.has_moved and assessing_unit.has_special_rule(SpecialRuleType.RELOAD, True):
                    movement_restriction = "moved+reload"
                elif assessing_unit.is_engaged:
                    movement_restriction = "engaged"
                elif assessing_unit.is_disordered:
                    movement_restriction = "disordered"

                if is_friendly_pov:
                    GameLogger.debug(
                        f"  - THREAT (Ranged): {assessing_unit.name} CANNOT shoot {target_unit.name} (Reason: {movement_restriction})",
                        LogCategory.SCORE)
                else:
                    GameLogger.debug(
                        f"  - DANGER (Ranged): {assessing_unit.name} CANNOT shoot {target_unit.name} (Reason: {movement_restriction})",
                        LogCategory.SCORE)

        # 3. Additional Bonuses/Penalties for Status/Position
        # Cover for the unit being evaluated ('assessing_unit')
        assessing_unit_has_cover = assessing_unit.has_cover
        if assessing_unit_has_cover:
            if is_friendly_pov:
                value += base_points_factor * self.config.assessing_unit_cover_bonus  # Friend in cover is safer
                GameLogger.debug(f"  - BONUS: {assessing_unit.name} in cover (Value: +{base_points_factor * self.config.assessing_unit_cover_bonus:.2f})",
                                 LogCategory.SCORE)

        # Status of the target
        if target_unit.is_wavering:
            # Attacking a Wavering unit is good (threat) / Dangerous if our unit is Wavering (danger)
            status_modifier = base_points_factor * self.config.target_wavering_bonus
            value += status_modifier if is_friendly_pov else -status_modifier  # Increases threat, reduces relative 'danger'? Or increases danger? -> Increases danger/threat
            value += status_modifier
            GameLogger.debug(f"  - STATUS TARGET: {target_unit.name} Wavering (Modifier: {status_modifier:.2f})",
                             LogCategory.SCORE)

        damage_modifier = base_points_factor * (
                    target_unit.damage_taken / max(1, target_unit.nerve_wave)) * self.config.target_damage_factor  # Bonus for damage to target
        value += damage_modifier
        if damage_modifier > 0: GameLogger.debug(
            f"  - STATUS TARGET: {target_unit.name} Damaged (Modifier: +{damage_modifier:.2f})", LogCategory.SCORE)

        # Status of the unit being evaluated ('assessing_unit')
        if assessing_unit.is_inspired:
            value *= self.config.assessing_inspired_multiplier  # Inspired is slightly better/more dangerous
            GameLogger.debug(f"  - STATUS ASSESSING: {assessing_unit.name} Inspired (Multiplier: {self.config.assessing_inspired_multiplier})",
                             LogCategory.SCORE)
        if assessing_unit.is_frightened:
            value *= self.config.assessing_frightened_multiplier  # Frightened is worse/less dangerous
            GameLogger.debug(f"  - STATUS ASSESSING: {assessing_unit.name} Frightened (Multiplier: {self.config.assessing_frightened_multiplier})",
                             LogCategory.SCORE)

        # Manage wavering for assessing_unit
        if assessing_unit.is_wavering:
            value *= self.config.assessing_wavering_multiplier  # Wavering unit projects much less threat/danger
            GameLogger.debug(f"  - STATUS ASSESSING: {assessing_unit.name} Wavering (Multiplier: {self.config.assessing_wavering_multiplier})",
                             LogCategory.SCORE)

        return value

