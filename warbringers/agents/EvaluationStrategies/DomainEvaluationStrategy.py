from typing import override

import numpy as np

from warbringers.agents.EvaluationStrategies.EvaluationStrategy import EvaluationStrategy
from warbringers.core.board import Board
from warbringers.core.game_state import GameState
from warbringers.core.unit import Unit
from warbringers.utils.game_logger import GameLogger, LogCategory


class DomainEvaluationStrategy(EvaluationStrategy):
    """
    Evaluation strategy that focuses on domain control and threat assessment for faster evaluations.
    
    Evaluates warbringers states based on both unit eliminations/damage and spatial
    domain control considering unit capabilities and positions.
    """

    @override
    def evaluate(self, game_state: GameState, team_id: int) -> float:
        """
        Evaluates the warbringers state considering:
        1. Base score (eliminated units and damage caused)
        2. Domain control (threat based on proximity and attack capability)
        
        Args:
            game_state: Current warbringers state
            team_id: ID of the team from whose perspective to evaluate
            
        Returns:
            A float score representing the evaluation of the state
        """
        # Get friendly and enemy units
        friendly_units, enemy_units = game_state.get_active_opponent_units(team_id)

        # Base cases: victory or defeat
        if not enemy_units:
            return 10000.0  # Victory
        if not friendly_units:
            return -10000.0  # Defeat

        # Get real accumulated scores from eliminated units
        opponent_team_id = game_state.current_player.team if game_state.other_player.team == team_id else game_state.other_player.team
        player_score = game_state.get_score(team_id)
        enemy_score = game_state.get_score(opponent_team_id)

        # Adjust score for damage caused and received (partial scoring)
        for enemy_unit in enemy_units:
            partial_damage = (
                    enemy_unit.points / enemy_unit.nerve_rout) * enemy_unit.damage_taken * self.config.partial_score_weight
            player_score += partial_damage

        for friend_unit in friendly_units:
            partial_damage = (
                    friend_unit.points / friend_unit.nerve_rout) * friend_unit.damage_taken * self.config.partial_score_weight
            enemy_score += partial_damage

        # Base state score
        state_score = player_score - enemy_score

        GameLogger.debug(f"  - PlayerScore: {player_score} - EnemyScore: {enemy_score} - StateScore: {state_score}",
                         LogCategory.SCORE)

        # Calculate domain using logarithmic function
        own_domain_modifier = 0
        enemy_domain_modifier = 0

        # Calculate domains for both sides
        for friendly_unit in friendly_units:
            if not friendly_unit.is_engaged:
                for enemy_unit in enemy_units:
                    own_domain_modifier += self._calculate_domain_score(friendly_unit, enemy_unit)

        for enemy_unit in enemy_units:
            if not enemy_unit.is_engaged:
                for friendly_unit in friendly_units:
                    enemy_domain_modifier += self._calculate_domain_score(enemy_unit, friendly_unit)

        GameLogger.debug(f"  - Total allied domain: {own_domain_modifier}", LogCategory.SCORE)

        # Calculate final domain modifier
        domain_modifier = (
                own_domain_modifier * self.config.threat_weight - enemy_domain_modifier * self.config.danger_weight) * self.config.domain_weight

        GameLogger.debug(
            f"  - Total own domain: {own_domain_modifier * self.config.threat_weight} (Threat Multiplier): {self.config.threat_weight}",
            LogCategory.SCORE)
        GameLogger.debug(
            f"  - Total enemy domain: {enemy_domain_modifier * self.config.danger_weight} (Danger Multiplier): {self.config.danger_weight}",
            LogCategory.SCORE)
        GameLogger.debug(f"  - Total domain modifier: {domain_modifier}", LogCategory.SCORE)
        GameLogger.debug(f"  - Total score: {state_score} + {domain_modifier} = {state_score + domain_modifier}",
                         LogCategory.SCORE)

        return state_score + domain_modifier

    def _calculate_domain_score(self, unit: Unit, target: Unit):
        """
        Calculates the domain control of a unit over a target.
        
        Args:
            unit: The unit exerting domain control
            target: The target unit being dominated
            
        Returns:
            A float score representing the domain control level
        """
        if unit.is_engaged:
            return 0

        # Calculate distance
        dx = target.position[0] - unit.position[0]
        dy = target.position[1] - unit.position[1]
        distance = (dx ** 2 + dy ** 2) ** 0.5

        # Variables needed for calculation
        base_points = unit.points / self.config.cost_divisor
        ranged_config = unit.ranged_config

        # Calculate domain using logarithmic function
        if ranged_config and unit.can_shoot():
            if distance <= ranged_config.range:
                GameLogger.debug(
                    f"  - Within range, maximum domain: {base_points}. {unit.name} {Board.normalize_position(unit.position)} vs {target.name} {Board.normalize_position(target.position)}",
                    LogCategory.SCORE)
                return base_points
            else:
                calculated_points = base_points * (1 / (1 + np.log2(distance - ranged_config.range + 1)))
                GameLogger.debug(
                    f"  - Outside range, logarithmic domain: {calculated_points}. {unit.name} {Board.normalize_position(unit.position)} vs {target.name} {Board.normalize_position(target.position)}",
                    LogCategory.SCORE)
                return calculated_points
        else:
            calculated_points = base_points * (1 / (1 + np.log2(distance + 1)))
            GameLogger.debug(
                f"  - Melee unit, logarithmic melee domain: {calculated_points}. {unit.name} {Board.normalize_position(unit.position)} vs {target.name} {Board.normalize_position(target.position)}",
                LogCategory.SCORE)
            return calculated_points
