from abc import ABC, abstractmethod
from dataclasses import dataclass

from warbringers.core.game_state import GameState


@dataclass
class EvaluationStrategyConfig:
    """
    Configuration parameters for evaluation strategies.
    
    Attributes:
        partial_score_weight: Weight for partial scoring (damaged but not eliminated units)
        cost_divisor: Divisor for unit point costs, higher value means less weight relative to scores
        threat_weight: Weight for own domain influence (threat)
        danger_weight: Weight for enemy domain influence (danger)
        domain_weight: Weight for total domain influence
    """
    # Weight of partial scoring (damaged but not eliminated units)
    partial_score_weight: float = 0.75

    # Influence of unit point costs, higher divisor implies less weight relative to scores
    cost_divisor: int = 20

    # Weight of own domain (threat)
    threat_weight: float = 1

    # Weight of enemy domain (danger)
    danger_weight: float = 0.5

    # Weight of total domain
    domain_weight: float = 0.1


class EvaluationStrategy(ABC):
    """
    Abstract base class for warbringers state evaluation strategies.
    
    Provides a framework for evaluating warbringers states from a specific team's perspective
    using configurable parameters.
    """

    def __init__(self, config: EvaluationStrategyConfig = EvaluationStrategyConfig()):
        """
        Initialize the evaluation strategy with configuration parameters.
        
        Args:
            config: Configuration parameters for the evaluation
        """
        self.config = config

    @abstractmethod
    def evaluate(self, game_state: GameState, team_id: int) -> float:
        """
        Evaluates the warbringers state from the perspective of the specified team.
        
        Args:
            game_state: Current warbringers state
            team_id: ID of the team from whose perspective to evaluate
            
        Returns:
            A float score representing the evaluation of the state
        """
        pass
