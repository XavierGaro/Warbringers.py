import copy
import time

from warbringers.combat.combat_manager import CombatManager
from warbringers.core.board import Board
from warbringers.core.game_state import GameState
from warbringers.core.models import Movement
from warbringers.core.player import Player
from warbringers.core.unit import Unit
from warbringers.utils.game_logger import GameLogger, LogCategory
from warbringers.utils.game_stats import GameStats
from warbringers.utils.utils import ColorManager
from warbringers.visualization.board_action_visualizer import BoardActionVisualizer


class GameManager:
    """Class for managing warbringers flow and execution."""

    def __init__(self, players: list, board: Board, max_turns: int = 6, forward_model=None,
                 stats_collector: GameStats = None):
        """
        Initializes the GameManager. If a forward_model is provided, it will be used for warbringers simulation, allowing
        custom simulations like deterministic or stochastic (the later one is the default).
        
        Args:
            players: List of players
            board: Game board
            max_turns: Maximum number of warbringers turns
            forward_model: ForwardModel to use for warbringers simulation
            stats_collector: GameStats instance for collecting statistics
        """
        self.players = players
        self.board = board
        self.max_turns = max_turns

        self.current_player_id = 0
        self._running = False
        self._game_over = False
        self._winner = None

        # Simulation instances
        from warbringers.core.forward_model import ForwardModel
        self.forward_model = forward_model or ForwardModel(combat_manager=CombatManager())
        self.game_state = GameState(self.players, self.board, 0, self.max_turns, self.current_player_id)

        self.stats_collector = stats_collector
        self.action_visualizer = BoardActionVisualizer(self.board)

        # Set GameManager reference in each player
        for player in self.players:
            player.set_game_manager(self)

        # Board state for statistics
        self.board_flipped = False
        self.board_height = board.height

    def get_player_by_team(self, team_id: int):
        """
        Args:
            team_id: Team ID to search for.

        returns:
            Player with the given team ID, or None if not found.
        """
        for player in self.players:
            if player.team == team_id:
                return player

        return None

    def register_unit(self, unit):
        """
        Registers a unit in the unit registry.
        
        Args:
            unit: Unit to register
        """
        self.game_state.units_registry[unit.id] = unit

    def play_game(self):
        """
        Plays a complete warbringers and returns the results.
        
        Returns:
            Dictionary with warbringers results (winner, scores, turns)
        """
        self.start_game()
        scores = {p.team: self._calculate_score_for_player(p) for p in self.players}
        return {
            "winner": self._winner.team if self._winner else None,
            "scores": scores,
            "turns": self.game_state.turn
        }

    def start_game(self):
        """Sets up the warbringers and starts the main loop."""
        GameLogger.info("Game start!", LogCategory.SETUP)

        # Reset player agents
        for player in self.players:
            player.reset_agent()

        # Step 1: Initial setup
        self._setup_phase()

        # Step 2: Unit deployment
        self._deployment_phase()

        # Step 3: Main loop
        while self.game_state.turn <= self.max_turns and not self._is_terminal():
            GameLogger.turn(self.game_state.turn)

            # Process turn
            self._process_turn()

        # Game end
        self._end_game()

    def _process_turn(self):
        """
        Processes a complete turn for a specific player.
        Includes start, movement, shooting, combat and end turn phases.
        
        Returns:
            Tuple with (updated warbringers state, errors dictionary)
        """
        current_turn = self.game_state.turn

        for team_idx, player in enumerate(self.players):
            # Clear temporary visuals
            self.board.clear_temp_visual()
            self.game_state.current_player_idx = team_idx

            # Start turn processing
            player.start_turn()

            # Pass a copy to ensure no agent modifies the real warbringers state
            game_state_copy = copy.copy(self.game_state)
            
            # Measure agent processing time
            start_time = time.perf_counter()
            orders = player.get_orders(game_state_copy)
            end_time = time.perf_counter()
            
            # Calculate time in milliseconds
            processing_time_ms = (end_time - start_time) * 1000
            
            # Record processing time
            if self.stats_collector:
                self.stats_collector.record_agent_turn_time(player.team, current_turn, processing_time_ms)
                
            GameLogger.performance(f"Agent processing time for team {player.team} in turn {current_turn}: {processing_time_ms:.2f} ms", player.team)

            # Process orders through forward model
            error_counts = self.forward_model.next(self.game_state, orders, self.action_visualizer, log_stats=True)

            # Turn summary
            GameLogger.info(f"Final state for player {player.team}", LogCategory.TURN)

            # Show board state at the end of each player's turn
            self.board.display()

        GameLogger.info(f"\n=== TURN {self.game_state.turn} SUMMARY ===", LogCategory.TURN)

        for p in self.game_state.players:
            GameLogger.info(f"\n{ColorManager.colored_text(f'Player {p.team}:', p.team)}", LogCategory.TURN)

            for unit in p._deployed_units:
                status = []
                if unit.is_engaged:
                    status.append("ENGAGED")

                if unit.is_inspired:
                    status.append("INSPIRED")

                if unit.is_frightened:
                    status.append("FRIGHTENED")

                if unit._wavering:
                    status.append("WAVERING")
                else:
                    status.append("STEADY")

                status_str = ", ".join(status)
                # Show unit name, position and status
                GameLogger.info(
                    f"  {ColorManager.colored_text(f'{unit.name:<20}', unit.team)} - Position: {Board.normalize_position(unit.position)} - Status: {status_str:<20} - Wounds: {unit._damage_taken:.2f}",
                    LogCategory.TURN)

        GameLogger.info("\n=====================", LogCategory.TURN)

        # Advance to next turn
        self.game_state.turn += 1

    def _setup_phase(self):
        """Sets up the warbringers (army initialization, rules, etc.)."""
        for player in self.players:
            GameLogger.info(f"Player {player.team}: Army initialized.", LogCategory.SETUP)

    def _deployment_phase(self):
        """Unit deployment phase."""
        for player, deploy_area in zip(self.players, self.board.deployment_areas):
            GameLogger.info(f"Player {player.team}: Deploying units...", LogCategory.SETUP)
            player.deploy(deploy_area, board=self.board)
            for unit in player._deployed_units:
                self.board.place_unit(unit)
                # Register unit if not already registered
                if unit.id not in self.game_state.units_registry:
                    self.register_unit(unit)

                # Record deployment position in GameStats
                if self.stats_collector:
                    self.stats_collector.record_order(
                        turn=0,
                        order_type='DEPLOYMENT',
                        team_id=unit.team,
                        unit_id=unit.id,
                        from_pos=None,
                        to_pos=Board.normalize_position(unit.position),
                        order_details=f"facing {unit.forward}"
                    )

        self.board.display()

    def _is_terminal(self):
        """
        Checks if the warbringers has ended.
        
        Returns:
            Boolean indicating if the warbringers has ended
        """
        GameLogger.info("Checking end conditions...", LogCategory.SYSTEM)
        remaining_players = [player for player in self.players if player.has_units()]

        if len(remaining_players) == 1:
            winner = remaining_players[0]
            self._declare_winner(winner)
            return True

        if self.game_state.turn == self.max_turns:
            GameLogger.info("Maximum turns reached. Checking for strategic objectives...", LogCategory.SYSTEM)
            self._declare_winner(None)
            return True

        return False

    def _declare_winner(self, winner: Player):
        """
        Declares the warbringers winner.
        
        Args:
            winner: Player who won the warbringers (None for tie)
        """
        # TODO: Manage multiple winners for 3+ player games.

        # Save winner in attribute for external access
        self._winner = winner

        if winner:
            GameLogger.info(f"{ColorManager.colored_text(f'Player {winner.name} wins the game!', winner.team)}")

            # Record statistics if collector exists
            if self.stats_collector:
                self.stats_collector.record_winner(winner.team)
                # Record scores
                for player in self.players:
                    score = self._calculate_score_for_player(player)
                    GameLogger.info(
                        f"{ColorManager.colored_text(f'Victory points for player {player.team}: {score}', player.team)}",
                        LogCategory.RESULT)
                    self.stats_collector.record_scores(player.team, score)
                # Record turn count
                self.stats_collector.record_turn_count(self.game_state.turn)
            else:
                for player in self.players:
                    score = self._calculate_score_for_player(player)
                    GameLogger.info(
                        f"{ColorManager.colored_text(f'Victory points for player {player.team}: {score}', player.team)}",
                        LogCategory.RESULT)

        else:
            GameLogger.info("It's a tie! Evaluating objectives...", LogCategory.RESULT)

            score_board = [(player, self._calculate_score_for_player(player)) for player in self.players]

            # Extract only scores to check if they're all equal
            scores = [score for _, score in score_board]

            # Check if all scores are equal
            if len(set(scores)) == 1:
                # All scores are equal - it's a definitive tie
                GameLogger.success("It's a definitive tie! All players have the same score.")

                # Record statistics if collector exists
                if self.stats_collector:
                    self.stats_collector.record_winner(None)  # Tie
                    # Record scores
                    for player in self.players:
                        score = self._calculate_score_for_player(player)
                        self.stats_collector.record_scores(player.team, score)
                    # Record turn count
                    self.stats_collector.record_turn_count(self.game_state.turn)
            else:
                # Find player with highest score
                new_winner = max(score_board, key=lambda x: x[1])[0]
                self._declare_winner(new_winner)

    def _calculate_score_for_player(self, player: Player) -> int:
        """
        Calculates a player's score based on defeated enemy units.
        
        Score is based on:
        1. Points for eliminated/defeated enemy units
        2. (Future) Points for achieved objectives
        
        Args:
            player: Player to calculate score for
            
        Returns:
            Total score
        """
        # Identify enemy teams
        enemy_teams = [p.team for p in self.players if p.team != player.team]

        # Get all initial enemy units
        initial_enemy_units = []
        deployed_enemy_units = []

        for enemy_team in enemy_teams:
            for p in self.players:
                if p.team == enemy_team:
                    initial_enemy_units.extend(p.units)
                    deployed_enemy_units.extend(p._deployed_units)

        # Calculate points for eliminated units (initial units that are no longer deployed)
        victory_points = 0

        for unit in initial_enemy_units:
            # If unit is not in deployed units, it has been eliminated
            if unit not in deployed_enemy_units:
                victory_points += unit.stat_block.points

        return victory_points

    def _end_game(self):
        """Ends the warbringers and shows a summary."""
        GameLogger.info("Game over.", LogCategory.SYSTEM)

    def reset(self):
        """
        Resets the GameManager state for a new simulation.
        Keeps the same players and board, but resets all units
        and internal counters.
        """
        # Reset counters
        self.game_state.turn = 0

        # Clear unit registry
        self.units_registry = {}

        # Reset board
        self.board.clear_temp_visual()

        # Reset players and units
        for player in self.players:
            player.reset()

        # Reset statistics
        if self.stats_collector:
            self.stats_collector.reset()

    def switch_teams_deployment(self):
        """
        Swaps team deployment by changing player order
        and flipping the board vertically and horizontally.
        The second player becomes the first player and vice versa.
        The board is reflected both horizontally and vertically, swapping
        unit positions and deployment areas.
        This is useful for simulating games with teams in opposing positions,
        ensuring that warbringers asymmetry doesn't always favor one team.
        
        Returns:
            self: Returns the warbringers manager instance to allow chaining
        """
        # Reverse the order of players so the second player now goes first
        self.players.reverse()

        # Reset the current player index so it starts with the new first player
        self.current_player_id = 0

        # Perform a complete board flip (horizontal and vertical)
        self.board.flip_deployment()

        # Since the player order has changed, reorganize deployment areas
        if len(self.players) == 2 and len(self.board.deployment_areas) == 2:
            # For 2-player games, swap deployment areas
            self.board.deployment_areas.reverse()

        GameLogger.info("Player order has been swapped and board flipped", LogCategory.SETUP)

        return self

    def charge(self, charger: "Unit", target: "Unit") -> bool:
        """
        Performs a charge from one unit against another.
        Delegates processing to the ForwardModel.
        
        Args:
            charger: Unit performing the charge
            target: Target unit of the charge
            
        Returns:
            bool: True if charge was successful, False otherwise
        """
        return self.forward_model.charge(charger, target, self.board)

    def move(self, unit: "Unit", new_position: tuple[int, int], movement_type: Movement) -> bool:
        """
        Moves a unit to a new position on the board.
        Delegates processing to the ForwardModel.
        
        Args:
            unit: Unit to move
            new_position: New position (x, y)
            movement_type: Movement type (HALT, MOVE, MARCH, CHARGE)
            
        Returns:
            bool: True if movement was successful, False otherwise
        """
        return self.forward_model.move(unit, new_position, movement_type, self.board)
