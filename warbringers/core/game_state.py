import copy
from typing import List, Optional

from warbringers.core.board import Board
from warbringers.core.player import Player
from warbringers.core.unit import Unit


class GameState:
    """
    Represents the warbringers state for Statistical Forward Planning algorithms.
    Contains only state data, without simulation logic.
    """

    def __init__(self, players: List[Player], board: Board, turn: int = 0, max_turns: int = 6,
                 current_player_idx: int = 0, units_registry=None):
        """
        Initializes the warbringers state.
        
        Args:
            players: List of players in the warbringers
            board: Game board
            turn: Current warbringers turn
            max_turns: Maximum number of allowed turns
            current_player_idx: Current player index in the players list
            units_registry: Units registry (dictionary id -> unit)
        """
        self.players = players
        self.board = board
        self.turn = turn
        self.max_turns = max_turns
        self.current_player_idx = current_player_idx
        self.units_registry = units_registry or {}
        self._damaged_units = set()  # Set of units damaged in the current turn

        # Register all deployed units
        for player in self.players:
            for unit in player._deployed_units:
                self.register_unit(unit)

    def __copy__(self) -> 'GameState':
        """
        Creates an optimized copy of the current state with improved performance.
        Immutable elements are shared by reference, while mutable elements are selectively copied.
        
        Returns:
            A new independent but optimized GameState instance
        """
        # Create a new instance directly, reusing board elements by reference
        # since the base board (terrain and terrain_visual) is immutable
        board_copy = copy.copy(self.board)  # Uses the optimized __copy__ method

        # Create the new state with copied primitive values
        new_state = GameState(
            players=[],  # We'll fill it manually
            board=board_copy,
            turn=self.turn,
            max_turns=self.max_turns,
            current_player_idx=self.current_player_idx
        )

        # Prepare new units registry and players
        new_state.units_registry = {}
        new_players = []

        # Mapping of original unit IDs to their copies
        unit_id_map = {}

        # Copy players and units
        for player in self.players:
            # Shallow copy of the player
            new_player = copy.copy(player)
            new_player._deployed_units = []

            # Copy only the basic player attributes, keeping references to immutable elements
            new_player.agent = player.agent  # Share agent (immutable during simulation)
            new_player.team = player.team  # Team is immutable
            new_player.army = player.army  # Army dict is immutable
            new_player.units = []

            # Copy deployed units
            for unit in player.units:
                # Create an efficient copy of the unit
                new_unit = copy.copy(unit)
                new_player.units.append(new_unit)

                # The only attributes we really need to copy are the mutable ones
                # stat_block and team are immutable and can be passed by reference
                new_unit.position = unit.position
                new_unit.forward = unit.forward
                new_unit._damage_taken = unit._damage_taken
                new_unit._inspired = unit._inspired
                new_unit._frightened = unit._frightened
                new_unit._shattering = unit._shattering
                new_unit._in_cover = unit._in_cover
                new_unit._marched = unit._marched
                new_unit._moved = unit._moved
                new_unit._hindered = unit._hindered
                new_unit._disordered = unit._disordered
                new_unit._wavering = unit._wavering

                # Reset engaged_with to rebuild it later
                new_unit._engaged_with = set()

                # Map original to copy
                unit_id_map[unit.id] = new_unit

                # Add to player and registry
                if unit in player._deployed_units:
                    new_player._deployed_units.append(new_unit)

                new_state.units_registry[new_unit.id] = new_unit

            new_players.append(new_player)

        # Set the players
        new_state.players = new_players

        # Rebuild engaged_with relationships using the ID map
        for player in self.players:
            for unit in player._deployed_units:
                if unit._engaged_with:
                    new_unit = unit_id_map[unit.id]
                    for engaged_unit_id in unit._engaged_with:
                        if engaged_unit_id in unit_id_map:
                            new_unit._engaged_with.add(engaged_unit_id)

        return new_state

    def register_unit(self, unit) -> None:
        """
        Registers a unit in the system so it can be referenced by ID.

        Args:
            unit: The unit to register
        """
        self.units_registry[unit.id] = unit

    def get_unit_by_id(self, unit_id: int) -> Optional[Unit]:
        """
        Gets a unit by its ID.

        Args:
            unit_id: ID of the unit

        Returns:
            The unit with the given ID or None if it doesn't exist
        """
        return self.units_registry.get(unit_id)


    def is_terminal(self) -> bool:
        """
        Checks if the current state is terminal (warbringers over).

        Returns:
            True if the warbringers is over, False otherwise
        """
        # Game ends if the maximum number of turns is reached
        if self.turn >= self.max_turns:
            return True

        # Game ends if a player has no units
        for player in self.players:
            if not player._deployed_units:
                return True

        return False

    def get_score(self, player_team: int) -> float:
        """
        Calculates the score of the state for a specific player.

        Args:
            player_team: Team ID of the player

        Returns:
            Player's score relative to opponents
        """
        player = self._get_player_by_team(player_team)
        if not player:
            return 0.0

        # If the player has no units, they lose with minimum score
        if not player._deployed_units:
            return 0.0

        # Calculate score based on defeated units
        player_score = self._calculate_player_score(player_team)

        return player_score

    def _get_player_by_team(self, team_id: int) -> Optional[Player]:
        """
        Gets a player by their team ID.

        Args:
            team_id: Team ID

        Returns:
            The player with the given team ID or None if they don't exist
        """
        for player in self.players:
            if player.team == team_id:
                return player
        return None

    def _get_other_players_by_team(self, team_id: int) -> List[Player]:
        """
        Gets all players except the one with the specified team ID.

        Args:
            team_id: Team ID to exclude

        Returns:
            List of players with different team IDs
        """
        players = []

        for player in self.players:
            if player.team != team_id:
                players.append(player)

        return players

    def _calculate_player_score(self, team_id: int) -> float:
        """
        Calculates a player's score based on defeated enemy units.

        Args:
            team_id: Team ID of the player

        Returns:
            Player's score
        """
        score = 0.0

        other_players = self._get_other_players_by_team(team_id)

        for player in other_players:
            deployed_unit_ids = [deployed_unit.id for deployed_unit in player._deployed_units]
            for unit in player.units:
                if unit.id not in deployed_unit_ids:
                    score += unit.stat_block.points

        return score

    @property
    def current_player(self) -> Player:
        """
        Gets the current active player.
        
        Returns:
            Current player
        """
        return self.players[self.current_player_idx]

    @property
    def other_player(self) -> Optional[Player]:
        """
        Gets the other player in a two-player warbringers.
        
        Returns:
            The other player, or None if there aren't exactly two players
        """
        if len(self.players) == 2:
            return self.players[1 - self.current_player_idx]
        return None

    def get_active_units(self, team_id: int) -> List[Unit]:
        """
        Gets all active units for a specific team.
        
        Args:
            team_id: Team ID
            
        Returns:
            List of active units for the team
        """
        return [unit for player in self.players for unit in player._deployed_units if player.team == team_id]

    def get_opponent_units(self, team_id: int) -> List[Unit]:
        """
        Gets all opponent units for a specific team.
        
        Args:
            team_id: Team ID
            
        Returns:
            List of opponent units
        """
        return [unit for player in self.players for unit in player._deployed_units if player.team != team_id]

    def get_units_for_team(self, team_id: int) -> List[Unit]:
        """
        Gets all units (active and defeated) for a specific team.
        
        Args:
            team_id: Team ID
            
        Returns:
            List of all units for the team
        """
        for player in self.players:
            if player.team == team_id:
                return player.units
        return []

    def get_active_opponent_units(self, team_id: int) -> (List[Unit], List[Unit]):
        """
        Gets all active units for a team and their opponents.
        
        Args:
            team_id: Team ID
            
        Returns:
            Tuple with (active units for team, opponent units)
        """
        friendly_units = []
        opponent_units = []

        for player in self.players:
            for unit in player._deployed_units:
                if player.team == team_id:
                    friendly_units.append(unit)
                else:
                    opponent_units.append(unit)

        return friendly_units, opponent_units
