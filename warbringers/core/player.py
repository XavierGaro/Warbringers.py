import copy
import time
from typing import Dict, List

from warbringers.utils.game_logger import GameLogger


class Player:
    """
    Class representing a player.
    Delegates strategic decisions to an AI agent.
    """

    def __init__(self, army: dict, team: int, agent=None):
        """
        Initializes a player with an army and team.

        Args:
            army: Dictionary with army information
            team: Team identifier (0, 1, etc.)
            agent: AI agent that will make decisions for this player (optional)
        """
        self.army = army
        self.team = team
        self.units = army["units"]
        self._deployed_units = []
        self.game_manager = None
        self.agent = agent

        # Assign team to each unit
        for unit in self.units:
            unit.team = team

        # Configure the agent if provided
        if self.agent:
            self.agent.team = team

    @property
    def name(self) -> str:
        """
        Returns the player's name.
        
        Returns:
            String representation of the agent
        """
        return self.agent

    def reset(self):
        """Resets the player's state, including all units and the agent."""
        # Clear deployed units
        self._deployed_units = []

        # Reset each unit
        for unit in self.units:
            unit.reset()

        self.agent.reset() if self.agent else None

    def reset_agent(self):
        self.agent.reset() if self.agent else None

    def start_turn(self):
        """Notifies the agent that a new turn has started."""
        self.agent.start_turn()  if self.agent else None

    def end_turn(self):
        """Notifies the agent that the turn has ended."""
        self.agent.start_turn() if self.agent else None
        
    def clear_deployed_units(self):
        """
        Clears the internal registry of deployed units.
        Primarily used when changing board configuration.
        """
        self._deployed_units = []

    def set_game_manager(self, game_manager):
        """
        Sets the reference to the warbringers manager.
        
        Args:
            game_manager: Game manager instance
        """
        self.game_manager = game_manager

        # Configure the agent with the reference to the warbringers manager
        if self.agent and self.game_manager is not None:
            self.agent.set_stats_collector(game_manager.stats_collector)

    def has_units(self) -> bool:
        """
        Checks if the player has deployed units.
        
        Returns:
            True if the player has deployed units, False otherwise
        """
        return len(self._deployed_units) > 0

    def deploy(self, deploy_area, board):
        """
        Deploys the player's units in the deployment area.
        
        Args:
            deploy_area: Deployment area
            board: Board instance to visualize the deployment
        """
        if self.agent:
            # Get deployment positions from the agent
            unit_ids = [unit.id for unit in self.units]
            deployment_positions = self.agent.deploy(deploy_area, board, unit_ids)
            
            # Deploy units in positions determined by the agent
            for unit in self.units:
                if unit.id in deployment_positions:
                    unit.position = deployment_positions[unit.id]
                    # Orient the unit according to the deployment area orientation
                    unit.forward = deploy_area.orientation
                    self._deployed_units.append(unit)

                GameLogger.result(
                    f"  • Deployed: {unit} at {unit.position} facing {unit.forward} for team {unit.team}", unit.team)
        else:
            # Automatic deployment if no agent
            positions = deploy_area.generate_equidistant_positions(len(self.units), board)
            
            for i, unit in enumerate(self.units):
                if i < len(positions):
                    unit.position = positions[i]
                    # Orient the unit according to the deployment area orientation
                    unit.forward = deploy_area.orientation
                    self._deployed_units.append(unit)
                    # Register the unit in the GameManager if not already registered
                    if self.game_manager and unit.id not in self.game_manager.units_registry:
                        self.game_manager.register_unit(unit)

    def get_orders(self, game_state: "GameState") -> Dict[str, List]:
        return self.agent.get_orders(game_state) if self.agent else {}

    def get_movement_orders(self, game_state):
        """
        Gets movement orders for the player's units.
        
        Args:
            game_state: Current warbringers state
            
        Returns:
            List of movement orders
        """
        if not self.agent:
            return []
        
        from warbringers.utils.game_logger import GameLogger
            
        # Get friendly and enemy unit IDs
        friendly_units = [unit.id for unit in self._deployed_units]
        enemy_units = []
        
        for player in self.game_manager.players:
            if player.team != self.team:
                enemy_units.extend([unit.id for unit in player._deployed_units])
                
        # Measure processing time
        start_time = time.time()
        
        # Get orders from the agent
        orders = self.agent.get_movement_orders(friendly_units, enemy_units, game_state)
        
        # Calculate time in milliseconds
        processing_time = (time.time() - start_time) * 1000
        
        # Log time information
        GameLogger.performance(f"Agent processing time (movement): {processing_time:.2f} ms", self.team)
                
        return orders

    def get_ranged_orders(self, game_state):
        """
        Gets ranged attack orders for the player's units.
        
        Args:
            game_state: Current warbringers state
            
        Returns:
            List of ranged attack orders
        """
        if not self.agent:
            return []
            
        import time
        from warbringers.utils.game_logger import GameLogger
            
        # Get friendly unit IDs
        friendly_units = [unit.id for unit in self._deployed_units]
        
        # Measure processing time
        start_time = time.time()
                
        # Get orders from the agent
        orders = self.agent.get_ranged_orders(friendly_units, game_state)
        
        # Calculate time in milliseconds
        processing_time = (time.time() - start_time) * 1000
        
        # Log time information
        GameLogger.performance(f"Agent processing time (ranged): {processing_time:.2f} ms", self.team)
                
        return orders

    def get_melee_orders(self, game_state):
        """
        Gets melee combat orders for the player's units.
        
        Args:
            game_state: Current warbringers state
            
        Returns:
            List of melee combat orders
        """
        if not self.agent:
            return []
            
        import time
        from warbringers.utils.game_logger import GameLogger
            
        # Get friendly and enemy unit IDs
        friendly_units = [unit.id for unit in self._deployed_units]
        enemy_units = []
        
        for player in self.game_manager.players:
            if player.team != self.team:
                enemy_units.extend([unit.id for unit in player._deployed_units])
                
        # Measure processing time
        start_time = time.time()
        
        # Get orders from the agent
        orders = self.agent.get_melee_orders(friendly_units, game_state)
        
        # Calculate time in milliseconds
        processing_time = (time.time() - start_time) * 1000
        
        # Log time information
        GameLogger.performance(f"Agent processing time (melee): {processing_time:.2f} ms", self.team)
        
        return orders

    def __str__(self):
        deployed_summary = ", ".join(str(unit.stat_block.name) + f" {unit.position} -> {unit.forward}" for unit in self._deployed_units)
        agent_type = type(self.agent).__name__ if self.agent else "None"
        
        return (
            f"Player {self.team} (Agent: {agent_type}):\n"
            f"Army: {self.units}\n"
            f"Deployed Units: [{deployed_summary}]\n"
        )

    def __copy__(self):
        copied_player = Player(self.army, self.team, self.agent)
        copied_player.set_game_manager(self.game_manager)

        copied_player.units = []

        for unit in self.units:
            new_unit = copy.copy(unit)

            copied_player.units.append(new_unit)

            if unit in self._deployed_units:
                copied_player._deployed_units.append(new_unit)

        return copied_player
