from warbringers.core.board import Board


class BoardActionVisualizer:
    """
    Class responsible for visualizing actions on the board.
    
    This class acts as an adapter between the ForwardModel and the Board,
    allowing decoupling of simulation logic from visualization.
    """

    def __init__(self, board: Board):
        """
        Initializes the visualizer with a board.
        
        Args:
            board: Board instance where actions will be visualized
        """
        self.board = board

    def draw_move_path(self, start_pos, end_pos, symbol, team):
        """
        Draws the path of a normal movement.
        
        Args:
            start_pos: Starting position
            end_pos: Ending position
            symbol: Symbol to represent the movement type
            team: Team of the unit performing the movement
        """
        if self.board and symbol:
            # color = ColorManager.get_team_color_code(team)
            self.board.draw_path(start_pos, end_pos, symbol, team)

    def draw_charge_path(self, start_pos, end_pos, team):
        """
        Draws the path of a charge.
        
        Args:
            start_pos: Starting position
            end_pos: Ending position
            team: Team of the unit performing the charge
        """
        if self.board:
            self.board.draw_path(start_pos, end_pos, "→", team)

    def draw_ranged_path(self, start_pos, end_pos, team):
        """
        Draws the trajectory of a ranged attack.
        
        Args:
            start_pos: Attacker position
            end_pos: Target position
            team: Team of the unit performing the shot
        """
        if self.board:
            self.board.draw_path(start_pos, end_pos, "⚡", team)

    def draw_melee_indicator(self, attacker_pos, target_pos, team):
        """
        Draws a melee combat indicator.
        
        Args:
            attacker_pos: Attacker position
            target_pos: Target position
            team: Team of the unit performing the attack
        """
        # No action needed, as this is the position where units are located
        pass

        # if self.board:
        #     #color = ColorManager.get_team_color_code(team)
        #     # Utilizamos un símbolo de espada para el combate cuerpo a cuerpo
        #     self.board.draw_path(attacker_pos, target_pos, "⚔", team)
