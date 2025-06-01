"""
Module for collecting and analyzing warbringers statistics.
Provides classes and functions for recording and analyzing simulation results.
"""


class GameStats:
    """Class for collecting statistics during a warbringers simulation."""
    
    def __init__(self, enabled: bool = True ):
        """
        Initializes a new warbringers statistics object.

        Args:
            enabled: Whether statistics collection is enabled
        """
        # Static state
        self._enabled = enabled

        # Data fields
        self.winner_team = None  # None = draw, numeric value for winning team
        self.team_scores = {}  # {team_id: score}
        self.game_turns = 0
        self.is_draw = False  # True if it was a draw

        # Processing times by team
        self.simulation_times = {}  # {team_id: {'copy': [], 'next': [], 'evaluate': []}}

        # Turn-by-turn order history
        self.orders_log = {}  # {turn: [order1, order2, ...], ...}

        # Order error statistics by team
        self.orders_stats = {}  # {team_id: {'movement_errors': 0, 'ranged_errors': 0, 'melee_errors': 0, ...}}
        
        # Agent processing times by turn
        self.agent_turn_times = {}  # {team_id: {turn: [time1, time2, ...], ...}, ...}
        
        # Number of evaluations by agent per turn
        self.agent_evaluations = {}  # {team_id: {turn: count}}

    def reset(self):
        """Resets all statistics for a new simulation"""
        self.winner_team = None
        self.team_scores = {}
        self.game_turns = 0
        self.is_draw = False
        self.simulation_times = {}
        self.orders_log = {}
        self.orders_stats = {}
        self.agent_turn_times = {}
        self.agent_evaluations = {}

    def enable(self):
        """Enables stats collection"""
        self._enabled = True

    def disable(self):
        """Disables stats collection"""
        self._enabled = False

    def is_enabled(self):
        """
        Returns whether stat collection is enabled
        
        Returns:
            bool: True if enabled, False otherwise
        """
        return self._enabled

    
    def record_winner(self, team_id):
        """
        Records the winning team of the match.
        
        Args:
            team_id: ID of the winning team (None if it's a draw)
        """
        if not self._enabled:
            return
        self.winner_team = team_id
        self.is_draw = team_id is None
    
    def record_scores(self, team_id, score):
        """
        Records the final score of a team.
        
        Args:
            team_id: Team ID
            score: Final team score
        """
        if not self._enabled:
            return
        self.team_scores[team_id] = score
    
    def record_turn_count(self, turns):
        """
        Records the number of turns the match lasted.
        
        Args:
            turns: Number of turns
        """
        if not self._enabled:
            return
        self.game_turns = turns
        
    def record_simulation_time(self, team_id, phase, time_ms):
        """
        Records the simulation time (copy, next or evaluate) for a team.

        Args:
            team_id: Team ID
            phase: Phase name ('copy', 'next' or 'evaluate')
            time_ms: Time in milliseconds
        """
        if not self._enabled:
            return

        # Initialize structure if it doesn't exist
        if team_id not in self.simulation_times:
            self.simulation_times[team_id] = {'copy': [], 'next': [], 'evaluate': []}

        # Record time
        if phase in self.simulation_times[team_id]:
            self.simulation_times[team_id][phase].append(time_ms)

    def record_order(self, turn, order_type, team_id, unit_id, target_id=None, from_pos=None, to_pos=None,
                     order_details=None):
        """
        Records an order for the chronological log.

        Args:
            turn: Turn number
            order_type: Order type ('MOVEMENT', 'RANGED', 'MELEE')
            team_id: Team ID
            unit_id: ID of the unit executing the order
            target_id: ID of the target unit (optional)
            from_pos: Initial position for movement orders (optional)
            to_pos: Final position for movement orders (optional)
            order_details: Additional details like movement type (optional)
        """
        if not self._enabled:
            return

        # Initialize orders list for this turn if it doesn't exist
        if turn not in self.orders_log:
            self.orders_log[turn] = []

        # Create dictionary with order information
        order_info = {
            'type': order_type,
            'team_id': team_id,
            'unit_id': unit_id,
            'target_id': target_id,
            'from_pos': from_pos,
            'to_pos': to_pos,
            'details': order_details
        }

        # Add to orders list
        self.orders_log[turn].append(order_info)

    def export_orders_log(self, filename, game_manager=None, orders_log = None):
        """
        Exports orders log to a text file.
        
        Args:
            filename: Path of the file to save the log
            game_manager: GameManager instance to get unit information (optional)
            orders_log: Optional orders log to export instead of self.orders_log
            
        Returns:
            bool: True if export was successful, False otherwise
        """
        if not self._enabled:
            return False

        if orders_log is None:
            orders_log = self.orders_log

        try:
            with open(filename, 'w', encoding='utf-8') as f:
                for turn in sorted(orders_log.keys()):
                    f.write(f"=== TURN {turn} ===\n")

                    # Group orders by team for this turn
                    orders_by_team = {}
                    for order in orders_log[turn]:
                        team_id = order['team_id']
                        if team_id not in orders_by_team:
                            orders_by_team[team_id] = []
                        orders_by_team[team_id].append(order)

                    # Process and write each team's orders separately
                    for team_id in sorted(orders_by_team.keys()):
                        f.write(f"--- TEAM {team_id} ---\n")

                        # Within each team, group by order type
                        team_orders = orders_by_team[team_id]
                        deployment_orders = [o for o in team_orders if o['type'] == 'DEPLOYMENT']
                        movement_orders = [o for o in team_orders if o['type'] == 'MOVEMENT']
                        ranged_orders = [o for o in team_orders if o['type'] == 'RANGED']
                        melee_orders = [o for o in team_orders if o['type'] == 'MELEE']

                        # Write deployment orders
                        for order in deployment_orders:
                            unit_name = f"Unit {order['unit_id']}"

                            # If we have access to game_manager, get real names
                            if game_manager:
                                unit = game_manager.game_state.get_unit_by_id(order['unit_id'])
                                if unit:
                                    unit_name = str(unit)

                            # Build deployment line
                            facing = order['details'].replace('DEPLOY_FACING_', '') if order['details'] else 'UNKNOWN'
                            to_pos = order['to_pos'] if order['to_pos'] else '(?, ?)'

                            line = f"[DeploymentOrder] {unit_name} deployed at {to_pos} facing {facing}"

                            f.write(line + "\n")

                        # Write movement orders
                        for order in movement_orders:
                            unit_name = f"Unit {order['unit_id']}"
                            target_name = f"Unit {order['target_id']}" if order['target_id'] else None

                            # If we have access to game_manager, get real names
                            if game_manager:
                                unit = game_manager.game_state.get_unit_by_id(order['unit_id'])
                                if unit:
                                    unit_name = str(unit)

                                if order['target_id']:
                                    target = game_manager.game_state.get_unit_by_id(order['target_id'])
                                    if target:
                                        target_name = str(target)

                            # Build movement line
                            movement_type = order['details'] if order['details'] else 'MOVE'
                            from_pos = order['from_pos'] if order['from_pos'] else '(?, ?)'
                            to_pos = order['to_pos'] if order['to_pos'] else '(?, ?)'

                            line = f"[MovementOrder] {unit_name} {movement_type} from {from_pos} to {to_pos}"

                            # Add target if it's a charge
                            if movement_type == 'CHARGE' and target_name:
                                line += f" against {target_name}"

                            f.write(line + "\n")

                        # Write ranged attack orders
                        for order in ranged_orders:
                            unit_name = f"Unit {order['unit_id']}"
                            target_name = f"Unit {order['target_id']}" if order['target_id'] is not None else "???"

                            # If we have access to game_manager, get real names
                            if game_manager:
                                unit = game_manager.game_state.get_unit_by_id(order['unit_id'])
                                if unit:
                                    unit_name = str(unit)

                                if order['target_id'] is not None:
                                    target = game_manager.game_state.get_unit_by_id(order['target_id'])
                                    if target:
                                        target_name = str(target)
                                    else:
                                        debug = True

                            f.write(f"[RangedOrder] {unit_name} at {unit.position} shoots at {target_name}\n")

                        # Write melee combat orders
                        for order in melee_orders:
                            unit_name = f"Unit {order['unit_id']}"
                            target_name = f"Unit {order['target_id']}" if order['target_id'] is not None else "???"

                            # If we have access to game_manager, get real names
                            if game_manager:
                                unit = game_manager.game_state.get_unit_by_id(order['unit_id'])
                                if unit:
                                    unit_name = str(unit)

                                if order['target_id'] is not None:
                                    target = game_manager.game_state.get_unit_by_id(order['target_id'])
                                    if target:
                                        target_name = str(target)
                                    else:
                                        debug = True

                            f.write(f"[MeleeOrder] {unit_name} at {unit.position} attacks {target_name}\n")

                        # Separator between teams
                        if deployment_orders or movement_orders or ranged_orders or melee_orders:
                            f.write("\n")

                    # Separator between turns
                    f.write("\n")

            return True
        except Exception as e:
            from warbringers.utils.game_logger import GameLogger
            GameLogger.error(f"Error exporting orders log: {str(e)}")
            return False

    def get_avg_simulation_time(self, team_id, phase=None):
        """
        Gets the average simulation time for a team and phase.
        
        Args:
            team_id: Team ID
            phase: Phase name (None to get total)
            
        Returns:
            Average time in milliseconds, or 0 if no data
        """
        if not self._enabled or team_id not in self.simulation_times:
            return 0

        if phase is not None:
            # Average time for a specific phase
            times = self.simulation_times[team_id].get(phase, [])
            return sum(times) / len(times) if times else 0
        else:
            # Average total time for all phases
            all_times = []
            for p in ['copy', 'next', 'evaluate']:
                all_times.extend(self.simulation_times[team_id].get(p, []))
            return sum(all_times) / len(all_times) if all_times else 0

    def get_total_simulation_time(self, team_id):
        """
        Gets the total simulation time for a team.
        
        Args:
            team_id: Team ID
            
        Returns:
            Total time in milliseconds
        """
        if not self._enabled or team_id not in self.simulation_times:
            return 0

        total = 0
        for phase in ['copy', 'next', 'evaluate']:
            total += sum(self.simulation_times[team_id].get(phase, []))

        return total
    
    def __str__(self):
        if not self._enabled:
            return "Statistics collection is disabled"

        result = "Game Statistics:\n"
        if self.is_draw:
            result += "Result: Draw\n"
        else:
            result += f"Winner: Team {self.winner_team}\n"
        
        result += "Scores:\n"
        for team_id, score in self.team_scores.items():
            result += f"  Team {team_id}: {score}\n"
        
        result += f"Total turns: {self.game_turns}\n"

        # Add processing times
        if self.simulation_times:
            result += "\nSimulation times:\n"
            for team_id, times in self.simulation_times.items():
                result += f"  Team {team_id}:\n"
                for phase, phase_times in times.items():
                    if phase_times:
                        avg = sum(phase_times) / len(phase_times)
                        total = sum(phase_times)
                        count = len(phase_times)
                        result += f"    {phase.capitalize()}: {avg:.2f} ms (average), {total:.2f} ms (total in {count} simulations)\n"
                result += f"    Total: {self.get_total_simulation_time(team_id):.2f} ms\n"

        return result

    def _get_error_type_name(self, error_type):
        """
        Converts error code to a descriptive name.
        
        Args:
            error_type: Error code
            
        Returns:
            Descriptive name of the error
        """
        error_names = {
            'invalid_unit': 'Invalid unit',
            'missing_target': 'Missing target',
            'invalid_move': 'Invalid movement',
            'invalid_attack': 'Invalid attack',
            'error': 'Unknown error'
        }
        return error_names.get(error_type, error_type)

    def get_state(self):
        """
        Returns a dictionary with all the current statistics.
        Useful for analysis without serializing the entire class.
        
        Returns:
            dict: Current statistics state
        """
        return {
            'winner_team': self.winner_team,
            'team_scores': self.team_scores.copy(),
            'game_turns': self.game_turns,
            'is_draw': self.is_draw,
            'simulation_times': self.simulation_times.copy(),
            'orders_log': self.orders_log.copy(),
            'orders_stats': self.orders_stats.copy(),
            'agent_turn_times': self.agent_turn_times.copy(),
            'agent_evaluations': self.agent_evaluations.copy()
        }

    def record_agent_turn_time(self, team_id, turn, time_ms):
        """
        Records the total processing time of the agent for a specific turn.
        
        Args:
            team_id: Team ID
            turn: Turn number
            time_ms: Time in milliseconds
        """
        if not self._enabled:
            return
        
        # Initialize structure if it doesn't exist
        if team_id not in self.agent_turn_times:
            self.agent_turn_times[team_id] = {}
        
        if turn not in self.agent_turn_times[team_id]:
            self.agent_turn_times[team_id][turn] = []
            
        # Record time
        self.agent_turn_times[team_id][turn].append(time_ms)

    def record_agent_evaluations(self, team_id: int, turn: int, count: int):
        """
        Records the number of "evaluations" performed by an agent in a turn.
        The definition of "evaluation" depends on the agent (MCTS iterations, EA/RHEA individuals, etc.).
        
        Args:
            team_id: Team ID
            turn: Turn number
            count: Number of evaluations performed
        """
        if not self._enabled:
            return
            
        # Only record if counter is greater than 0
        if count <= 0:
            return
            
        if team_id not in self.agent_evaluations:
            self.agent_evaluations[team_id] = {}
            
        # Store counter for this turn
        self.agent_evaluations[team_id][turn] = count


