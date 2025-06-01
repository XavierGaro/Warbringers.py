from warbringers.agents import GreedyAgent
from warbringers.agents.biased_random_agent import BiasedRandomAgent
from warbringers.combat.combat_manager import CombatManager
from warbringers.core.board import Board
from warbringers.core.forward_model import ForwardModel
from warbringers.core.game_manager import GameManager
from warbringers.core.player import Player
from warbringers.rules.army_manager import ArmyManager
from warbringers.utils.game_stats import GameStats
from warbringers.visualization.board_renderer_ascii import BoardRendererAscii

# Load board
board = Board.load_from_json("../data/board_symmetrical.json", renderer=BoardRendererAscii())

# Load army lists
army_manager = ArmyManager()
army_manager.load_faction_units_from_json("../data/army_index_elves.json")

army_list_1 = army_manager.load_army_list_from_json("../data/army_list_elves2.json")
army_list_2 = army_manager.load_army_list_from_json("../data/army_list_elves2.json")
agent1 = BiasedRandomAgent()
agent2 = GreedyAgent()

# Create players with agents
p1 = Player(army_list_1, 0, agent=agent1)
p2 = Player(army_list_2, 1, agent=agent2)

# Create warbringers components
stats_collector = GameStats()
combat_manager = CombatManager()
forward_model = ForwardModel(combat_manager=combat_manager)

# Create GameManager
game = GameManager([p1, p2], board, forward_model=forward_model, stats_collector=stats_collector)

# Run the simulation
game_summary = game.play_game()
