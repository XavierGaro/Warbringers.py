from abc import ABC, abstractmethod

from warbringers.core.models import Movement


class BoardRenderer(ABC):
    """
    Abstract base class for board renderers.
    
    This architecture allows implementing different board visualizations,
    such as ASCII in console, images with PIL/Pillow, or even integrations with
    graphics engines like Pygame or web interfaces.
    """
    
    @abstractmethod
    def render_board(self, board) -> None:
        """
        Renders the complete board, including terrain and units.
        
        Args:
            board: Instance of the board to render
        """
        pass
    
    @abstractmethod
    def render_terrain(self, board, show_grid: bool = False) -> None:
        """
        Renders only the terrain of the board without units.
        
        Args:
            board: Instance of the board to render
            show_grid: If True, shows a grid to facilitate visualization
        """
        pass
    
    def get_movement_symbol(self, movement_type: Movement) -> str:
        """
        Returns the symbol corresponding to the movement type.
        
        Args:
            movement_type: Type of movement (HALT, MOVE, MARCH, CHARGE)
            
        Returns:
            A string character representing the movement type
        """
        movement_symbols = {
            Movement.HALT: "■",    # Square for halt (not visible, because we will render units instead
            Movement.MOVE: "·",    # Dot for normal movement
            Movement.MARCH: "»",   # Double arrow for march
            Movement.CHARGE: "→"   # Arrow for charge
        }
        
        return movement_symbols.get(movement_type, "?")



"""
Possible future implementations:

class BoardRendererPIL(BoardRenderer):
    '''
    Implementation that generates board images using PIL/Pillow.
    
    Advantages:
   - High quality images that can be saved
   - Possibility to use sprites and more elaborate graphics
   - Perfect for generating visual history of the warbringers
    
    This class could:
    1. Load sprites for terrain and units
    2. Compose an image of the current board state
    3. Save images or create animated GIFs
    '''
    pass

class BoardRendererPygame(BoardRenderer):
    '''
    Interactive implementation using Pygame.
    
    Advantages:
   - Real-time and interactive visualization
   - Animations for movements and combats
   - User interface to interact with the warbringers
    
    This class could:
    1. Maintain an updated Pygame window
    2. Respond to user events
    3. Show movement/combat animations
    '''
    pass
"""