"""
Configuration file for Warbringers project.
Defines paths and other global configurations.
"""
import sys
from pathlib import Path

# Get the project root
PROJECT_ROOT = Path(__file__).parent.absolute()

# Define data directory
DATA_DIR = PROJECT_ROOT / "data"
if not DATA_DIR.exists():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

# Define output directory
OUTPUT_DIR = PROJECT_ROOT / "out"
if not OUTPUT_DIR.exists():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Define experiments directory inside output directory
EXPERIMENTS_DIR = OUTPUT_DIR / "experiments"
if not EXPERIMENTS_DIR.exists():
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)

# Add root directory to path
sys.path.insert(0, str(PROJECT_ROOT))

# Ensure that directories exist
def ensure_directories():
    """Crear los directorios de salida si no existen"""
    OUTPUT_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)
    EXPERIMENTS_DIR.mkdir(exist_ok=True)

# Create needed directories
ensure_directories()