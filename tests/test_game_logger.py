import tempfile
import unittest
from pathlib import Path

from warbringers.utils.game_logger import GameLogger, LogLevel


class TestGameLogger(unittest.TestCase):
    """Tests for the warbringers logging system."""
    
    def setUp(self):
        """Initial setup for each test."""
        # Save current configuration
        self.original_log_level = GameLogger.get_log_level()
        self.original_silent_mode = GameLogger.is_silent()
        
        # Set log level for tests
        GameLogger.set_log_level(LogLevel.NORMAL)
        GameLogger.set_silent_mode(False)
    
    def tearDown(self):
        """Cleanup after each test."""
        # Restore original configuration
        GameLogger.set_log_level(self.original_log_level)
        GameLogger.set_silent_mode(self.original_silent_mode)
        
        # Close log file if open
        GameLogger.close_log_file()
    
    def test_log_file_creation(self):
        """Test that a log file is created correctly."""
        # Use a temporary directory for the test
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = Path(temp_dir) / "test_log.txt"
            
            # Set log file
            GameLogger.set_log_file(str(log_file))
            
            # Write some messages
            GameLogger.info("Test message 1")
            GameLogger.warning("Test warning")
            GameLogger.error("Test error")
            
            # Close the file
            GameLogger.close_log_file()
            
            # Verify that the file exists
            self.assertTrue(log_file.exists(), "The log file was not created")
            
            # Verify that the file contains the messages
            with open(log_file, 'r', encoding='utf-8') as f:
                content = f.read()
                self.assertIn("Test message 1", content)
                self.assertIn("Test warning", content)
                self.assertIn("Test error", content)
    
    def test_multiple_log_files(self):
        """Test the creation of multiple log files in sequence."""
        # Use a temporary directory for the test
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create and write to the first file
            log_file1 = Path(temp_dir) / "log1.txt"
            GameLogger.set_log_file(str(log_file1))
            GameLogger.info("File 1 - Message 1")
            GameLogger.info("File 1 - Message 2")
            GameLogger.close_log_file()
            
            # Create and write to the second file
            log_file2 = Path(temp_dir) / "log2.txt"
            GameLogger.set_log_file(str(log_file2))
            GameLogger.info("File 2 - Message 1")
            GameLogger.info("File 2 - Message 2")
            GameLogger.close_log_file()
            
            # Verify that both files exist
            self.assertTrue(log_file1.exists(), "The first log file was not created")
            self.assertTrue(log_file2.exists(), "The second log file was not created")
            
            # Verify that each file contains only its messages
            with open(log_file1, 'r', encoding='utf-8') as f:
                content = f.read()
                self.assertIn("File 1 - Message 1", content)
                self.assertIn("File 1 - Message 2", content)
                self.assertNotIn("File 2", content)
            
            with open(log_file2, 'r', encoding='utf-8') as f:
                content = f.read()
                self.assertIn("File 2 - Message 1", content)
                self.assertIn("File 2 - Message 2", content)
                self.assertNotIn("File 1", content)
    
    def test_silent_mode_with_log_file(self):
        """Test that silent mode does not affect writing to file."""
        # Use a temporary directory for the test
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = Path(temp_dir) / "silent_log.txt"
            
            # Set silent mode and log file
            GameLogger.set_silent_mode(True)
            GameLogger.set_log_file(str(log_file))
            
            # Write some messages
            GameLogger.info("Message in silent mode")
            GameLogger.warning("Warning in silent mode")
            
            # Close the file
            GameLogger.close_log_file()
            
            # Verify that the file exists and contains the messages
            self.assertTrue(log_file.exists(), "The log file was not created in silent mode")
            
            with open(log_file, 'r', encoding='utf-8') as f:
                content = f.read()
                self.assertIn("Message in silent mode", content)
                self.assertIn("Warning in silent mode", content)
    
    def test_log_directory_creation(self):
        """Test that required directories are created automatically."""
        # Use a temporary directory for the test
        with tempfile.TemporaryDirectory() as temp_dir:
            # Path with subdirectories that don't exist
            nested_path = Path(temp_dir) / "logs" / "nested" / "test_log.txt"
            
            # Set log file in nested path
            GameLogger.set_log_file(str(nested_path))
            
            # Write a message and close
            GameLogger.info("Directory creation test")
            GameLogger.close_log_file()
            
            # Verify that directories and file have been created
            self.assertTrue(nested_path.exists(), "Required directories were not created")


if __name__ == '__main__':
    unittest.main() 