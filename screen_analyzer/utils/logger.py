"""
Logging utilities for Screen Analyzer.
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime


class Logger:
    """Centralized logging for the Screen Analyzer application."""
    
    _instance: Optional['Logger'] = None
    _logger: Optional[logging.Logger] = None
    
    def __new__(cls) -> 'Logger':
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, name: str = "screen_analyzer", level: int = logging.INFO):
        if self._logger is None:
            self._setup_logger(name, level)
    
    def _setup_logger(self, name: str, level: int) -> None:
        """Setup the logger with appropriate handlers and formatting."""
        self._logger = logging.getLogger(name)
        self._logger.setLevel(level)
        
        # Avoid duplicate handlers
        if not self._logger.handlers:
            # Console handler
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(level)
            
            # File handler
            log_file = Path("logs") / f"screen_analyzer_{datetime.now().strftime('%Y%m%d')}.log"
            log_file.parent.mkdir(exist_ok=True)
            
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(logging.DEBUG)
            
            # Formatter
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
            )
            
            console_handler.setFormatter(formatter)
            file_handler.setFormatter(formatter)
            
            self._logger.addHandler(console_handler)
            self._logger.addHandler(file_handler)
    
    def get_logger(self) -> logging.Logger:
        """Get the logger instance."""
        return self._logger
    
    def debug(self, message: str) -> None:
        """Log debug message."""
        self._logger.debug(message)
    
    def info(self, message: str) -> None:
        """Log info message."""
        self._logger.info(message)
    
    def warning(self, message: str) -> None:
        """Log warning message."""
        self._logger.warning(message)
    
    def error(self, message: str, exc_info: bool = False) -> None:
        """Log error message."""
        self._logger.error(message, exc_info=exc_info)
    
    def critical(self, message: str, exc_info: bool = False) -> None:
        """Log critical message."""
        self._logger.critical(message, exc_info=exc_info)


# Global logger instance
logger = Logger().get_logger()