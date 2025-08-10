"""
Configuration management for Screen Analyzer.
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional
from pathlib import Path

try:
    from dotenv import load_dotenv
    DOTENV_AVAILABLE = True
except ImportError:
    DOTENV_AVAILABLE = False


@dataclass
class Config:
    """Configuration settings for the Screen Analyzer application."""
    
    # Frame extraction settings
    FRAME_SAMPLE_RATE: float = 2.0  # Extract 1 frame every 2 seconds
    MAX_FRAMES_IN_MEMORY: int = 50
    CLEANUP_FRAMES_AFTER_PROCESSING: bool = True
    USE_LOW_MEMORY_MODE: bool = True
    
    # Google Cloud API configurations
    GOOGLE_APPLICATION_CREDENTIALS: Optional[str] = None
    GOOGLE_PROJECT_ID: Optional[str] = None
    
    # Audio processing settings
    AUDIO_SAMPLE_RATE: int = 16000
    AUDIO_SEGMENT_LENGTH: int = 60
    AUDIO_ENCODING: str = 'FLAC'
    
    # Language settings
    TARGET_LANGUAGE: str = 'en'
    SUPPORTED_LANGUAGES: List[str] = None
    
    # Content classification categories
    CONTENT_CATEGORIES: Dict[str, List[str]] = None
    
    # Model configurations
    GEMINI_MODEL: str = 'gemini-1.5-pro-latest'
    SPEECH_MODEL: str = 'latest_long'
    VISION_MODEL: str = 'latest'
    
    # Output directories
    OUTPUT_DIR: str = './analysis_output'
    FRAMES_DIR: str = './extracted_frames'
    AUDIO_DIR: str = './extracted_audio'
    
    # Processing limits
    MAX_VIDEO_DURATION: int = 7200  # 2 hours max
    MAX_FILE_SIZE_MB: int = 2048
    
    def __post_init__(self):
        """Initialize configuration after instantiation."""
        # Load .env file if available
        self._load_env_file()
        
        if self.GOOGLE_APPLICATION_CREDENTIALS is None:
            self.GOOGLE_APPLICATION_CREDENTIALS = os.getenv('GOOGLE_APPLICATION_CREDENTIALS')
        
        if self.GOOGLE_PROJECT_ID is None:
            self.GOOGLE_PROJECT_ID = os.getenv('GOOGLE_PROJECT_ID')
        
        if self.SUPPORTED_LANGUAGES is None:
            self.SUPPORTED_LANGUAGES = ['hi-IN', 'en-US', 'ta-IN', 'te-IN', 'bn-IN']
        
        if self.CONTENT_CATEGORIES is None:
            self.CONTENT_CATEGORIES = {
                'educational': ['study', 'tutorial', 'learning', 'knowledge', 'academic'],
                'entertainment': ['movie', 'music', 'game', 'social', 'video'],
                'productive': ['work', 'business', 'professional', 'document', 'email'],
                'social': ['chat', 'message', 'social_media', 'communication'],
                'news': ['news', 'current_events', 'politics', 'information'],
                'shopping': ['shopping', 'ecommerce', 'purchase', 'retail'],
                'other': []
            }
        
        # Create output directories
        self._create_directories()
    
    def _load_env_file(self):
        """Load environment variables from .env file if available."""
        if DOTENV_AVAILABLE:
            # Look for .env file in current directory and parent directories
            env_paths = [
                Path('.env'),
                Path(__file__).parent.parent.parent / '.env',  # Project root
                Path.cwd() / '.env'
            ]
            
            for env_path in env_paths:
                if env_path.exists():
                    load_dotenv(env_path)
                    print(f"Loaded environment variables from: {env_path}")
                    break
        else:
            print("Warning: python-dotenv not available. Please install it or set environment variables manually.")
    
    def _create_directories(self):
        """Create necessary output directories."""
        directories = [self.OUTPUT_DIR, self.FRAMES_DIR, self.AUDIO_DIR]
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)
    
    def validate(self) -> bool:
        """Validate configuration settings."""
        if not self.GOOGLE_APPLICATION_CREDENTIALS:
            raise ValueError(
                "GOOGLE_APPLICATION_CREDENTIALS environment variable is required.\n"
                "Please either:\n"
                "1. Set the environment variable: export GOOGLE_APPLICATION_CREDENTIALS=/path/to/credentials.json\n"
                "2. Create a .env file with: GOOGLE_APPLICATION_CREDENTIALS=/path/to/credentials.json\n"
                "3. Install python-dotenv: pip install python-dotenv"
            )
        
        if not self.GOOGLE_PROJECT_ID:
            raise ValueError(
                "GOOGLE_PROJECT_ID environment variable is required.\n"
                "Please either:\n"
                "1. Set the environment variable: export GOOGLE_PROJECT_ID=your-project-id\n"
                "2. Add to .env file: GOOGLE_PROJECT_ID=your-project-id"
            )
        
        credentials_path = Path(self.GOOGLE_APPLICATION_CREDENTIALS)
        if not credentials_path.exists():
            raise FileNotFoundError(
                f"Google credentials file not found: {credentials_path}\n"
                "Please ensure:\n"
                "1. The file path is correct\n"
                "2. The file exists and is readable\n"
                "3. You have downloaded the service account key from Google Cloud Console"
            )
        
        return True
    
    @classmethod
    def from_env(cls) -> 'Config':
        """Create configuration from environment variables."""
        # Ensure .env file is loaded before creating config
        cls._load_env_file_static()
        
        config = cls()
        config.validate()
        return config
    
    @staticmethod
    def _load_env_file_static():
        """Static method to load .env file."""
        if DOTENV_AVAILABLE:
            # Look for .env file in current directory and parent directories
            env_paths = [
                Path('.env'),
                Path(__file__).parent.parent.parent / '.env',  # Project root
                Path.cwd() / '.env'
            ]
            
            for env_path in env_paths:
                if env_path.exists():
                    load_dotenv(env_path)
                    print(f"Loaded environment variables from: {env_path}")
                    return
        else:
            print("Warning: python-dotenv not available. Please install it or set environment variables manually.")