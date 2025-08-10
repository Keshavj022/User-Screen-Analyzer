"""
Configuration management for Screen Analyzer.
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional
from pathlib import Path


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
    MAX_FILE_SIZE_MB: int = 500
    
    def __post_init__(self):
        """Initialize configuration after instantiation."""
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
    
    def _create_directories(self):
        """Create necessary output directories."""
        directories = [self.OUTPUT_DIR, self.FRAMES_DIR, self.AUDIO_DIR]
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)
    
    def validate(self) -> bool:
        """Validate configuration settings."""
        if not self.GOOGLE_APPLICATION_CREDENTIALS:
            raise ValueError("GOOGLE_APPLICATION_CREDENTIALS environment variable is required")
        
        if not self.GOOGLE_PROJECT_ID:
            raise ValueError("GOOGLE_PROJECT_ID environment variable is required")
        
        credentials_path = Path(self.GOOGLE_APPLICATION_CREDENTIALS)
        if not credentials_path.exists():
            raise FileNotFoundError(f"Google credentials file not found: {credentials_path}")
        
        return True
    
    @classmethod
    def from_env(cls) -> 'Config':
        """Create configuration from environment variables."""
        config = cls()
        config.validate()
        return config