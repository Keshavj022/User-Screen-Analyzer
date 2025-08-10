"""
Tests for configuration management.
"""

import pytest
import os
import tempfile
from pathlib import Path
from unittest.mock import patch, Mock

from screen_analyzer.config.settings import Config
from screen_analyzer.utils.exceptions import ConfigurationError


class TestConfig:
    """Test cases for Config class."""
    
    def test_default_initialization(self):
        """Test default config initialization."""
        config = Config()
        
        assert config.FRAME_SAMPLE_RATE == 2.0
        assert config.MAX_FRAMES_IN_MEMORY == 50
        assert config.AUDIO_SAMPLE_RATE == 16000
        assert config.TARGET_LANGUAGE == 'en'
        assert config.GEMINI_MODEL == 'gemini-1.5-pro-latest'
    
    def test_post_init(self):
        """Test post-initialization setup."""
        with patch.dict(os.environ, {
            'GOOGLE_APPLICATION_CREDENTIALS': '/test/path/creds.json',
            'GOOGLE_PROJECT_ID': 'test-project'
        }):
            config = Config()
            
            assert config.GOOGLE_APPLICATION_CREDENTIALS == '/test/path/creds.json'
            assert config.GOOGLE_PROJECT_ID == 'test-project'
            assert config.SUPPORTED_LANGUAGES is not None
            assert config.CONTENT_CATEGORIES is not None
    
    def test_content_categories_default(self):
        """Test default content categories."""
        config = Config()
        
        assert 'educational' in config.CONTENT_CATEGORIES
        assert 'entertainment' in config.CONTENT_CATEGORIES
        assert 'productive' in config.CONTENT_CATEGORIES
        assert isinstance(config.CONTENT_CATEGORIES['educational'], list)
    
    def test_supported_languages_default(self):
        """Test default supported languages."""
        config = Config()
        
        assert 'hi-IN' in config.SUPPORTED_LANGUAGES
        assert 'en-US' in config.SUPPORTED_LANGUAGES
        assert len(config.SUPPORTED_LANGUAGES) >= 2
    
    @patch('screen_analyzer.config.settings.Path.mkdir')
    def test_create_directories(self, mock_mkdir):
        """Test directory creation."""
        config = Config()
        config._create_directories()
        
        # Should call mkdir for each output directory
        assert mock_mkdir.call_count >= 3
    
    def test_validate_missing_credentials(self):
        """Test validation with missing credentials."""
        config = Config()
        config.GOOGLE_APPLICATION_CREDENTIALS = None
        
        with pytest.raises(ValueError, match="GOOGLE_APPLICATION_CREDENTIALS"):
            config.validate()
    
    def test_validate_missing_project_id(self):
        """Test validation with missing project ID."""
        config = Config()
        config.GOOGLE_APPLICATION_CREDENTIALS = '/test/path'
        config.GOOGLE_PROJECT_ID = None
        
        with pytest.raises(ValueError, match="GOOGLE_PROJECT_ID"):
            config.validate()
    
    def test_validate_missing_credentials_file(self):
        """Test validation with non-existent credentials file."""
        config = Config()
        config.GOOGLE_APPLICATION_CREDENTIALS = '/nonexistent/path/creds.json'
        config.GOOGLE_PROJECT_ID = 'test-project'
        
        with pytest.raises(FileNotFoundError):
            config.validate()
    
    def test_validate_success(self):
        """Test successful validation."""
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as tmp:
            tmp.write(b'{"test": "credentials"}')
            tmp.flush()
            
            try:
                config = Config()
                config.GOOGLE_APPLICATION_CREDENTIALS = tmp.name
                config.GOOGLE_PROJECT_ID = 'test-project'
                
                assert config.validate() is True
            finally:
                os.unlink(tmp.name)
    
    @patch.dict(os.environ, {
        'GOOGLE_APPLICATION_CREDENTIALS': '/test/creds.json',
        'GOOGLE_PROJECT_ID': 'test-project'
    })
    @patch('screen_analyzer.config.settings.Path.exists')
    def test_from_env(self, mock_exists):
        """Test creating config from environment."""
        mock_exists.return_value = True
        
        config = Config.from_env()
        
        assert config.GOOGLE_APPLICATION_CREDENTIALS == '/test/creds.json'
        assert config.GOOGLE_PROJECT_ID == 'test-project'
    
    def test_custom_values(self):
        """Test config with custom values."""
        config = Config(
            FRAME_SAMPLE_RATE=1.0,
            MAX_FRAMES_IN_MEMORY=25,
            AUDIO_SAMPLE_RATE=22050
        )
        
        assert config.FRAME_SAMPLE_RATE == 1.0
        assert config.MAX_FRAMES_IN_MEMORY == 25
        assert config.AUDIO_SAMPLE_RATE == 22050