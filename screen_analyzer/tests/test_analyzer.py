"""
Tests for the main ScreenAnalyzer class.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path

from screen_analyzer.core.analyzer import ScreenAnalyzer
from screen_analyzer.config.settings import Config
from screen_analyzer.utils.exceptions import ScreenAnalyzerError, MediaProcessingError


class TestScreenAnalyzer:
    """Test cases for ScreenAnalyzer."""
    
    @pytest.fixture
    def mock_config(self):
        """Mock configuration for testing."""
        config = Mock(spec=Config)
        config.MAX_FRAMES_IN_MEMORY = 10
        config.OUTPUT_DIR = "./test_output"
        config.FRAMES_DIR = "./test_frames"
        config.AUDIO_DIR = "./test_audio"
        return config
    
    @pytest.fixture
    def analyzer(self, mock_config):
        """Create analyzer instance for testing."""
        with patch.multiple(
            'screen_analyzer.core.analyzer',
            MediaProcessor=Mock(),
            SpeechService=Mock(),
            VisionService=Mock(),
            GeminiService=Mock()
        ):
            return ScreenAnalyzer(mock_config)
    
    def test_initialization(self, mock_config):
        """Test analyzer initialization."""
        with patch.multiple(
            'screen_analyzer.core.analyzer',
            MediaProcessor=Mock(),
            SpeechService=Mock(),
            VisionService=Mock(),
            GeminiService=Mock()
        ):
            analyzer = ScreenAnalyzer(mock_config)
            assert analyzer.config == mock_config
            assert analyzer.media_processor is not None
    
    def test_analyze_video_invalid_file(self, analyzer):
        """Test analysis with invalid video file."""
        analyzer.media_processor.validate_media_file.return_value = (False, "Invalid file")
        
        with pytest.raises(MediaProcessingError):
            analyzer.analyze_video("nonexistent.mp4")
    
    @patch('screen_analyzer.core.analyzer.Path')
    def test_analyze_video_success(self, mock_path, analyzer):
        """Test successful video analysis."""
        # Mock path
        mock_video_path = Mock()
        mock_path.return_value = mock_video_path
        
        # Mock validation
        analyzer.media_processor.validate_media_file.return_value = (True, "")
        
        # Mock video info
        video_info = {
            'file_path': 'test.mp4',
            'duration': 60.0,
            'duration_formatted': '00:01:00',
            'width': 1920,
            'height': 1080,
            'file_size_mb': 10.0
        }
        analyzer.media_processor.extract_video_info.return_value = video_info
        
        # Mock frame extraction
        import pandas as pd
        frames_df = pd.DataFrame([
            {'timestamp': 0.0, 'timestamp_formatted': '00:00:00', 'frame_path': 'frame1.jpg'},
            {'timestamp': 2.0, 'timestamp_formatted': '00:00:02', 'frame_path': 'frame2.jpg'}
        ])
        analyzer.media_processor.extract_frames.return_value = frames_df
        
        # Mock audio processing
        analyzer._process_audio = Mock(return_value=None)
        
        # Mock visual analysis
        analyzer._analyze_visual_content = Mock(return_value=[])
        
        # Mock timeline creation
        analyzer._create_timeline = Mock(return_value=[])
        
        # Mock insights generation
        mock_insights = {'summary': {'summary': {'primary_activity': 'test'}}, 'key_findings': []}
        analyzer._generate_insights = Mock(return_value=mock_insights)
        
        # Mock report generation
        analyzer._generate_reports = Mock(return_value={'json_report': 'test.json'})
        
        # Mock cleanup
        analyzer.media_processor.cleanup_temporary_files = Mock()
        
        # Run analysis
        results = analyzer.analyze_video("test.mp4")
        
        # Verify results
        assert 'analysis_metadata' in results
        assert 'video_info' in results
        assert results['video_info'] == video_info
        assert 'insights' in results
    
    def test_process_audio_no_service(self, analyzer):
        """Test audio processing when service is not available."""
        analyzer.speech_service = None
        result = analyzer._process_audio(Path("test.mp4"))
        assert result is None
    
    def test_analyze_visual_content_no_service(self, analyzer):
        """Test visual analysis when service is not available."""
        analyzer.vision_service = None
        import pandas as pd
        frames_df = pd.DataFrame()
        
        result = analyzer._analyze_visual_content(frames_df)
        assert result == []
    
    def test_generate_insights_no_service(self, analyzer):
        """Test insight generation when Gemini service is not available."""
        analyzer.gemini_service = None
        
        timeline_data = []
        audio_info = None
        video_info = {'duration_formatted': '00:01:00'}
        
        result = analyzer._generate_insights(timeline_data, audio_info, video_info)
        
        assert 'patterns' in result
        assert 'summary' in result
        assert 'recommendations' in result
    
    def test_services_status(self, analyzer):
        """Test service status reporting."""
        status = analyzer._get_services_status()
        
        assert 'speech_service' in status
        assert 'vision_service' in status
        assert 'gemini_service' in status
        assert 'media_processor' in status
        assert isinstance(status['media_processor'], bool)