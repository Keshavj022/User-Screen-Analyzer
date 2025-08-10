# Screen Analyzer

A professional-grade system for analyzing screen recordings using Google AI services. This tool provides comprehensive analysis including OCR, visual understanding, speech-to-text, and intelligent report generation.

## Features

### Core Capabilities
- **Video Frame Analysis**: Extract and analyze frames from screen recordings
- **Optical Character Recognition (OCR)**: Extract text from screens using Google Cloud Vision AI
- **Speech-to-Text**: Transcribe audio content using Google Cloud Speech-to-Text
- **Visual Understanding**: Identify objects, labels, and content categories
- **Multi-language Support**: Automatic language detection and translation
- **AI-Powered Insights**: Generate intelligent insights using Google Gemini
- **Comprehensive Reports**: JSON and text-based analysis reports

### Supported Features
- **Content Classification**: Educational, entertainment, productive, social, news, shopping
- **Language Processing**: Hindi, English, Tamil, Telugu, Bengali, and more
- **Audio Analysis**: Segment-based transcription with confidence scoring
- **Memory Optimization**: Batch processing for large videos
- **Error Handling**: Robust error handling and fallback mechanisms

## Architecture

```
screen_analyzer/
├── config/           # Configuration management
├── core/            # Main analysis components
├── services/        # Google AI service integrations
├── utils/           # Utilities and error handling
└── tests/           # Test suite
```

### Service Components
- **VisionService**: Google Cloud Vision AI for OCR and image analysis
- **SpeechService**: Google Cloud Speech-to-Text for audio transcription
- **GeminiService**: Google Gemini AI for insights and report generation
- **MediaProcessor**: Video and audio processing utilities

## Prerequisites

### System Requirements
- Python 3.8 or higher
- FFmpeg (for audio processing)
- Google Cloud Project with enabled APIs

### Required Google Cloud APIs
1. **Cloud Vision API** - For OCR and image analysis
2. **Cloud Speech-to-Text API** - For audio transcription
3. **Cloud Translation API** - For multi-language support
4. **Vertex AI API** - For Google Gemini access

### API Keys and Credentials
- Google Cloud Service Account JSON file
- Google Gemini API key

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/your-org/screen-analyzer.git
cd screen-analyzer
```

### 2. Install Dependencies
```bash
# Install core dependencies
pip install -r requirements.txt

# Install with optional features
pip install -e ".[audio,gpu]"

# Development installation
pip install -e ".[dev]"
```

### 3. Install System Dependencies
```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt update
sudo apt install ffmpeg

# Windows
# Download from https://ffmpeg.org/download.html
```

## Configuration

### 1. Environment Variables

#### Option A: Using .env File (Recommended)
Create a `.env` file in the project root directory:

```bash
# Copy the example file
cp .env.example .env

# Edit the .env file with your credentials
GOOGLE_APPLICATION_CREDENTIALS=/absolute/path/to/your/service-account.json
GOOGLE_PROJECT_ID=your-google-cloud-project-id
GOOGLE_GEMINI_API_KEY=your-gemini-api-key-here
```

**Important Notes:**
- Use **absolute paths** for `GOOGLE_APPLICATION_CREDENTIALS`
- The `.env` file should be in the same directory as `main.py`
- Ensure `python-dotenv` is installed: `pip install python-dotenv`

#### Option B: System Environment Variables
```bash
export GOOGLE_APPLICATION_CREDENTIALS="/absolute/path/to/service-account.json"
export GOOGLE_PROJECT_ID="your-google-cloud-project-id"
export GOOGLE_GEMINI_API_KEY="your-gemini-api-key"
```

#### Troubleshooting Environment Variables
If you get `GOOGLE_APPLICATION_CREDENTIALS environment variable is required`:

1. **Check .env file location**: Must be in project root (same directory as `main.py`)
2. **Use absolute paths**: `GOOGLE_APPLICATION_CREDENTIALS=/Users/yourusername/path/to/credentials.json`
3. **Install python-dotenv**: `pip install python-dotenv`
4. **Verify file exists**: `ls -la /path/to/your/credentials.json`
5. **Check file permissions**: `chmod 600 /path/to/credentials.json`

### 2. Google Cloud Setup

#### Create Service Account
```bash
# Create service account
gcloud iam service-accounts create screen-analyzer \
    --description="Screen Analyzer Service Account" \
    --display-name="Screen Analyzer"

# Grant necessary permissions
gcloud projects add-iam-policy-binding YOUR_PROJECT_ID \
    --member="serviceAccount:screen-analyzer@YOUR_PROJECT_ID.iam.gserviceaccount.com" \
    --role="roles/cloudtranslate.user"

gcloud projects add-iam-policy-binding YOUR_PROJECT_ID \
    --member="serviceAccount:screen-analyzer@YOUR_PROJECT_ID.iam.gserviceaccount.com" \
    --role="roles/speech.client"

gcloud projects add-iam-policy-binding YOUR_PROJECT_ID \
    --member="serviceAccount:screen-analyzer@YOUR_PROJECT_ID.iam.gserviceaccount.com" \
    --role="roles/vision.imageAnnotator"

# Create and download key
gcloud iam service-accounts keys create screen-analyzer-key.json \
    --iam-account=screen-analyzer@YOUR_PROJECT_ID.iam.gserviceaccount.com
```

#### Enable Required APIs
```bash
gcloud services enable vision.googleapis.com
gcloud services enable speech.googleapis.com
gcloud services enable translate.googleapis.com
gcloud services enable aiplatform.googleapis.com
```

### 3. Get Google Gemini API Key
1. Visit [Google AI Studio](https://makersuite.google.com/)
2. Create a new API key
3. Add the key to your environment variables

## Usage

### Command Line Interface

#### Basic Usage
```bash
# Analyze a video file
python main.py video.mp4

# Specify custom output directory
python main.py video.mp4 --output-dir ./results

# Enable verbose logging
python main.py video.mp4 --verbose

# Validate video file only
python main.py video.mp4 --validate-only
```

### Python API

#### Basic Analysis
```python
from screen_analyzer import ScreenAnalyzer, Config

# Initialize with default configuration
config = Config.from_env()
analyzer = ScreenAnalyzer(config)

# Analyze video
results = analyzer.analyze_video("path/to/video.mp4")

# Access results
print(f"Duration: {results['video_info']['duration_formatted']}")
print(f"Primary Activity: {results['insights']['summary']['summary']['primary_activity']}")
```

#### Advanced Configuration
```python
from screen_analyzer import Config

# Custom configuration
config = Config()
config.FRAME_SAMPLE_RATE = 1.0  # Extract 1 frame per second
config.MAX_FRAMES_IN_MEMORY = 100
config.AUDIO_SEGMENT_LENGTH = 30  # 30-second segments

analyzer = ScreenAnalyzer(config)
results = analyzer.analyze_video("video.mp4")
```

### Output Structure

#### Analysis Results
```python
{
    "analysis_metadata": {
        "analyzed_at": "2024-01-15T10:30:00",
        "video_file": "/path/to/video.mp4",
        "analyzer_version": "1.0.0",
        "services_used": {...}
    },
    "video_info": {
        "duration": 120.5,
        "width": 1920,
        "height": 1080,
        "fps": 30.0,
        ...
    },
    "audio_analysis": {
        "combined_text": "transcribed speech...",
        "primary_language": "en",
        "successful_segments": 4,
        ...
    },
    "visual_analysis": {
        "total_frames": 60,
        "frames_with_text": 45,
        "primary_language": "en",
        "content_categories": {...}
    },
    "insights": {
        "patterns": {...},
        "summary": {...},
        "recommendations": [...],
        "key_findings": [...]
    },
    "timeline": [...],  # Detailed timeline data
    "output_files": {
        "json_report": "/path/to/report.json",
        "text_report": "/path/to/report.txt"
    }
}
```

## Configuration Options

### Core Settings
```python
class Config:
    # Frame extraction
    FRAME_SAMPLE_RATE: float = 2.0  # seconds between frames
    MAX_FRAMES_IN_MEMORY: int = 50  # batch size
    
    # Audio processing  
    AUDIO_SAMPLE_RATE: int = 16000  # Hz
    AUDIO_SEGMENT_LENGTH: int = 60  # seconds
    
    # Content categories
    CONTENT_CATEGORIES: Dict[str, List[str]] = {
        'educational': ['study', 'tutorial', 'learning'],
        'entertainment': ['movie', 'music', 'game'],
        # ...
    }
    
    # Processing limits
    MAX_VIDEO_DURATION: int = 7200  # 2 hours
    MAX_FILE_SIZE_MB: int = 500
```

## Error Handling

The system includes comprehensive error handling:

```python
from screen_analyzer.utils.exceptions import (
    ScreenAnalyzerError,
    MediaProcessingError,
    APIError,
    ConfigurationError
)

try:
    results = analyzer.analyze_video("video.mp4")
except MediaProcessingError as e:
    print(f"Media processing failed: {e}")
except APIError as e:
    print(f"API call failed: {e}")
except ConfigurationError as e:
    print(f"Configuration error: {e}")
```

## Development

### Running Tests
```bash
# Install development dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run with coverage
pytest --cov=screen_analyzer

# Run specific test
pytest tests/test_analyzer.py
```

### Code Quality
```bash
# Format code
black screen_analyzer/

# Lint code
flake8 screen_analyzer/

# Type checking
mypy screen_analyzer/
```

### Project Structure
```
screen_analyzer/
├── __init__.py              # Package initialization
├── config/
│   ├── __init__.py
│   └── settings.py          # Configuration management
├── core/
│   ├── __init__.py
│   ├── analyzer.py          # Main analyzer orchestration
│   └── processor.py         # Media processing utilities
├── services/
│   ├── __init__.py
│   ├── speech_service.py    # Google Speech-to-Text
│   ├── vision_service.py    # Google Vision AI  
│   └── gemini_service.py    # Google Gemini AI
└── utils/
    ├── __init__.py
    ├── exceptions.py        # Custom exceptions
    └── logger.py           # Logging utilities
```

## Performance Optimization

### Memory Management
- Batch processing of frames
- Automatic cleanup of temporary files
- Configurable memory limits
- Frame-to-disk storage for large videos

### Processing Speed
- Parallel API calls where possible
- Efficient frame sampling
- Audio segmentation for better processing
- Optimized image processing

### Cost Optimization
- Configurable API usage limits
- Batch processing to reduce API calls
- Intelligent frame sampling
- Fallback mechanisms for API failures

## Troubleshooting

### Common Issues

#### Environment Variable Errors
**Error**: `GOOGLE_APPLICATION_CREDENTIALS environment variable is required`

**Solutions**:
```bash
# 1. Verify .env file exists and location
ls -la .env  # Should be in project root

# 2. Check .env file contents
cat .env  # Should contain your credentials

# 3. Verify absolute paths
GOOGLE_APPLICATION_CREDENTIALS=/Users/yourusername/Downloads/service-account.json

# 4. Install python-dotenv
pip install python-dotenv

# 5. Test environment loading
python -c "from dotenv import load_dotenv; load_dotenv(); import os; print(os.getenv('GOOGLE_APPLICATION_CREDENTIALS'))"
```

#### Authentication Errors
```bash
# Verify credentials
gcloud auth list
gcloud config list

# Test API access
gcloud services list --enabled

# Verify service account permissions
gcloud projects get-iam-policy YOUR_PROJECT_ID
```

#### Memory Issues
```python
# Reduce batch size
config.MAX_FRAMES_IN_MEMORY = 25

# Enable cleanup
config.CLEANUP_FRAMES_AFTER_PROCESSING = True
```

#### API Quota Exceeded
- Check quotas in Google Cloud Console
- Implement exponential backoff
- Use batch processing to reduce calls

#### File Path Issues
**Error**: `Google credentials file not found`

**Solutions**:
- Use absolute paths: `/Users/username/path/to/file.json`
- Verify file exists: `ls -la /path/to/credentials.json`
- Check file permissions: `chmod 600 /path/to/credentials.json`

### Logging
```python
# Enable debug logging
import logging
from screen_analyzer.utils.logger import logger

logger.setLevel(logging.DEBUG)
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Support

- **Documentation**: [Full documentation](https://docs.screenanalyzer.com)
- **Issues**: [GitHub Issues](https://github.com/your-org/screen-analyzer/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-org/screen-analyzer/discussions)

## Acknowledgments

- Google Cloud AI Platform for providing powerful AI services
- OpenCV community for computer vision utilities
- FFmpeg for media processing capabilities