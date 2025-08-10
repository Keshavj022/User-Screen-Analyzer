#!/usr/bin/env python3
"""
Main entry point for Screen Analyzer application.
"""

import sys
import argparse
from pathlib import Path
from typing import Optional

# Load environment variables early
try:
    from dotenv import load_dotenv
    # Look for .env file in current directory
    env_paths = [Path('.env'), Path.cwd() / '.env']
    for env_path in env_paths:
        if env_path.exists():
            load_dotenv(env_path)
            break
except ImportError:
    pass

from screen_analyzer import ScreenAnalyzer, Config
from screen_analyzer.utils.exceptions import ScreenAnalyzerError
from screen_analyzer.utils.logger import logger


def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(
        description="Analyze screen recordings using Google AI services",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py video.mp4
  python main.py /path/to/recording.mov --output-dir ./results
  python main.py video.mp4 --config custom_config.yaml

Environment Variables Required:
  GOOGLE_APPLICATION_CREDENTIALS - Path to Google Cloud service account JSON
  GOOGLE_PROJECT_ID - Google Cloud project ID  
  GOOGLE_GEMINI_API_KEY - Google Gemini API key
        """
    )
    
    parser.add_argument(
        "video_path",
        help="Path to video file to analyze"
    )
    
    parser.add_argument(
        "--output-dir",
        help="Output directory for analysis results",
        default="./analysis_output"
    )
    
    parser.add_argument(
        "--config",
        help="Path to configuration file",
        default=None
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate the video file without processing"
    )
    
    args = parser.parse_args()
    
    # Setup logging level
    if args.verbose:
        import logging
        logger.setLevel(logging.DEBUG)
    
    try:
        # Initialize configuration
        config = Config.from_env()
        config.OUTPUT_DIR = args.output_dir
        
        # Validate configuration
        config.validate()
        
        # Initialize analyzer
        analyzer = ScreenAnalyzer(config)
        
        # Validate video file
        video_path = Path(args.video_path)
        if not video_path.exists():
            logger.error(f"Video file not found: {video_path}")
            sys.exit(1)
        
        is_valid, error_msg = analyzer.media_processor.validate_media_file(video_path)
        if not is_valid:
            logger.error(f"Invalid video file: {error_msg}")
            sys.exit(1)
        
        logger.info(f"Video file validation successful: {video_path}")
        
        if args.validate_only:
            print(f"Video file is valid: {video_path}")
            return
        
        # Perform analysis
        logger.info(f"Starting analysis of: {video_path}")
        results = analyzer.analyze_video(video_path)
        
        # Print summary
        print_analysis_summary(results)
        
        logger.info("Analysis completed successfully!")
        
    except KeyboardInterrupt:
        logger.info("Analysis interrupted by user")
        sys.exit(1)
    except ScreenAnalyzerError as e:
        logger.error(f"Analysis failed: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        sys.exit(1)


def print_analysis_summary(results: dict) -> None:
    """Print analysis summary to console."""
    print("\n" + "="*70)
    print("SCREEN ANALYSIS SUMMARY")
    print("="*70)
    
    # Video info
    video_info = results.get('video_info', {})
    print(f"Video File: {video_info.get('file_path', 'Unknown')}")
    print(f"Duration: {video_info.get('duration_formatted', 'Unknown')}")
    print(f"Resolution: {video_info.get('width', 0)}x{video_info.get('height', 0)}")
    print(f"File Size: {video_info.get('file_size_mb', 0):.1f} MB")
    
    # Analysis stats
    stats = results.get('statistics', {})
    processing_stats = stats.get('processing', {})
    content_stats = stats.get('content', {})
    
    print(f"\nFrames Processed: {processing_stats.get('total_frames', 0)}")
    print(f"Frames with Text: {processing_stats.get('frames_with_text', 0)}")
    print(f"Audio Segments: {processing_stats.get('successful_audio_segments', 0)}/{processing_stats.get('audio_segments', 0)}")
    
    # Visual analysis
    visual_analysis = results.get('visual_analysis', {})
    print(f"Primary Language: {visual_analysis.get('primary_language', 'Unknown')}")
    print(f"Content Categories: {len(visual_analysis.get('content_categories', {}))}")
    
    # Insights
    insights = results.get('insights', {})
    summary = insights.get('summary', {}).get('summary', {})
    print(f"Primary Activity: {summary.get('primary_activity', 'Unknown')}")
    
    # Output files
    output_files = results.get('output_files', {})
    print(f"\nReports Generated:")
    for file_type, file_path in output_files.items():
        print(f"  {file_type}: {file_path}")
    
    # Key findings
    key_findings = insights.get('key_findings', [])
    if key_findings:
        print(f"\nKey Findings:")
        for finding in key_findings[:3]:  # Show top 3
            print(f"  - {finding}")
    
    # Recommendations
    recommendations = insights.get('recommendations', [])
    if recommendations:
        print(f"\nRecommendations:")
        for rec in recommendations[:3]:  # Show top 3
            print(f"  - {rec}")
    
    print("="*70)


if __name__ == "__main__":
    main()