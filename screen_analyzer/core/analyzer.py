"""
Main screen analyzer orchestrating all analysis components.
"""

import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Union
from datetime import datetime
import json

from ..config.settings import Config
from ..core.processor import MediaProcessor
from ..services.speech_service import SpeechService
from ..services.vision_service import VisionService
from ..services.gemini_service import GeminiService
from ..services.visualization_service import VisualizationService
from ..utils.exceptions import ScreenAnalyzerError, MediaProcessingError, APIError, VisualizationError
from ..utils.logger import logger


class ScreenAnalyzer:
    """
    Main screen activity analyzer coordinating all analysis services.
    """
    
    def __init__(self, config: Optional[Config] = None):
        """Initialize the screen analyzer with configuration."""
        self.config = config or Config.from_env()
        
        # Initialize components
        self.media_processor = MediaProcessor(self.config)
        self.speech_service = None
        self.vision_service = None
        self.gemini_service = None
        self.visualization_service = None
        
        self._initialize_services()
        
        logger.info("Screen Analyzer initialized successfully")
    
    def _initialize_services(self) -> None:
        """Initialize AI services with error handling."""
        try:
            self.speech_service = SpeechService(self.config)
            logger.info("Speech service initialized")
        except Exception as e:
            logger.warning(f"Speech service initialization failed: {e}")
        
        try:
            self.vision_service = VisionService(self.config)
            logger.info("Vision service initialized")
        except Exception as e:
            logger.warning(f"Vision service initialization failed: {e}")
        
        try:
            self.gemini_service = GeminiService(self.config)
            logger.info("Gemini service initialized")
        except Exception as e:
            logger.warning(f"Gemini service initialization failed: {e}")
        
        try:
            self.visualization_service = VisualizationService(self.config)
            logger.info("Visualization service initialized")
        except Exception as e:
            logger.warning(f"Visualization service initialization failed: {e}")
    
    def analyze_video(self, video_path: Union[str, Path]) -> Dict:
        """
        Perform comprehensive analysis of a screen recording video.
        
        Args:
            video_path: Path to the video file to analyze
            
        Returns:
            Dictionary containing complete analysis results
        """
        video_path = Path(video_path)
        
        logger.info(f"Starting comprehensive analysis of: {video_path}")
        
        # Validate input file
        is_valid, error_msg = self.media_processor.validate_media_file(video_path)
        if not is_valid:
            raise MediaProcessingError(f"Invalid media file: {error_msg}")
        
        try:
            # Step 1: Extract video information
            logger.info("Step 1: Extracting video information")
            video_info = self.media_processor.extract_video_info(video_path)
            
            # Step 2: Extract frames
            logger.info("Step 2: Extracting frames from video")
            frames_df = self.media_processor.extract_frames(video_path)
            
            if len(frames_df) == 0:
                raise MediaProcessingError("No frames could be extracted from video")
            
            # Step 3: Extract and process audio
            logger.info("Step 3: Processing audio content")
            audio_info = self._process_audio(video_path)
            
            # Step 4: Analyze visual content
            logger.info("Step 4: Analyzing visual content with Google Vision AI")
            visual_results = self._analyze_visual_content(frames_df)
            
            # Step 5: Process timeline and categorize content
            logger.info("Step 5: Processing timeline and categorizing content")
            timeline_data = self._create_timeline(frames_df, visual_results, audio_info)
            
            # Step 6: Generate intelligent insights
            logger.info("Step 6: Generating AI-powered insights")
            insights = self._generate_insights(timeline_data, audio_info, video_info)
            
            # Step 7: Create comprehensive report
            logger.info("Step 7: Creating comprehensive report")
            report_paths = self._generate_reports(insights, timeline_data, video_info, audio_info)
            
            # Step 8: Generate visualizations
            logger.info("Step 8: Generating visualizations")
            visualization_paths = self._generate_visualizations(visual_results, timeline_data, video_info, audio_info)
            
            # Compile final results
            results = {
                'analysis_metadata': {
                    'analyzed_at': datetime.now().isoformat(),
                    'video_file': str(video_path),
                    'analyzer_version': '1.0.0',
                    'processing_time': 0,  # Could track this
                    'services_used': self._get_services_status()
                },
                'video_info': video_info,
                'audio_analysis': audio_info,
                'visual_analysis': {
                    'total_frames': len(frames_df),
                    'frames_with_text': len([r for r in visual_results if r.get('ocr', {}).get('text')]),
                    'primary_language': self._determine_primary_language(visual_results),
                    'content_categories': self._analyze_content_categories(visual_results)
                },
                'timeline': timeline_data,
                'insights': insights,
                'output_files': {**report_paths, **visualization_paths},
                'statistics': self._calculate_statistics(timeline_data, audio_info, visual_results)
            }
            
            # Cleanup temporary files
            self.media_processor.cleanup_temporary_files()
            
            logger.info("Analysis completed successfully")
            return results
            
        except Exception as e:
            logger.error(f"Analysis failed: {e}", exc_info=True)
            # Attempt cleanup even on failure
            try:
                self.media_processor.cleanup_temporary_files()
            except:
                pass
            raise ScreenAnalyzerError(f"Video analysis failed: {e}")
    
    def _process_audio(self, video_path: Path) -> Optional[Dict]:
        """Process audio content from video."""
        if not self.speech_service:
            logger.warning("Speech service not available, skipping audio processing")
            return None
        
        try:
            # Extract audio from video
            audio_path = self.media_processor.extract_audio(video_path)
            if not audio_path:
                logger.warning("Audio extraction failed")
                return None
            
            # Create audio segments for better processing
            audio_segments = self.media_processor.create_audio_segments(audio_path)
            if not audio_segments:
                logger.warning("Audio segmentation failed")
                return None
            
            # Transcribe audio segments
            transcription_results = self.speech_service.transcribe_segments(audio_segments)
            
            logger.info(f"Audio processing completed: {transcription_results.get('successful_segments', 0)} segments processed")
            return transcription_results
            
        except Exception as e:
            logger.error(f"Audio processing failed: {e}")
            return None
    
    def _analyze_visual_content(self, frames_df: pd.DataFrame) -> List[Dict]:
        """Analyze visual content of frames."""
        if not self.vision_service:
            logger.warning("Vision service not available, skipping visual analysis")
            return []
        
        try:
            # Process frames in batches for memory efficiency
            batch_size = self.config.MAX_FRAMES_IN_MEMORY
            all_results = []
            
            for i in range(0, len(frames_df), batch_size):
                batch_end = min(i + batch_size, len(frames_df))
                batch_frames = frames_df.iloc[i:batch_end].to_dict('records')
                
                logger.debug(f"Processing visual batch {i//batch_size + 1}/{(len(frames_df) + batch_size - 1)//batch_size}")
                
                batch_results = self.vision_service.process_frame_batch(batch_frames)
                all_results.extend(batch_results)
            
            logger.info(f"Visual analysis completed for {len(all_results)} frames")
            return all_results
            
        except Exception as e:
            logger.error(f"Visual analysis failed: {e}")
            return []
    
    def _create_timeline(self, frames_df: pd.DataFrame, visual_results: List[Dict], audio_info: Optional[Dict]) -> List[Dict]:
        """Create timeline combining visual and audio analysis."""
        timeline = []
        
        # Combine frame and visual analysis data
        for i, (_, frame_row) in enumerate(frames_df.iterrows()):
            visual_data = visual_results[i] if i < len(visual_results) else {}
            
            # Find corresponding audio segment
            audio_segment = None
            if audio_info and audio_info.get('transcriptions'):
                timestamp = frame_row['timestamp']
                for transcription in audio_info['transcriptions']:
                    if transcription['start_time'] <= timestamp <= transcription['end_time']:
                        audio_segment = transcription
                        break
            
            timeline_entry = {
                'timestamp': frame_row['timestamp'],
                'timestamp_formatted': frame_row['timestamp_formatted'],
                'frame_path': frame_row['frame_path'],
                'visual_analysis': visual_data.get('analysis', {}),
                'extracted_text': visual_data.get('ocr', {}).get('text', ''),
                'text_language': visual_data.get('ocr', {}).get('language', 'unknown'),
                'audio_text': audio_segment.get('text', '') if audio_segment else '',
                'audio_language': audio_segment.get('language', 'unknown') if audio_segment else 'unknown',
                'content_category': visual_data.get('analysis', {}).get('content_category', 'other'),
                'labels': visual_data.get('analysis', {}).get('labels', []),
                'objects': visual_data.get('analysis', {}).get('objects', []),
                'confidence_score': visual_data.get('analysis', {}).get('analysis_confidence', 0.0)
            }
            
            timeline.append(timeline_entry)
        
        logger.info(f"Timeline created with {len(timeline)} entries")
        return timeline
    
    def _generate_insights(self, timeline_data: List[Dict], audio_info: Optional[Dict], video_info: Dict) -> Dict:
        """Generate AI-powered insights using Gemini."""
        if not self.gemini_service:
            logger.warning("Gemini service not available, generating basic insights")
            return self._generate_basic_insights(timeline_data, audio_info, video_info)
        
        try:
            # Prepare data for Gemini analysis
            analysis_data = {
                'timeline': timeline_data,
                'audio': audio_info,
                'video_metadata': video_info,
                'categories': self._analyze_content_categories(timeline_data),
                'languages': self._get_detected_languages(timeline_data, audio_info),
                'duration': video_info['duration']
            }
            
            # Generate pattern analysis
            patterns = self.gemini_service.analyze_content_patterns(analysis_data)
            
            # Generate summary insights
            summary = self.gemini_service.generate_summary_insights(timeline_data, analysis_data)
            
            # Combine insights
            insights = {
                'patterns': patterns,
                'summary': summary,
                'recommendations': patterns.get('recommendations', []),
                'key_findings': summary.get('highlights', [])
            }
            
            logger.info("AI-powered insights generated successfully")
            return insights
            
        except Exception as e:
            logger.error(f"AI insight generation failed: {e}")
            return self._generate_basic_insights(timeline_data, audio_info, video_info)
    
    def _generate_basic_insights(self, timeline_data: List[Dict], audio_info: Optional[Dict], video_info: Dict) -> Dict:
        """Generate basic insights without AI."""
        # Calculate basic statistics
        categories = {}
        languages = set()
        text_frames = 0
        
        for entry in timeline_data:
            category = entry.get('content_category', 'other')
            categories[category] = categories.get(category, 0) + 1
            
            if entry.get('text_language') != 'unknown':
                languages.add(entry['text_language'])
            
            if entry.get('extracted_text'):
                text_frames += 1
        
        total_frames = len(timeline_data)
        dominant_category = max(categories, key=categories.get) if categories else 'other'
        
        return {
            'patterns': {
                'usage_patterns': {
                    'primary_activity': dominant_category,
                    'secondary_activities': list(categories.keys()),
                    'time_distribution': {k: v/total_frames for k, v in categories.items()}
                },
                'content_insights': categories,
                'behavioral_patterns': {
                    'engagement_level': 'medium',
                    'multitasking_detected': len(categories) > 2,
                    'focused_sessions': []
                },
                'recommendations': ['Analysis limited without AI services']
            },
            'summary': {
                'summary': {
                    'total_duration': video_info['duration_formatted'],
                    'primary_activity': dominant_category,
                    'productivity_score': 0.5,
                    'focus_score': 0.5
                },
                'highlights': [f"Analyzed {total_frames} frames", f"Primary activity: {dominant_category}"],
                'trends': {'increasing_activities': [], 'decreasing_activities': []},
                'suggestions': ['Enable AI services for detailed insights']
            },
            'recommendations': ['Configure Google AI services for advanced analysis'],
            'key_findings': [f"Video duration: {video_info['duration_formatted']}", f"Text found in {text_frames} frames"]
        }
    
    def _generate_reports(self, insights: Dict, timeline_data: List[Dict], video_info: Dict, audio_info: Optional[Dict]) -> Dict:
        """Generate and save analysis reports."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = Path(self.config.OUTPUT_DIR)
        
        # JSON report
        json_path = output_dir / f"analysis_report_{timestamp}.json"
        json_data = {
            'metadata': {
                'generated_at': datetime.now().isoformat(),
                'video_file': video_info['file_path'],
                'analysis_version': '1.0.0'
            },
            'video_info': video_info,
            'audio_analysis': audio_info,
            'insights': insights,
            'timeline_summary': self._summarize_timeline(timeline_data)
        }
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        
        # Text report
        text_path = output_dir / f"analysis_report_{timestamp}.txt"
        if self.gemini_service:
            try:
                text_report = self.gemini_service.generate_comprehensive_report(json_data)
            except Exception as e:
                logger.warning(f"AI report generation failed: {e}")
                text_report = self._generate_basic_text_report(json_data)
        else:
            text_report = self._generate_basic_text_report(json_data)
        
        with open(text_path, 'w', encoding='utf-8') as f:
            f.write(text_report)
        
        logger.info(f"Reports saved: {json_path}, {text_path}")
        return {
            'json_report': str(json_path),
            'text_report': str(text_path)
        }
    
    def _generate_visualizations(self, visual_results: List[Dict], timeline_data: List[Dict], video_info: Dict, audio_info: Optional[Dict]) -> Dict:
        """Generate and save analysis visualizations."""
        if not self.visualization_service:
            logger.warning("Visualization service not available, skipping visualization generation")
            return {}
        
        try:
            # Prepare data for visualization
            viz_data = {
                'timeline': timeline_data,
                'visual_analysis': {
                    'total_frames': len(timeline_data),
                    'frames_with_text': len([r for r in timeline_data if r.get('extracted_text')]),
                    'primary_language': self._determine_primary_language(visual_results),
                    'content_categories': self._analyze_content_categories(timeline_data)
                },
                'video_info': video_info,
                'audio_analysis': audio_info,
                'insights': {
                    'patterns': {},
                    'summary': {
                        'summary': {
                            'total_duration': video_info.get('duration_formatted', 'Unknown'),
                            'primary_activity': 'unknown',
                            'productivity_score': 0.5,
                            'focus_score': 0.5
                        },
                        'highlights': [],
                        'trends': {'increasing_activities': [], 'decreasing_activities': []},
                        'suggestions': []
                    },
                    'recommendations': [],
                    'key_findings': []
                }
            }
            
            # Generate visualizations
            visualization_paths = self.visualization_service.generate_analysis_visualizations(
                viz_data, self.config.OUTPUT_DIR
            )
            
            logger.info(f"Visualizations generated: {len(visualization_paths)} charts")
            return visualization_paths
            
        except Exception as e:
            logger.error(f"Visualization generation failed: {e}")
            return {}
    
    def _generate_basic_text_report(self, data: Dict) -> str:
        """Generate basic text report."""
        video_info = data['video_info']
        insights = data['insights']
        
        report = f"""
Screen Activity Analysis Report
Generated: {data['metadata']['generated_at']}

=== VIDEO INFORMATION ===
File: {video_info['file_path']}
Duration: {video_info['duration_formatted']}
Resolution: {video_info['width']}x{video_info['height']}
File Size: {video_info['file_size_mb']:.1f} MB

=== ANALYSIS SUMMARY ===
Primary Activity: {insights['summary']['summary']['primary_activity']}
Total Frames Analyzed: {len(data.get('timeline_summary', {}).get('entries', []))}

=== KEY FINDINGS ===
"""
        
        for finding in insights.get('key_findings', []):
            report += f"- {finding}\n"
        
        report += "\n=== RECOMMENDATIONS ===\n"
        for rec in insights.get('recommendations', []):
            report += f"- {rec}\n"
        
        # Add visualization information if available
        if 'output_files' in data:
            report += "\n=== GENERATED VISUALIZATIONS ===\n"
            for file_type, file_path in data['output_files'].items():
                if 'chart' in file_type.lower() or 'dashboard' in file_type.lower():
                    report += f"- {file_type}: {file_path}\n"
        
        return report
    
    def _summarize_timeline(self, timeline_data: List[Dict]) -> Dict:
        """Summarize timeline data for reporting."""
        if not timeline_data:
            return {'entries': [], 'statistics': {}}
        
        # Sample timeline entries for report (avoid huge JSON files)
        sample_entries = timeline_data[::max(1, len(timeline_data)//10)]  # Take every 10th entry
        
        return {
            'total_entries': len(timeline_data),
            'sample_entries': sample_entries,
            'statistics': self._calculate_timeline_stats(timeline_data)
        }
    
    def _calculate_timeline_stats(self, timeline_data: List[Dict]) -> Dict:
        """Calculate timeline statistics."""
        categories = {}
        languages = set()
        confidence_scores = []
        
        for entry in timeline_data:
            category = entry.get('content_category', 'other')
            categories[category] = categories.get(category, 0) + 1
            
            if entry.get('text_language') != 'unknown':
                languages.add(entry['text_language'])
            
            if entry.get('confidence_score'):
                confidence_scores.append(entry['confidence_score'])
        
        return {
            'content_categories': categories,
            'detected_languages': list(languages),
            'average_confidence': sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0.0,
            'frames_with_text': len([e for e in timeline_data if e.get('extracted_text')]),
            'frames_with_audio': len([e for e in timeline_data if e.get('audio_text')])
        }
    
    def _calculate_statistics(self, timeline_data: List[Dict], audio_info: Optional[Dict], visual_results: List[Dict]) -> Dict:
        """Calculate overall analysis statistics."""
        return {
            'processing': {
                'total_frames': len(timeline_data),
                'frames_with_text': len([e for e in timeline_data if e.get('extracted_text')]),
                'audio_segments': len(audio_info.get('transcriptions', [])) if audio_info else 0,
                'successful_audio_segments': audio_info.get('successful_segments', 0) if audio_info else 0
            },
            'content': {
                'categories_found': len(set(e.get('content_category') for e in timeline_data)),
                'languages_detected': len(self._get_detected_languages(timeline_data, audio_info)),
                'average_confidence': self._calculate_average_confidence(visual_results)
            }
        }
    
    def _determine_primary_language(self, visual_results: List[Dict]) -> str:
        """Determine primary language from visual analysis."""
        languages = []
        for result in visual_results:
            lang = result.get('ocr', {}).get('language', 'unknown')
            if lang != 'unknown':
                languages.append(lang)
        
        if not languages:
            return 'unknown'
        
        return max(set(languages), key=languages.count)
    
    def _analyze_content_categories(self, data: List[Dict]) -> Dict:
        """Analyze content categories from data."""
        categories = {}
        
        # Handle both visual_results and timeline_data formats
        for item in data:
            if isinstance(item, dict):
                # Timeline data format
                if 'content_category' in item:
                    category = item['content_category']
                # Visual results format
                elif 'analysis' in item and 'content_category' in item['analysis']:
                    category = item['analysis']['content_category']
                else:
                    category = 'other'
                
                categories[category] = categories.get(category, 0) + 1
        
        return categories
    
    def _get_detected_languages(self, timeline_data: List[Dict], audio_info: Optional[Dict]) -> List[str]:
        """Get all detected languages."""
        languages = set()
        
        # From visual text
        for entry in timeline_data:
            if entry.get('text_language') != 'unknown':
                languages.add(entry['text_language'])
        
        # From audio
        if audio_info and 'primary_language' in audio_info:
            if audio_info['primary_language'] != 'unknown':
                languages.add(audio_info['primary_language'])
        
        return list(languages)
    
    def _calculate_average_confidence(self, visual_results: List[Dict]) -> float:
        """Calculate average confidence from visual results."""
        confidences = []
        
        for result in visual_results:
            if 'ocr' in result and 'confidence' in result['ocr']:
                confidences.append(result['ocr']['confidence'])
            
            if 'analysis' in result and 'analysis_confidence' in result['analysis']:
                confidences.append(result['analysis']['analysis_confidence'])
        
        return sum(confidences) / len(confidences) if confidences else 0.0
    
    def _get_services_status(self) -> Dict:
        """Get status of initialized services."""
        return {
            'speech_service': self.speech_service is not None,
            'vision_service': self.vision_service is not None,
            'gemini_service': self.gemini_service is not None,
            'visualization_service': self.visualization_service is not None,
            'media_processor': self.media_processor is not None
        }