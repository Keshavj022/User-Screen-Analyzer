"""
Google Gemini AI service for advanced content analysis and report generation.
"""

import os
from typing import Dict, List, Optional, Any
import json

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

from ..config.settings import Config
from ..utils.exceptions import APIError, AuthenticationError, QuotaExceededError
from ..utils.logger import logger


class GeminiService:
    """Google Gemini AI service for intelligent analysis and reporting."""
    
    def __init__(self, config: Config):
        self.config = config
        self.model = None
        self._initialize_client()
    
    def _initialize_client(self) -> None:
        """Initialize Gemini client."""
        if not GEMINI_AVAILABLE:
            raise ImportError("Google Generative AI library not available")
        
        api_key = os.getenv('GOOGLE_GEMINI_API_KEY')
        if not api_key:
            raise AuthenticationError("GOOGLE_GEMINI_API_KEY environment variable is required")
        
        try:
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel(self.config.GEMINI_MODEL)
            logger.info("Gemini client initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Gemini client: {e}")
            raise AuthenticationError(f"Gemini authentication failed: {e}")
    
    def analyze_content_patterns(self, processed_data: Dict) -> Dict:
        """
        Analyze content patterns using Gemini AI.
        
        Args:
            processed_data: Dictionary containing processed frame and audio data
            
        Returns:
            Dictionary containing pattern analysis results
        """
        try:
            logger.info("Starting content pattern analysis with Gemini")
            
            # Prepare analysis prompt
            prompt = self._build_pattern_analysis_prompt(processed_data)
            
            response = self.model.generate_content(prompt)
            
            if not response.text:
                raise APIError("Empty response from Gemini")
            
            # Parse structured response
            analysis = self._parse_pattern_response(response.text)
            
            logger.info("Content pattern analysis completed")
            return analysis
            
        except Exception as e:
            logger.error(f"Pattern analysis failed: {e}")
            if "quota" in str(e).lower():
                raise QuotaExceededError(f"Gemini quota exceeded: {e}")
            raise APIError(f"Gemini analysis failed: {e}")
    
    def generate_summary_insights(self, timeline_data: List[Dict], analysis_results: Dict) -> Dict:
        """
        Generate intelligent insights and summary using Gemini.
        
        Args:
            timeline_data: Timeline of processed content
            analysis_results: Results from various analysis services
            
        Returns:
            Dictionary containing generated insights
        """
        try:
            logger.info("Generating summary insights with Gemini")
            
            prompt = self._build_summary_prompt(timeline_data, analysis_results)
            
            response = self.model.generate_content(prompt)
            
            if not response.text:
                raise APIError("Empty response from Gemini")
            
            insights = self._parse_summary_response(response.text)
            
            logger.info("Summary insights generation completed")
            return insights
            
        except Exception as e:
            logger.error(f"Summary generation failed: {e}")
            if "quota" in str(e).lower():
                raise QuotaExceededError(f"Gemini quota exceeded: {e}")
            raise APIError(f"Gemini summary failed: {e}")
    
    def classify_content_sentiment(self, text_content: str) -> Dict:
        """
        Classify sentiment of text content using Gemini.
        
        Args:
            text_content: Text to analyze
            
        Returns:
            Dictionary containing sentiment analysis
        """
        try:
            if not text_content.strip():
                return self._create_empty_sentiment_result()
            
            prompt = f"""
            Analyze the sentiment and emotional tone of the following text content.
            Provide a structured analysis including:
            1. Overall sentiment (positive, negative, neutral)
            2. Emotional tone (happy, sad, angry, excited, calm, etc.)
            3. Confidence score (0.0 to 1.0)
            4. Key emotional indicators found in the text
            
            Text to analyze: "{text_content[:1000]}"
            
            Respond in JSON format:
            {{
                "sentiment": "positive/negative/neutral",
                "emotional_tone": "primary emotional tone",
                "confidence": 0.0-1.0,
                "indicators": ["list", "of", "key", "words"],
                "explanation": "brief explanation of analysis"
            }}
            """
            
            response = self.model.generate_content(prompt)
            
            if not response.text:
                return self._create_empty_sentiment_result()
            
            return self._parse_json_response(response.text, self._create_empty_sentiment_result())
            
        except Exception as e:
            logger.error(f"Sentiment analysis failed: {e}")
            return self._create_empty_sentiment_result()
    
    def generate_comprehensive_report(self, analysis_data: Dict) -> str:
        """
        Generate a comprehensive analysis report using Gemini.
        
        Args:
            analysis_data: Complete analysis data
            
        Returns:
            Formatted text report
        """
        try:
            logger.info("Generating comprehensive report with Gemini")
            
            prompt = self._build_report_prompt(analysis_data)
            
            response = self.model.generate_content(prompt)
            
            if not response.text:
                raise APIError("Empty report from Gemini")
            
            logger.info("Comprehensive report generation completed")
            return response.text
            
        except Exception as e:
            logger.error(f"Report generation failed: {e}")
            if "quota" in str(e).lower():
                raise QuotaExceededError(f"Gemini quota exceeded: {e}")
            raise APIError(f"Gemini report failed: {e}")
    
    def _build_pattern_analysis_prompt(self, data: Dict) -> str:
        """Build prompt for pattern analysis."""
        return f"""
        Analyze the following screen activity data to identify patterns and insights:
        
        Content Categories Found: {data.get('categories', [])}
        Primary Languages: {data.get('languages', [])}
        Total Duration: {data.get('duration', 0)} seconds
        Text Extracted: {len(data.get('text_segments', []))} segments
        Audio Transcribed: {len(data.get('audio_segments', []))} segments
        
        Please provide analysis in the following JSON format:
        {{
            "usage_patterns": {{
                "primary_activity": "main activity detected",
                "secondary_activities": ["list of other activities"],
                "time_distribution": {{"category": percentage}}
            }},
            "content_insights": {{
                "educational_content": percentage,
                "entertainment_content": percentage,
                "productive_content": percentage,
                "social_content": percentage
            }},
            "behavioral_patterns": {{
                "engagement_level": "high/medium/low",
                "multitasking_detected": true/false,
                "focused_sessions": [list of time ranges]
            }},
            "recommendations": ["actionable insights for user"]
        }}
        """
    
    def _build_summary_prompt(self, timeline_data: List[Dict], analysis_results: Dict) -> str:
        """Build prompt for summary generation."""
        return f"""
        Create intelligent insights based on screen activity analysis:
        
        Timeline Summary:
        - Total frames analyzed: {len(timeline_data)}
        - Content categories: {analysis_results.get('categories', {})}
        - Languages detected: {analysis_results.get('languages', [])}
        
        Generate insights in JSON format:
        {{
            "summary": {{
                "total_duration": "formatted duration",
                "primary_activity": "main activity",
                "productivity_score": 0.0-1.0,
                "focus_score": 0.0-1.0
            }},
            "highlights": [
                "key findings and insights"
            ],
            "trends": {{
                "increasing_activities": [],
                "decreasing_activities": []
            }},
            "suggestions": [
                "personalized recommendations"
            ]
        }}
        """
    
    def _build_report_prompt(self, analysis_data: Dict) -> str:
        """Build prompt for comprehensive report."""
        return f"""
        Generate a comprehensive screen activity analysis report based on the following data:
        
        Analysis Summary: {analysis_data.get('summary', {})}
        Content Categories: {analysis_data.get('categories', {})}
        Timeline Data: {len(analysis_data.get('timeline', []))} data points
        
        Create a professional report with the following sections:
        1. Executive Summary
        2. Activity Breakdown
        3. Time Usage Analysis
        4. Content Classification Results
        5. Behavioral Insights
        6. Recommendations for Improvement
        
        Use clear, professional language and provide actionable insights.
        Format as markdown with appropriate headers and sections.
        """
    
    def _parse_pattern_response(self, response_text: str) -> Dict:
        """Parse pattern analysis response."""
        try:
            return self._parse_json_response(response_text, self._create_empty_pattern_result())
        except Exception as e:
            logger.warning(f"Failed to parse pattern response: {e}")
            return self._create_empty_pattern_result()
    
    def _parse_summary_response(self, response_text: str) -> Dict:
        """Parse summary response."""
        try:
            return self._parse_json_response(response_text, self._create_empty_summary_result())
        except Exception as e:
            logger.warning(f"Failed to parse summary response: {e}")
            return self._create_empty_summary_result()
    
    def _parse_json_response(self, response_text: str, fallback: Dict) -> Dict:
        """Parse JSON from Gemini response."""
        try:
            # Extract JSON from response
            start = response_text.find('{')
            end = response_text.rfind('}') + 1
            
            if start != -1 and end != -1:
                json_text = response_text[start:end]
                return json.loads(json_text)
            else:
                return fallback
                
        except json.JSONDecodeError:
            logger.warning("Failed to parse JSON from Gemini response")
            return fallback
        except Exception as e:
            logger.error(f"Error parsing Gemini response: {e}")
            return fallback
    
    def _create_empty_pattern_result(self) -> Dict:
        """Create empty pattern analysis result."""
        return {
            'usage_patterns': {
                'primary_activity': 'unknown',
                'secondary_activities': [],
                'time_distribution': {}
            },
            'content_insights': {
                'educational_content': 0,
                'entertainment_content': 0,
                'productive_content': 0,
                'social_content': 0
            },
            'behavioral_patterns': {
                'engagement_level': 'unknown',
                'multitasking_detected': False,
                'focused_sessions': []
            },
            'recommendations': []
        }
    
    def _create_empty_summary_result(self) -> Dict:
        """Create empty summary result."""
        return {
            'summary': {
                'total_duration': '0:00:00',
                'primary_activity': 'unknown',
                'productivity_score': 0.0,
                'focus_score': 0.0
            },
            'highlights': [],
            'trends': {
                'increasing_activities': [],
                'decreasing_activities': []
            },
            'suggestions': []
        }
    
    def _create_empty_sentiment_result(self) -> Dict:
        """Create empty sentiment result."""
        return {
            'sentiment': 'neutral',
            'emotional_tone': 'neutral',
            'confidence': 0.0,
            'indicators': [],
            'explanation': 'No analysis available'
        }