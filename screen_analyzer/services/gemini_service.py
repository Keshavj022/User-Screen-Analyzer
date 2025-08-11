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
from ..utils.exceptions import (
    APIError, AuthenticationError, QuotaExceededError,
    ServiceUnavailableError, NetworkError, RateLimitError
)
from ..utils.logger import logger
from ..utils.retry import exponential_backoff, handle_api_errors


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
    
    @exponential_backoff(max_retries=3, base_delay=5.0, max_delay=120.0)
    @handle_api_errors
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
    
    @exponential_backoff(max_retries=3, base_delay=5.0, max_delay=120.0)
    @handle_api_errors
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
    
    @exponential_backoff(max_retries=2, base_delay=10.0, max_delay=180.0)
    @handle_api_errors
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
        """Build enhanced prompt for pattern analysis."""
        
        # Extract detailed information
        timeline = data.get('timeline', [])
        categories = data.get('categories', {})
        languages = data.get('languages', [])
        duration = data.get('duration', 0)
        audio_info = data.get('audio', {})
        
        # Calculate additional metrics for better analysis
        total_frames = len(timeline)
        text_frames = len([entry for entry in timeline if entry.get('extracted_text')])
        category_distribution = {k: (v / total_frames * 100) if total_frames > 0 else 0 for k, v in categories.items()}
        
        # Get sample content for context
        sample_text = []
        for entry in timeline[:5]:  # First 5 entries
            text = entry.get('extracted_text', '').strip()
            if text and len(text) > 20:
                sample_text.append(text[:100] + "..." if len(text) > 100 else text)
        
        # Audio context
        audio_context = ""
        if audio_info:
            combined_text = audio_info.get('combined_text', '')[:500]  # First 500 chars
            if combined_text:
                audio_context = f"Sample transcribed audio: \"{combined_text}...\""
        
        return f"""
        You are an expert digital behavior analyst. Analyze this comprehensive screen activity data and provide deep insights about user behavior, productivity patterns, and digital habits.

        === ACTIVITY DATA ===
        Video Duration: {duration} seconds ({duration/60:.1f} minutes)
        Total Frames Analyzed: {total_frames:,}
        Frames with Text: {text_frames:,} ({(text_frames/total_frames)*100 if total_frames > 0 else 0:.1f}%)
        
        Content Category Distribution:
        {chr(10).join([f"  • {category}: {count} frames ({percentage:.1f}%)" for category, (count, percentage) in [(k, (v, category_distribution[k])) for k, v in categories.items()]])}
        
        Detected Languages: {', '.join(languages) if languages else 'None detected'}
        
        Audio Analysis: {f"{audio_info.get('successful_segments', 0)}/{audio_info.get('total_segments', 0)} segments processed" if audio_info else 'No audio processed'}
        {audio_context}
        
        Sample Extracted Text:
        {chr(10).join([f"  • {text}" for text in sample_text[:3]]) if sample_text else '  • No significant text extracted'}

        === ANALYSIS REQUIREMENTS ===
        Provide detailed behavioral analysis focusing on:
        1. PRODUCTIVITY PATTERNS - How effectively is time being used?
        2. FOCUS & ATTENTION - Evidence of sustained focus vs multitasking
        3. DIGITAL BEHAVIOR - What does this reveal about digital habits?
        4. CONTENT ENGAGEMENT - Quality and type of content interaction
        5. TIME MANAGEMENT - Efficient vs inefficient time usage patterns

        Respond in JSON format with detailed, specific insights:
        {{
            "usage_patterns": {{
                "primary_activity": "specific main activity with confidence level",
                "secondary_activities": ["ranked list of other significant activities"],
                "time_distribution": {{"category": percentage}},
                "session_characteristics": "description of overall session type"
            }},
            "content_insights": {{
                "educational_content": percentage,
                "entertainment_content": percentage, 
                "productive_content": percentage,
                "social_content": percentage,
                "content_quality": "assessment of content depth and value",
                "reading_vs_browsing": "analysis of deep vs shallow content engagement"
            }},
            "behavioral_patterns": {{
                "engagement_level": "high/medium/low with specific evidence",
                "multitasking_detected": true/false,
                "focused_sessions": ["time ranges with activity descriptions"],
                "attention_span_indicators": "signs of sustained vs scattered attention",
                "productivity_indicators": ["specific behaviors indicating productivity level"]
            }},
            "digital_wellness": {{
                "screen_time_quality": "assessment of time quality vs quantity",
                "potential_distractions": ["identified distraction sources"],
                "positive_behaviors": ["healthy digital behaviors observed"],
                "areas_for_improvement": ["specific behavioral improvements suggested"]
            }},
            "recommendations": [
                "Specific, actionable recommendations based on observed patterns",
                "Focus on behavioral changes, not just tool suggestions",
                "Include both immediate and long-term improvements"
            ]
        }}
        """
    
    def _build_summary_prompt(self, timeline_data: List[Dict], analysis_results: Dict) -> str:
        """Build enhanced prompt for summary generation."""
        
        # Extract detailed timeline analysis
        total_frames = len(timeline_data)
        categories = analysis_results.get('categories', {})
        languages = analysis_results.get('languages', [])
        duration = analysis_results.get('duration', 0)
        
        # Analyze activity transitions and patterns
        activity_transitions = []
        prev_category = None
        transition_count = 0
        
        for entry in timeline_data:
            current_category = entry.get('content_category', 'other')
            if prev_category and prev_category != current_category:
                transition_count += 1
                activity_transitions.append(f"{prev_category} → {current_category}")
            prev_category = current_category
        
        # Calculate productivity metrics
        productive_categories = ['productive', 'educational', 'news', 'financial']
        non_productive_categories = ['entertainment', 'social', 'shopping']
        
        productive_frames = sum([categories.get(cat, 0) for cat in productive_categories])
        non_productive_frames = sum([categories.get(cat, 0) for cat in non_productive_categories])
        
        productivity_ratio = (productive_frames / total_frames) if total_frames > 0 else 0
        focus_indicator = 1 - (transition_count / total_frames) if total_frames > 0 else 0
        
        # Get text content samples for context
        text_samples = []
        confidence_scores = []
        
        for entry in timeline_data:
            text = entry.get('extracted_text', '').strip()
            if text and len(text) > 15:
                text_samples.append(text[:80] + "..." if len(text) > 80 else text)
            
            confidence = entry.get('confidence_score', 0)
            if confidence > 0:
                confidence_scores.append(confidence)
        
        avg_confidence = sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0
        
        return f"""
        You are an expert productivity analyst and digital wellness coach. Generate a comprehensive, actionable summary of this screen activity session.

        === SESSION OVERVIEW ===
        Duration: {duration} seconds ({duration/60:.1f} minutes)
        Total Analysis Points: {total_frames:,}
        Activity Transitions: {transition_count} changes between different activities
        Average Analysis Confidence: {avg_confidence:.2f}/1.0
        
        Content Breakdown:
        {chr(10).join([f"  • {category.title()}: {count} instances ({(count/total_frames)*100:.1f}%)" for category, count in categories.items()]) if categories else "  • No clear content categories detected"}
        
        Languages Detected: {', '.join(languages) if languages else 'None'}
        
        Sample Content Observed:
        {chr(10).join([f"  • {text}" for text in text_samples[:3]]) if text_samples else "  • Limited text content available"}
        
        Activity Pattern Analysis:
        - Productivity Ratio: {productivity_ratio:.2%} (productive vs entertainment content)
        - Focus Indicator: {focus_indicator:.2f} (lower = more task switching)
        - Most Frequent Activity Transitions: {', '.join(list(set(activity_transitions))[:3]) if activity_transitions else 'Minimal activity switching'}

        === SUMMARY REQUIREMENTS ===
        Generate an executive summary that helps the user understand:
        1. OVERALL SESSION CHARACTER - What kind of session was this?
        2. PRODUCTIVITY ASSESSMENT - How productive was this time?
        3. FOCUS & ATTENTION QUALITY - Evidence of deep work vs distracted browsing
        4. KEY BEHAVIORAL INSIGHTS - What patterns emerged?
        5. ACTIONABLE RECOMMENDATIONS - Specific steps to improve

        Provide scores between 0.0-1.0 with clear reasoning:
        - Productivity Score: Based on content quality, task relevance, goal-oriented behavior
        - Focus Score: Based on task consistency, minimal distractions, sustained attention

        Format as JSON:
        {{
            "summary": {{
                "total_duration": "{duration//60}m {duration%60}s",
                "primary_activity": "detailed description of main activity with confidence level",
                "productivity_score": 0.0-1.0,
                "focus_score": 0.0-1.0,
                "session_type": "focused work/research/entertainment/mixed/distracted browsing",
                "overall_assessment": "concise evaluation of session quality and effectiveness"
            }},
            "highlights": [
                "Most significant findings from the analysis",
                "Notable productivity behaviors (positive or negative)",
                "Key attention and focus patterns observed",
                "Interesting insights about digital behavior",
                "Time usage efficiency observations"
            ],
            "trends": {{
                "increasing_activities": ["activities that showed upward trend during session"],
                "decreasing_activities": ["activities that diminished over time"],
                "consistent_activities": ["activities that remained steady throughout"],
                "productivity_trajectory": "whether productivity improved, declined, or stayed consistent"
            }},
            "behavioral_insights": {{
                "multitasking_level": "low/medium/high with evidence",
                "attention_span_assessment": "analysis of sustained attention periods",
                "distraction_patterns": "identified sources and frequency of distractions",
                "engagement_quality": "surface-level vs deep engagement indicators"
            }},
            "suggestions": [
                "Immediate actionable steps to improve next session",
                "Behavioral modifications for better focus",
                "Time management recommendations",
                "Digital wellness improvements",
                "Specific productivity enhancement strategies"
            ]
        }}
        
        Be specific, evidence-based, and actionable in all insights. Avoid generic advice.
        """
    
    def _build_report_prompt(self, analysis_data: Dict) -> str:
        """Build enhanced prompt for comprehensive report."""
        
        # Extract comprehensive data for report context
        metadata = analysis_data.get('metadata', {})
        video_info = analysis_data.get('video_info', {})
        insights = analysis_data.get('insights', {})
        timeline_summary = analysis_data.get('timeline_summary', {})
        audio_analysis = analysis_data.get('audio_analysis', {})
        
        # Get key metrics
        total_entries = timeline_summary.get('total_entries', 0)
        duration = video_info.get('duration_formatted', 'Unknown')
        primary_activity = insights.get('summary', {}).get('summary', {}).get('primary_activity', 'Unknown')
        productivity_score = insights.get('summary', {}).get('summary', {}).get('productivity_score', 0)
        focus_score = insights.get('summary', {}).get('summary', {}).get('focus_score', 0)
        
        # Extract categories and statistics
        statistics = timeline_summary.get('statistics', {})
        categories = statistics.get('content_categories', {})
        languages = statistics.get('detected_languages', [])
        
        return f"""
        You are a professional digital productivity consultant preparing a comprehensive analysis report for a client. This report will be used to understand digital behavior patterns and implement productivity improvements.

        === CLIENT SESSION DATA ===
        Analysis Date: {metadata.get('generated_at', 'Unknown')}
        Video Duration: {duration}
        Analysis Points: {total_entries:,} timeline entries
        Primary Activity Detected: {primary_activity}
        Productivity Assessment: {productivity_score:.1%} 
        Focus Quality Score: {focus_score:.1%}
        
        Content Categories Identified:
        {chr(10).join([f"  • {category.title()}: {count} occurrences" for category, count in categories.items()]) if categories else "  • No clear categories identified"}
        
        Communication Languages: {', '.join(languages) if languages else 'Primarily non-text based'}
        
        Audio Analysis: {f"{audio_analysis.get('successful_segments', 0)} segments transcribed" if audio_analysis else 'No audio processing performed'}
        
        Key Insights Available:
        {chr(10).join([f"  • {finding}" for finding in insights.get('key_findings', [])[:3]]) if insights.get('key_findings') else "  • Limited insights due to processing constraints"}

        === REPORT REQUIREMENTS ===
        Create a professional, actionable report that a busy executive could read and immediately understand their digital behavior patterns and improvement opportunities. 

        Use this structure and tone:
        - Professional but conversational language
        - Data-driven insights with specific evidence
        - Clear section headers and bullet points
        - Actionable recommendations, not generic advice
        - Focus on ROI and productivity impact
        - Include both immediate wins and long-term strategies

        # Screen Activity Analysis Report

        ## Executive Summary
        [Provide a concise 3-4 sentence overview of the session, key findings, and primary recommendations]

        ## Session Overview
        **Duration:** {duration}  
        **Analysis Scope:** {total_entries:,} data points analyzed  
        **Primary Activity:** {primary_activity}  
        **Overall Assessment:** [Productivity level and session quality]

        ## Key Findings

        ### Productivity Analysis
        - **Productivity Score:** {productivity_score:.1%} 
        - **Focus Quality:** {focus_score:.1%}
        - **Time Distribution:** [Breakdown of how time was allocated]
        - **Efficiency Indicators:** [Evidence of efficient vs inefficient time usage]

        ### Content Engagement Patterns
        [Analysis of what types of content were consumed and how deeply]

        ### Attention and Focus Assessment  
        [Evaluation of sustained attention, multitasking, and distraction patterns]

        ### Digital Behavior Insights
        [Notable patterns in digital behavior, both positive and concerning]

        ## Detailed Analysis

        ### Activity Breakdown
        [Detailed breakdown of time spent in different activities]

        ### Language and Communication Analysis
        [Insights about communication patterns and content languages]

        ### Productivity Indicators
        [Specific behaviors that indicate productive vs unproductive time]

        ### Distraction and Focus Patterns
        [Analysis of what caused attention shifts and focus breaks]

        ## Recommendations

        ### Immediate Actions (Next Session)
        1. [Specific, actionable recommendation]
        2. [Another immediate improvement]
        3. [Third immediate action]

        ### Short-term Improvements (Next Week)
        - [Behavioral change recommendation]
        - [Process or tool recommendation] 
        - [Environment or setup change]

        ### Long-term Strategy (Next Month)
        - [Strategic productivity improvement]
        - [Habit formation recommendation]
        - [System or workflow optimization]

        ## Metrics to Track
        [Specific KPIs to monitor improvement over time]

        ## Conclusion
        [Summary of key takeaways and next steps]

        ---
        *Report generated on {metadata.get('generated_at', 'Unknown')} using Screen Activity Analyzer*

        Make this report specific to the actual data provided. Avoid generic statements. Use percentages, specific time periods, and concrete evidence from the analysis.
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
            # Clean the response text
            cleaned_text = response_text.strip()
            
            # Try to find JSON content
            start = cleaned_text.find('{')
            end = cleaned_text.rfind('}') + 1
            
            if start != -1 and end != -1:
                json_text = cleaned_text[start:end]
                
                # Try to clean common JSON formatting issues
                json_text = json_text.replace('\n', ' ').replace('\r', ' ')
                json_text = json_text.replace('\\', '\\\\')  # Escape backslashes
                
                # Remove any trailing commas before closing braces
                json_text = json_text.replace(',}', '}').replace(',]', ']')
                
                try:
                    parsed = json.loads(json_text)
                    logger.debug("Successfully parsed JSON response from Gemini")
                    return parsed
                except json.JSONDecodeError as json_err:
                    logger.warning(f"JSON decode error: {json_err}")
                    logger.debug(f"Problematic JSON text: {json_text[:200]}...")
                    
                    # Try to fix common JSON issues
                    try:
                        # Remove any text after the last valid JSON
                        last_brace = json_text.rfind('}')
                        if last_brace > 0:
                            fixed_json = json_text[:last_brace + 1]
                            parsed = json.loads(fixed_json)
                            logger.debug("Successfully parsed fixed JSON response")
                            return parsed
                    except:
                        pass
                    
                    # If all else fails, try to extract key-value pairs manually
                    return self._extract_key_value_pairs(cleaned_text, fallback)
            else:
                logger.warning("No JSON content found in Gemini response")
                return self._extract_key_value_pairs(cleaned_text, fallback)
                
        except Exception as e:
            logger.error(f"Error parsing Gemini response: {e}")
            return fallback
    
    def _extract_key_value_pairs(self, text: str, fallback: Dict) -> Dict:
        """Extract key-value pairs from text when JSON parsing fails."""
        try:
            result = fallback.copy()
            
            # Look for common patterns in the text
            lines = text.split('\n')
            for line in lines:
                line = line.strip()
                if ':' in line and not line.startswith('#'):
                    # Try to extract key-value
                    parts = line.split(':', 1)
                    if len(parts) == 2:
                        key = parts[0].strip().strip('"{}').lower()
                        value = parts[1].strip().strip('"{}')
                        
                        # Map common keys to fallback structure
                        if 'primary_activity' in key or 'main activity' in key:
                            result['usage_patterns']['primary_activity'] = value
                        elif 'confidence' in key:
                            try:
                                result['summary']['summary']['productivity_score'] = float(value)
                            except:
                                pass
                        elif 'duration' in key:
                            result['summary']['summary']['total_duration'] = value
            
            logger.info("Extracted key-value pairs from text response")
            return result
            
        except Exception as e:
            logger.warning(f"Failed to extract key-value pairs: {e}")
            return fallback
    
    def _create_empty_pattern_result(self) -> Dict:
        """Create empty pattern analysis result."""
        return {
            'usage_patterns': {
                'primary_activity': 'unknown activity (analysis unavailable)',
                'secondary_activities': [],
                'time_distribution': {},
                'session_characteristics': 'analysis unavailable due to processing constraints'
            },
            'content_insights': {
                'educational_content': 0,
                'entertainment_content': 0,
                'productive_content': 0,
                'social_content': 0,
                'content_quality': 'assessment unavailable',
                'reading_vs_browsing': 'analysis unavailable'
            },
            'behavioral_patterns': {
                'engagement_level': 'unknown - analysis unavailable',
                'multitasking_detected': False,
                'focused_sessions': [],
                'attention_span_indicators': 'insufficient data for analysis',
                'productivity_indicators': ['analysis service unavailable']
            },
            'digital_wellness': {
                'screen_time_quality': 'assessment unavailable',
                'potential_distractions': ['analysis unavailable'],
                'positive_behaviors': ['analysis service not available'],
                'areas_for_improvement': ['enable AI services for detailed analysis']
            },
            'recommendations': [
                'Configure Google Gemini API for advanced behavioral analysis',
                'Ensure all required environment variables are set',
                'Run analysis with AI services enabled for detailed insights'
            ]
        }
    
    def _create_empty_summary_result(self) -> Dict:
        """Create empty summary result."""
        return {
            'summary': {
                'total_duration': '0:00:00',
                'primary_activity': 'unknown activity (AI analysis unavailable)',
                'productivity_score': 0.0,
                'focus_score': 0.0,
                'session_type': 'unknown - requires AI analysis',
                'overall_assessment': 'comprehensive assessment requires AI services'
            },
            'highlights': [
                'AI analysis services not available for detailed insights',
                'Configure Google Gemini API for comprehensive behavioral analysis',
                'Basic statistical analysis performed without AI interpretation'
            ],
            'trends': {
                'increasing_activities': [],
                'decreasing_activities': [],
                'consistent_activities': [],
                'productivity_trajectory': 'analysis unavailable without AI services'
            },
            'behavioral_insights': {
                'multitasking_level': 'analysis unavailable',
                'attention_span_assessment': 'requires AI analysis for detailed insights',
                'distraction_patterns': 'AI services needed for pattern recognition',
                'engagement_quality': 'comprehensive analysis requires configured AI services'
            },
            'suggestions': [
                'Configure Google Gemini API key in environment variables',
                'Enable AI services for detailed behavioral analysis',
                'Refer to basic statistical analysis for immediate insights',
                'Set up proper authentication for enhanced insights'
            ]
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