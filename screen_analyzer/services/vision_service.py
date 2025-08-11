"""
Google Cloud Vision AI service integration for OCR and visual analysis.
"""

import io
from typing import Dict, List, Optional, Union
from pathlib import Path
import cv2
import numpy as np

try:
    from google.cloud import vision
    from google.cloud import translate_v2 as translate
    GOOGLE_VISION_AVAILABLE = True
except ImportError:
    GOOGLE_VISION_AVAILABLE = False

from ..config.settings import Config
from ..utils.exceptions import (
    APIError, AuthenticationError, ServiceUnavailableError, 
    NetworkError, RateLimitError, QuotaExceededError
)
from ..utils.logger import logger
from ..utils.retry import exponential_backoff, handle_api_errors


class VisionService:
    """Google Cloud Vision AI service for OCR and image analysis."""
    
    def __init__(self, config: Config):
        self.config = config
        self.vision_client = None
        self.translate_client = None
        self._initialize_clients()
    
    def _initialize_clients(self) -> None:
        """Initialize Google Cloud Vision and Translate clients."""
        if not GOOGLE_VISION_AVAILABLE:
            raise ImportError("Google Cloud Vision library not available")
        
        try:
            self.vision_client = vision.ImageAnnotatorClient()
            self.translate_client = translate.Client()
            logger.info("Google Cloud Vision and Translate clients initialized")
        except Exception as e:
            logger.error(f"Failed to initialize Vision clients: {e}")
            raise AuthenticationError(f"Vision API authentication failed: {e}")
    
    @exponential_backoff(max_retries=3, base_delay=1.0, max_delay=30.0)
    @handle_api_errors
    def extract_text(self, image_input: Union[str, Path, np.ndarray]) -> Dict:
        """
        Extract text from image using Google Cloud Vision OCR.
        
        Args:
            image_input: Path to image file or numpy array
            
        Returns:
            Dictionary containing extracted text and metadata
        """
        try:
            # Convert input to bytes
            if isinstance(image_input, (str, Path)):
                with open(image_input, 'rb') as image_file:
                    content = image_file.read()
            elif isinstance(image_input, np.ndarray):
                _, encoded_image = cv2.imencode('.jpg', image_input)
                content = encoded_image.tobytes()
            else:
                raise ValueError("Unsupported image input type")
            
            # Create Vision API image object
            image = vision.Image(content=content)
            
            # Perform text detection
            response = self.vision_client.text_detection(image=image)
            texts = response.text_annotations
            
            if response.error.message:
                error_msg = response.error.message.lower()
                if 'quota' in error_msg:
                    raise QuotaExceededError(f'Vision API quota exceeded: {response.error.message}')
                elif 'rate limit' in error_msg or '429' in error_msg:
                    raise RateLimitError(f'Vision API rate limit: {response.error.message}')
                elif 'unavailable' in error_msg or '503' in error_msg:
                    raise ServiceUnavailableError(f'Vision API unavailable: {response.error.message}')
                else:
                    raise APIError(f'Vision API error: {response.error.message}')
            
            if not texts:
                return self._create_empty_ocr_result()
            
            # Extract main text (first annotation contains all text)
            original_text = texts[0].description.strip()
            
            # Extract word-level details
            word_details = []
            for text in texts[1:]:  # Skip first element (contains all text)
                vertices = [(vertex.x, vertex.y) for vertex in text.bounding_poly.vertices]
                word_details.append({
                    'text': text.description,
                    'bounding_box': vertices,
                    'confidence': 1.0  # Vision API doesn't provide confidence scores
                })
            
            # Detect language and translate if needed
            detected_language = self._detect_text_language(original_text)
            final_text, translated = self._translate_text_if_needed(original_text, detected_language)
            
            result = {
                'text': final_text,
                'original_text': original_text,
                'language': detected_language,
                'confidence': 0.95,  # High confidence for Google Vision
                'translated': translated,
                'word_details': word_details,
                'word_count': len(word_details)
            }
            
            logger.debug(f"OCR extracted {len(word_details)} words, language: {detected_language}")
            return result
            
        except Exception as e:
            logger.error(f"Text extraction failed: {e}")
            return self._create_empty_ocr_result()
    
    @exponential_backoff(max_retries=3, base_delay=1.0, max_delay=30.0)
    @handle_api_errors
    def analyze_image_content(self, image_input: Union[str, Path, np.ndarray]) -> Dict:
        """
        Analyze image content using Google Cloud Vision AI.
        
        Args:
            image_input: Path to image file or numpy array
            
        Returns:
            Dictionary containing image analysis results
        """
        try:
            # Convert input to bytes
            if isinstance(image_input, (str, Path)):
                with open(image_input, 'rb') as image_file:
                    content = image_file.read()
            elif isinstance(image_input, np.ndarray):
                _, encoded_image = cv2.imencode('.jpg', image_input)
                content = encoded_image.tobytes()
            else:
                raise ValueError("Unsupported image input type")
            
            image = vision.Image(content=content)
            
            # Perform various types of analysis
            features = [
                vision.Feature(type_=vision.Feature.Type.LABEL_DETECTION),
                vision.Feature(type_=vision.Feature.Type.OBJECT_LOCALIZATION),
                vision.Feature(type_=vision.Feature.Type.SAFE_SEARCH_DETECTION),
                vision.Feature(type_=vision.Feature.Type.IMAGE_PROPERTIES),
                vision.Feature(type_=vision.Feature.Type.WEB_DETECTION)
            ]
            
            request = vision.AnnotateImageRequest(image=image, features=features)
            response = self.vision_client.annotate_image(request=request)
            
            if response.error.message:
                error_msg = response.error.message.lower()
                if 'quota' in error_msg:
                    raise QuotaExceededError(f'Vision API quota exceeded: {response.error.message}')
                elif 'rate limit' in error_msg or '429' in error_msg:
                    raise RateLimitError(f'Vision API rate limit: {response.error.message}')
                elif 'unavailable' in error_msg or '503' in error_msg:
                    raise ServiceUnavailableError(f'Vision API unavailable: {response.error.message}')
                else:
                    raise APIError(f'Vision API error: {response.error.message}')
            
            # Process results
            labels = self._process_labels(response.label_annotations)
            objects = self._process_objects(response.localized_object_annotations)
            safety = self._process_safety(response.safe_search_annotation)
            properties = self._process_properties(response.image_properties_annotation)
            web_entities = self._process_web_entities(response.web_detection)
            
            result = {
                'labels': labels,
                'objects': objects,
                'safety_scores': safety,
                'dominant_colors': properties,
                'web_entities': web_entities,
                'content_category': self._classify_content(labels),
                'analysis_confidence': self._calculate_overall_confidence(labels, objects)
            }
            
            logger.debug(f"Image analysis completed. Found {len(labels)} labels, {len(objects)} objects")
            return result
            
        except Exception as e:
            logger.error(f"Image analysis failed: {e}")
            return self._create_empty_analysis_result()
    
    def process_frame_batch(self, frames: List[Dict]) -> List[Dict]:
        """
        Process multiple frames for OCR and analysis.
        
        Args:
            frames: List of frame dictionaries
            
        Returns:
            List of processed frame results
        """
        logger.info(f"Processing batch of {len(frames)} frames")
        
        results = []
        for idx, frame in enumerate(frames):
            try:
                # Extract text
                ocr_result = self.extract_text(frame.get('frame_path') or frame.get('frame_array'))
                
                # Analyze image content
                analysis_result = self.analyze_image_content(frame.get('frame_path') or frame.get('frame_array'))
                
                # Combine results
                combined_result = {
                    'frame_index': idx,
                    'timestamp': frame.get('timestamp', 0),
                    'ocr': ocr_result,
                    'analysis': analysis_result
                }
                
                results.append(combined_result)
                
                if (idx + 1) % 10 == 0:
                    logger.debug(f"Processed {idx + 1}/{len(frames)} frames")
                    
            except Exception as e:
                logger.error(f"Failed to process frame {idx}: {e}")
                results.append({
                    'frame_index': idx,
                    'timestamp': frame.get('timestamp', 0),
                    'ocr': self._create_empty_ocr_result(),
                    'analysis': self._create_empty_analysis_result(),
                    'error': str(e)
                })
        
        logger.info(f"Batch processing completed. Processed {len(results)} frames")
        return results
    
    def _detect_text_language(self, text: str) -> str:
        """Detect language of extracted text."""
        if not text or not self.translate_client:
            return 'unknown'
        
        try:
            detection = self.translate_client.detect_language(text)
            return detection['language']
        except Exception as e:
            logger.warning(f"Language detection failed: {e}")
            return 'unknown'
    
    def _translate_text_if_needed(self, text: str, language: str) -> tuple:
        """Translate text to English if needed with enhanced fallbacks."""
        if not text or not self.translate_client or language == 'en':
            return text, False
        
        # Clean text for better translation
        cleaned_text = self._clean_text_for_translation(text)
        if not cleaned_text:
            return text, False
        
        # Normalize language code for translation API
        normalized_language = self._normalize_language_code(language)
        if normalized_language == 'en':
            return text, False
        
        # Try multiple translation strategies
        for attempt, strategy in enumerate([
            ('detected_language', normalized_language),
            ('auto_detect', None),  # Let Google auto-detect
            ('fallback_common', self._get_fallback_language(normalized_language))
        ]):
            strategy_name, source_lang = strategy
            
            if source_lang is None and strategy_name != 'auto_detect':
                continue
                
            try:
                if strategy_name == 'auto_detect':
                    # Auto-detect language
                    translation = self.translate_client.translate(
                        cleaned_text,
                        target_language='en'
                    )
                else:
                    # Use specified source language
                    translation = self.translate_client.translate(
                        cleaned_text,
                        target_language='en',
                        source_language=source_lang
                    )
                
                translated_text = translation['translatedText']
                
                # Validate translation quality
                if self._is_valid_translation(cleaned_text, translated_text, normalized_language):
                    logger.debug(f"Successful translation using {strategy_name}: '{cleaned_text[:50]}...' -> '{translated_text[:50]}...'")
                    return translated_text, True
                else:
                    logger.debug(f"Translation quality check failed for {strategy_name}")
                    continue
                    
            except Exception as e:
                error_msg = str(e).lower()
                
                if 'not supported' in error_msg or 'invalid language' in error_msg:
                    logger.debug(f"Language {source_lang} not supported in translation strategy {strategy_name}: {e}")
                    continue
                elif 'quota' in error_msg or 'limit' in error_msg:
                    logger.warning(f"Translation quota/limit hit: {e}")
                    break  # Don't try other strategies if quota is hit
                else:
                    logger.debug(f"Translation attempt {attempt + 1} failed with {strategy_name}: {e}")
                    continue
        
        logger.warning(f"All translation strategies failed for text: '{text[:50]}...'")
        return text, False

    def _clean_text_for_translation(self, text: str) -> str:
        """Clean text to improve translation quality."""
        if not text:
            return ""
        
        # Remove excessive whitespace and special characters that don't help translation
        import re
        
        # Remove multiple spaces, tabs, newlines
        cleaned = re.sub(r'\s+', ' ', text)
        
        # Remove URLs (they don't need translation)
        cleaned = re.sub(r'http[s]?://\S+', '', cleaned)
        
        # Remove email addresses
        cleaned = re.sub(r'\S+@\S+\.\S+', '', cleaned)
        
        # Remove excessive punctuation
        cleaned = re.sub(r'[!@#$%^&*()]{3,}', '', cleaned)
        
        # Keep only printable characters
        cleaned = ''.join(char for char in cleaned if char.isprintable())
        
        # Trim and return only if substantial content remains
        cleaned = cleaned.strip()
        
        # Only translate if we have enough meaningful content
        if len(cleaned) < 3 or not any(c.isalpha() for c in cleaned):
            return ""
        
        return cleaned

    def _get_fallback_language(self, language_code: str) -> str:
        """Get fallback language for common language families."""
        fallback_mapping = {
            # Indian languages - try Hindi as fallback
            'ta': 'hi',  # Tamil -> Hindi
            'te': 'hi',  # Telugu -> Hindi  
            'kn': 'hi',  # Kannada -> Hindi
            'ml': 'hi',  # Malayalam -> Hindi
            'bn': 'hi',  # Bengali -> Hindi
            'mr': 'hi',  # Marathi -> Hindi
            'gu': 'hi',  # Gujarati -> Hindi
            'pa': 'hi',  # Punjabi -> Hindi
            'or': 'hi',  # Odia -> Hindi
            'as': 'hi',  # Assamese -> Hindi
            
            # Chinese variants
            'zh-cn': 'zh',
            'zh-tw': 'zh',
            
            # Arabic variants  
            'ar-sa': 'ar',
            'ar-ae': 'ar',
        }
        
        return fallback_mapping.get(language_code, language_code)

    def _is_valid_translation(self, original: str, translated: str, source_language: str) -> bool:
        """Validate translation quality with heuristics."""
        if not translated or not original:
            return False
        
        # Check if translation is too similar to original (might indicate failed translation)
        if original.lower() == translated.lower():
            return False
        
        # Check if translation is reasonable length compared to original
        length_ratio = len(translated) / len(original)
        if length_ratio > 5.0 or length_ratio < 0.2:  # Extremely long/short translations are suspect
            return False
        
        # Check if translation contains mostly original script (indicates poor translation)
        if source_language in ['hi', 'ta', 'te', 'kn', 'ml', 'bn', 'gu', 'pa']:
            # For Indic languages, good translation should have mostly Latin characters
            latin_chars = sum(1 for c in translated if ord(c) < 256)
            total_chars = len(translated)
            
            if total_chars > 0 and (latin_chars / total_chars) < 0.7:
                return False
        
        return True
    
    def _normalize_language_code(self, language_code: str) -> str:
        """
        Normalize language codes for Google Translate API compatibility.
        
        Args:
            language_code: Raw language code from detection
            
        Returns:
            Normalized language code compatible with Translate API
        """
        # Handle extended language codes (e.g., hi-Latn -> hi)
        base_language = language_code.split('-')[0].lower()
        
        # Map common language codes
        language_mapping = {
            'hi': 'hi',  # Hindi
            'en': 'en',  # English  
            'ta': 'ta',  # Tamil
            'te': 'te',  # Telugu
            'bn': 'bn',  # Bengali
            'ur': 'ur',  # Urdu
            'pa': 'pa',  # Punjabi
            'gu': 'gu',  # Gujarati
            'kn': 'kn',  # Kannada
            'ml': 'ml',  # Malayalam
            'or': 'or',  # Odia
            'as': 'as',  # Assamese
            'mr': 'mr',  # Marathi
            'sa': 'sa',  # Sanskrit
            'ne': 'ne',  # Nepali
            'si': 'si',  # Sinhala
            'my': 'my',  # Myanmar
            'th': 'th',  # Thai
            'vi': 'vi',  # Vietnamese
            'zh': 'zh',  # Chinese
            'ja': 'ja',  # Japanese
            'ko': 'ko',  # Korean
            'ar': 'ar',  # Arabic
            'fa': 'fa',  # Persian
            'tr': 'tr',  # Turkish
            'ru': 'ru',  # Russian
            'fr': 'fr',  # French
            'de': 'de',  # German
            'es': 'es',  # Spanish
            'pt': 'pt',  # Portuguese
            'it': 'it',  # Italian
        }
        
        return language_mapping.get(base_language, base_language)
    
    def _process_labels(self, label_annotations) -> List[Dict]:
        """Process label detection results."""
        return [
            {
                'description': label.description,
                'confidence': label.score,
                'topicality': getattr(label, 'topicality', 0.0)
            }
            for label in label_annotations
        ]
    
    def _process_objects(self, object_annotations) -> List[Dict]:
        """Process object localization results."""
        return [
            {
                'name': obj.name,
                'confidence': obj.score,
                'bounding_box': [(vertex.x, vertex.y) for vertex in obj.bounding_poly.normalized_vertices]
            }
            for obj in object_annotations
        ]
    
    def _process_safety(self, safe_search_annotation) -> Dict:
        """Process safe search results."""
        if not safe_search_annotation:
            return {}
        
        return {
            'adult': safe_search_annotation.adult.name,
            'spoof': safe_search_annotation.spoof.name,
            'medical': safe_search_annotation.medical.name,
            'violence': safe_search_annotation.violence.name,
            'racy': safe_search_annotation.racy.name
        }
    
    def _process_properties(self, properties_annotation) -> List[Dict]:
        """Process image properties."""
        if not properties_annotation or not properties_annotation.dominant_colors:
            return []
        
        return [
            {
                'color': {
                    'red': color.color.red,
                    'green': color.color.green,
                    'blue': color.color.blue
                },
                'score': color.score,
                'pixel_fraction': color.pixel_fraction
            }
            for color in properties_annotation.dominant_colors.colors[:5]  # Top 5 colors
        ]
    
    def _process_web_entities(self, web_detection) -> List[Dict]:
        """Process web detection results."""
        if not web_detection or not web_detection.web_entities:
            return []
        
        return [
            {
                'entity_id': entity.entity_id,
                'description': entity.description,
                'score': entity.score
            }
            for entity in web_detection.web_entities[:10]  # Top 10 entities
        ]
    
    def _classify_content(self, labels: List[Dict]) -> str:
        """Classify content based on detected labels and advanced matching."""
        if not labels:
            return 'other'
        
        # Get all text content for analysis
        all_text = ' '.join([label['description'].lower() for label in labels])
        
        # Score each category based on comprehensive keyword matching
        category_scores = {}
        
        # Get categories from config if available
        try:
            from ..config.settings import Config
            config = Config()
            categories = config.CONTENT_CATEGORIES
        except:
            # Fallback categories
            categories = {
                'social': ['facebook', 'instagram', 'twitter', 'chat', 'message', 'social'],
                'entertainment': ['youtube', 'netflix', 'game', 'music', 'video', 'entertainment'],
                'educational': ['study', 'learn', 'tutorial', 'education', 'book', 'knowledge'],
                'productive': ['work', 'business', 'document', 'office', 'professional'],
                'shopping': ['shopping', 'buy', 'amazon', 'store', 'purchase'],
                'news': ['news', 'article', 'information', 'update'],
                'other': []
            }
        
        # Initialize scores
        for category in categories.keys():
            category_scores[category] = 0.0
        
        # Advanced scoring with multiple factors
        for label in labels:
            description = label['description'].lower()
            confidence = label['confidence']
            
            # Check each category
            for category, keywords in categories.items():
                if category == 'other':
                    continue
                    
                # Calculate keyword match score
                keyword_matches = 0
                exact_matches = 0
                
                for keyword in keywords:
                    keyword_lower = keyword.lower()
                    
                    # Exact match (higher weight)
                    if keyword_lower == description:
                        exact_matches += 1
                        category_scores[category] += confidence * 2.0
                    
                    # Partial match
                    elif keyword_lower in description or description in keyword_lower:
                        keyword_matches += 1
                        category_scores[category] += confidence * 1.0
                    
                    # Fuzzy matching for brands/platforms
                    elif len(keyword_lower) > 3 and self._fuzzy_match(keyword_lower, description):
                        keyword_matches += 1
                        category_scores[category] += confidence * 0.8
        
        # Apply additional text-based analysis
        self._apply_text_based_scoring(all_text, category_scores, categories)
        
        # Find best category
        if category_scores:
            best_category = max(category_scores, key=category_scores.get)
            best_score = category_scores[best_category]
            
            # Only return non-other if confidence is reasonable
            if best_score > 0.3 and best_category != 'other':
                return best_category
        
        return 'other'
    
    def _fuzzy_match(self, keyword: str, text: str, threshold: float = 0.7) -> bool:
        """Simple fuzzy matching for brand/platform names."""
        if len(keyword) < 3 or len(text) < 3:
            return False
        
        # Simple character overlap ratio
        common_chars = set(keyword) & set(text)
        overlap_ratio = len(common_chars) / max(len(set(keyword)), len(set(text)))
        
        return overlap_ratio >= threshold
    
    def _apply_text_based_scoring(self, text: str, category_scores: Dict, categories: Dict):
        """Apply additional scoring based on full text analysis."""
        # Common screen elements that indicate categories
        screen_indicators = {
            'social': [
                'notification', 'like', 'comment', 'share', 'follow', 'friend', 
                'post', 'story', 'feed', 'timeline', 'profile', 'dm'
            ],
            'entertainment': [
                'play', 'pause', 'volume', 'video player', 'stream', 'episode',
                'season', 'playlist', 'subscribe', 'watch', 'listen'
            ],
            'educational': [
                'chapter', 'lesson', 'course', 'quiz', 'assignment', 'grade',
                'classroom', 'lecture', 'notes', 'textbook'
            ],
            'productive': [
                'document', 'spreadsheet', 'presentation', 'email', 'calendar',
                'meeting', 'task', 'project', 'deadline', 'file'
            ],
            'shopping': [
                'add to cart', 'buy now', 'checkout', 'price', 'discount',
                'delivery', 'product', 'review', 'rating', 'wishlist'
            ],
            'news': [
                'breaking', 'headline', 'article', 'reporter', 'published',
                'updated', 'source', 'category', 'section'
            ],
            'financial': [
                'balance', 'account', 'transaction', 'payment', 'transfer',
                'invest', 'portfolio', 'stock', 'fund', 'bank'
            ]
        }
        
        # Score based on screen indicators
        for category, indicators in screen_indicators.items():
            if category in category_scores:
                for indicator in indicators:
                    if indicator.lower() in text:
                        category_scores[category] += 0.5
    
    def _calculate_overall_confidence(self, labels: List[Dict], objects: List[Dict]) -> float:
        """Calculate overall analysis confidence."""
        confidences = []
        
        # Add label confidences
        confidences.extend([label['confidence'] for label in labels])
        
        # Add object confidences
        confidences.extend([obj['confidence'] for obj in objects])
        
        return sum(confidences) / len(confidences) if confidences else 0.0
    
    def _create_empty_ocr_result(self) -> Dict:
        """Create empty OCR result."""
        return {
            'text': '',
            'original_text': '',
            'language': 'unknown',
            'confidence': 0.0,
            'translated': False,
            'word_details': [],
            'word_count': 0
        }
    
    def _create_empty_analysis_result(self) -> Dict:
        """Create empty analysis result."""
        return {
            'labels': [],
            'objects': [],
            'safety_scores': {},
            'dominant_colors': [],
            'web_entities': [],
            'content_category': 'other',
            'analysis_confidence': 0.0
        }