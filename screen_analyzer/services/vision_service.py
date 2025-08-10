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
from ..utils.exceptions import APIError, AuthenticationError
from ..utils.logger import logger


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
        """Translate text to English if needed."""
        if not text or not self.translate_client or language == 'en':
            return text, False
        
        # Normalize language code for translation API
        normalized_language = self._normalize_language_code(language)
        if normalized_language == 'en':
            return text, False
        
        try:
            translation = self.translate_client.translate(
                text,
                target_language='en',
                source_language=normalized_language
            )
            return translation['translatedText'], True
        except Exception as e:
            logger.warning(f"Text translation failed: {e}")
            return text, False
    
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
        """Classify content based on detected labels."""
        if not labels:
            return 'other'
        
        # Map labels to categories
        category_mapping = {
            'educational': ['text', 'book', 'document', 'learning', 'study', 'academic'],
            'entertainment': ['movie', 'video', 'game', 'music', 'entertainment'],
            'social': ['person', 'people', 'social', 'communication', 'chat'],
            'productive': ['computer', 'laptop', 'office', 'work', 'business'],
            'shopping': ['product', 'shopping', 'store', 'retail'],
            'news': ['news', 'newspaper', 'article', 'information']
        }
        
        # Score each category
        category_scores = {category: 0 for category in category_mapping.keys()}
        
        for label in labels:
            description = label['description'].lower()
            confidence = label['confidence']
            
            for category, keywords in category_mapping.items():
                if any(keyword in description for keyword in keywords):
                    category_scores[category] += confidence
        
        # Return category with highest score
        if max(category_scores.values()) > 0:
            return max(category_scores, key=category_scores.get)
        
        return 'other'
    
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