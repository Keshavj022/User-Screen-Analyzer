"""
Google Cloud Speech-to-Text service integration.
"""

import os
from typing import List, Dict, Optional, Union
from pathlib import Path

try:
    from google.cloud import speech
    from google.cloud import translate_v2 as translate
    GOOGLE_SERVICES_AVAILABLE = True
except ImportError:
    GOOGLE_SERVICES_AVAILABLE = False

from ..config.settings import Config
from ..utils.exceptions import APIError, AuthenticationError
from ..utils.logger import logger


class SpeechService:
    """Google Cloud Speech-to-Text service for audio transcription."""
    
    def __init__(self, config: Config):
        self.config = config
        self.speech_client = None
        self.translate_client = None
        self._initialize_clients()
    
    def _initialize_clients(self) -> None:
        """Initialize Google Cloud clients."""
        if not GOOGLE_SERVICES_AVAILABLE:
            raise ImportError("Google Cloud libraries not available. Please install google-cloud-speech and google-cloud-translate")
        
        try:
            self.speech_client = speech.SpeechClient()
            self.translate_client = translate.Client()
            logger.info("Google Cloud Speech and Translate clients initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Google Cloud clients: {e}")
            raise AuthenticationError(f"Authentication failed: {e}")
    
    def transcribe_audio(self, audio_path: Union[str, Path]) -> Dict:
        """
        Transcribe audio file using Google Cloud Speech-to-Text.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Dictionary containing transcription results
        """
        audio_path = Path(audio_path)
        
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        try:
            logger.info(f"Starting transcription for: {audio_path}")
            
            # Read audio file
            with open(audio_path, 'rb') as audio_file:
                content = audio_file.read()
            
            audio = speech.RecognitionAudio(content=content)
            
            # Try multiple language configurations for best results
            results = []
            best_result = None
            best_confidence = 0.0
            detected_language = 'unknown'
            
            for language_code in self.config.SUPPORTED_LANGUAGES:
                try:
                    config = speech.RecognitionConfig(
                        encoding=speech.RecognitionConfig.AudioEncoding.FLAC,
                        sample_rate_hertz=self.config.AUDIO_SAMPLE_RATE,
                        language_code=language_code,
                        model=self.config.SPEECH_MODEL,
                        use_enhanced=True,
                        enable_automatic_punctuation=True,
                        enable_spoken_punctuation=True,
                        max_alternatives=1
                    )
                    
                    response = self.speech_client.recognize(config=config, audio=audio)
                    
                    if response.results:
                        for result in response.results:
                            if result.alternatives:
                                alternative = result.alternatives[0]
                                confidence = alternative.confidence
                                
                                if confidence > best_confidence:
                                    best_confidence = confidence
                                    best_result = alternative.transcript
                                    detected_language = language_code
                
                except Exception as e:
                    logger.warning(f"Recognition failed for {language_code}: {e}")
                    continue
            
            if not best_result:
                logger.warning("No transcription results found")
                return self._create_empty_result()
            
            # Translate to English if needed
            final_text, translated = self._translate_if_needed(best_result, detected_language)
            
            result = {
                'text': final_text,
                'original_text': best_result,
                'language': detected_language,
                'confidence': best_confidence,
                'translated': translated,
                'duration': self._get_audio_duration(audio_path)
            }
            
            logger.info(f"Transcription completed. Language: {detected_language}, Confidence: {best_confidence:.2f}")
            return result
            
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            raise APIError(f"Speech-to-text failed: {e}")
    
    def transcribe_segments(self, audio_segments: List[Dict]) -> Dict:
        """
        Transcribe multiple audio segments.
        
        Args:
            audio_segments: List of audio segment information
            
        Returns:
            Combined transcription results
        """
        logger.info(f"Transcribing {len(audio_segments)} audio segments")
        
        transcriptions = []
        successful_count = 0
        translation_count = 0
        
        for idx, segment in enumerate(audio_segments):
            try:
                logger.debug(f"Processing segment {idx + 1}/{len(audio_segments)}")
                
                result = self.transcribe_audio(segment['segment_path'])
                result.update({
                    'start_time': segment['start_time'],
                    'end_time': segment['end_time'],
                    'segment_index': idx
                })
                
                transcriptions.append(result)
                
                if result['text']:
                    successful_count += 1
                
                if result['translated']:
                    translation_count += 1
                
                # Clean up segment file
                try:
                    os.remove(segment['segment_path'])
                except OSError:
                    pass
                
            except Exception as e:
                logger.error(f"Failed to process segment {idx}: {e}")
                transcriptions.append(self._create_empty_result(
                    start_time=segment.get('start_time', 0),
                    end_time=segment.get('end_time', 0),
                    segment_index=idx
                ))
        
        # Combine results
        combined_text = ' '.join([t['text'] for t in transcriptions if t['text']])
        combined_original = ' '.join([t['original_text'] for t in transcriptions if t['original_text']])
        
        # Determine primary language
        languages = [t['language'] for t in transcriptions if t['language'] != 'unknown']
        primary_language = max(set(languages), key=languages.count) if languages else 'unknown'
        
        result = {
            'transcriptions': transcriptions,
            'combined_text': combined_text,
            'combined_original_text': combined_original,
            'primary_language': self._normalize_language_code(primary_language),
            'total_segments': len(transcriptions),
            'successful_segments': successful_count,
            'translated_segments': translation_count,
            'average_confidence': sum([t['confidence'] for t in transcriptions]) / len(transcriptions) if transcriptions else 0
        }
        
        logger.info(f"Segment transcription completed. Success rate: {successful_count}/{len(audio_segments)}")
        return result
    
    def _translate_if_needed(self, text: str, language: str) -> tuple:
        """Translate text to English if needed."""
        if not text or not self.translate_client:
            return text, False
        
        # Check if translation is needed
        normalized_lang = self._normalize_language_code(language)
        if normalized_lang == 'en':
            return text, False
        
        try:
            translation = self.translate_client.translate(
                text,
                target_language='en',
                source_language=normalized_lang
            )
            
            translated_text = translation['translatedText']
            logger.debug(f"Translated {normalized_lang} to English: '{text[:50]}...' -> '{translated_text[:50]}...'")
            return translated_text, True
            
        except Exception as e:
            logger.warning(f"Translation failed: {e}")
            return text, False
    
    def _normalize_language_code(self, language_code: str) -> str:
        """Normalize language code for translation."""
        # Handle extended language codes by taking the base language
        base_language = language_code.split('-')[0].lower()
        
        # Direct mappings for common speech recognition language codes
        mapping = {
            'hi-IN': 'hi',
            'en-US': 'en', 
            'ta-IN': 'ta',
            'te-IN': 'te',
            'bn-IN': 'bn'
        }
        
        # First try exact match, then use base language
        if language_code in mapping:
            return mapping[language_code]
        else:
            return base_language
    
    def _get_audio_duration(self, audio_path: Path) -> float:
        """Get audio file duration."""
        try:
            import librosa
            duration = librosa.get_duration(filename=str(audio_path))
            return duration
        except ImportError:
            logger.warning("librosa not available, cannot determine audio duration")
            return 0.0
        except Exception as e:
            logger.warning(f"Failed to get audio duration: {e}")
            return 0.0
    
    def _create_empty_result(self, **kwargs) -> Dict:
        """Create empty transcription result."""
        result = {
            'text': '',
            'original_text': '',
            'language': 'unknown',
            'confidence': 0.0,
            'translated': False,
            'duration': 0.0
        }
        result.update(kwargs)
        return result