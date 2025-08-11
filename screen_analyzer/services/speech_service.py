"""
Google Cloud Speech-to-Text service integration.
"""

import os
import time
from typing import List, Dict, Optional, Union
from pathlib import Path

try:
    from google.cloud import speech
    from google.cloud import translate_v2 as translate
    GOOGLE_SERVICES_AVAILABLE = True
except ImportError:
    GOOGLE_SERVICES_AVAILABLE = False

from ..config.settings import Config
from ..utils.exceptions import (
    APIError, AuthenticationError, ServiceUnavailableError,
    NetworkError, RateLimitError, QuotaExceededError
)
from ..utils.logger import logger
from ..utils.retry import exponential_backoff, handle_api_errors, RetryManager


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
    
    @exponential_backoff(max_retries=3, base_delay=2.0, max_delay=60.0)
    @handle_api_errors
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
            
            # Start with English as fallback
            fallback_languages = ['en-US']
            
            for language_code in self.config.SUPPORTED_LANGUAGES + fallback_languages:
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
                    error_msg = str(e).lower()
                    if any(pattern in error_msg for pattern in ["not supported", "400", "invalid language"]):
                        logger.debug(f"Language {language_code} not supported by Speech API: {e}")
                        continue
                    elif any(pattern in error_msg for pattern in ["quota", "limit exceeded"]):
                        logger.error(f"Quota exceeded for language {language_code}: {e}")
                        raise QuotaExceededError(f"Speech API quota exceeded: {e}")
                    elif any(pattern in error_msg for pattern in ["rate limit", "429", "too many requests"]):
                        logger.warning(f"Rate limited for language {language_code}: {e}")
                        raise RateLimitError(f"Speech API rate limit: {e}")
                    elif any(pattern in error_msg for pattern in ["unavailable", "503", "service"]):
                        logger.warning(f"Speech service unavailable for language {language_code}: {e}")
                        raise ServiceUnavailableError(f"Speech API unavailable: {e}")
                    else:
                        logger.warning(f"Recognition failed for {language_code}: {e}")
                        continue
            
            if not best_result:
                logger.warning("No transcription results found with any language")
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
            segment_success = False
            max_segment_retries = 2  # Fewer retries per segment
            
            for segment_attempt in range(max_segment_retries + 1):
                try:
                    logger.debug(f"Processing segment {idx + 1}/{len(audio_segments)}, attempt {segment_attempt + 1}")
                    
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
                    
                    segment_success = True
                    break  # Success, exit retry loop
                    
                except (QuotaExceededError, AuthenticationError) as e:
                    # Don't retry on quota or auth errors
                    logger.error(f"Non-retryable error for segment {idx}: {e}")
                    break
                    
                except (RateLimitError, ServiceUnavailableError, NetworkError) as e:
                    if segment_attempt >= max_segment_retries:
                        logger.error(f"Max retries exceeded for segment {idx}: {e}")
                        break
                    else:
                        wait_time = 2 ** segment_attempt
                        logger.warning(f"Retrying segment {idx} in {wait_time}s due to: {e}")
                        time.sleep(wait_time)
                        
                except Exception as e:
                    logger.error(f"Unexpected error processing segment {idx}: {e}")
                    break
            
            # Clean up segment file regardless of success/failure
            try:
                os.remove(segment['segment_path'])
            except OSError:
                pass
            
            # If segment processing failed, add empty result
            if not segment_success:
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
        """Translate text to English if needed with enhanced fallbacks."""
        if not text or not self.translate_client:
            return text, False
        
        # Clean and prepare text for translation
        cleaned_text = self._clean_text_for_translation(text)
        if not cleaned_text:
            return text, False
        
        # Check if translation is needed
        normalized_lang = self._normalize_language_code(language)
        if normalized_lang == 'en':
            return text, False
        
        # Try multiple translation approaches with retry logic
        translation_strategies = [
            ('specific_language', normalized_lang),
            ('auto_detect', None),
            ('fallback_language', self._get_speech_fallback_language(normalized_lang)),
            ('base_language', normalized_lang.split('-')[0] if '-' in normalized_lang else normalized_lang)
        ]
        
        for attempt, (strategy_name, source_lang) in enumerate(translation_strategies):
            if source_lang is None and strategy_name != 'auto_detect':
                continue
                
            if source_lang == 'en':  # Skip if fallback is English
                continue
                
            try:
                with RetryManager(
                    operation_name=f"translate_audio_text_{strategy_name}",
                    max_retries=2,
                    base_delay=1.0
                ) as retry_mgr:
                    
                    while retry_mgr.should_retry():
                        with retry_mgr:
                            if strategy_name == 'auto_detect':
                                # Let Google auto-detect the language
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
                            
                            translated_text = translation.get('translatedText', '')
                            detected_lang = translation.get('detectedSourceLanguage', source_lang)
                            
                            # Validate translation quality
                            if self._is_valid_audio_translation(cleaned_text, translated_text, source_lang or detected_lang):
                                logger.debug(
                                    f"Successful audio translation using {strategy_name} "
                                    f"(detected: {detected_lang}): '{cleaned_text[:50]}...' -> '{translated_text[:50]}...'"
                                )
                                return translated_text, True
                            else:
                                logger.debug(f"Audio translation quality check failed for {strategy_name}")
                                break  # Don't retry, try next strategy
                                
            except Exception as e:
                error_msg = str(e).lower()
                
                if any(pattern in error_msg for pattern in ['not supported', 'invalid language', 'language pair']):
                    logger.debug(f"Language {source_lang} not supported in strategy {strategy_name}: {e}")
                    continue  # Try next strategy
                elif any(pattern in error_msg for pattern in ['quota', 'limit exceeded']):
                    logger.warning(f"Translation quota/limit exceeded: {e}")
                    break  # Don't try other strategies
                else:
                    logger.debug(f"Audio translation attempt failed with {strategy_name}: {e}")
                    continue
        
        logger.warning(f"All audio translation strategies failed for text: '{text[:50]}...'")
        return text, False

    def _clean_text_for_translation(self, text: str) -> str:
        """Clean transcribed text to improve translation quality."""
        if not text:
            return ""
        
        import re
        
        # Remove transcription artifacts and clean text
        cleaned = text.strip()
        
        # Remove common speech recognition artifacts
        cleaned = re.sub(r'\[.*?\]', '', cleaned)  # Remove bracketed notes
        cleaned = re.sub(r'\(.*?\)', '', cleaned)  # Remove parenthetical notes
        cleaned = re.sub(r'\.{2,}', '.', cleaned)  # Multiple dots to single dot
        cleaned = re.sub(r'\s+', ' ', cleaned)     # Multiple spaces to single space
        
        # Remove excessive punctuation that might confuse translation
        cleaned = re.sub(r'[?!]{2,}', '?', cleaned)
        cleaned = re.sub(r'[,]{2,}', ',', cleaned)
        
        # Keep only meaningful content
        cleaned = cleaned.strip()
        
        # Only translate if we have substantial content
        if len(cleaned) < 5 or not any(c.isalpha() for c in cleaned):
            return ""
        
        return cleaned

    def _get_speech_fallback_language(self, language_code: str) -> str:
        """Get fallback language for speech recognition language codes."""
        fallback_mapping = {
            # Indian language fallbacks
            'ta-IN': 'hi-IN',  # Tamil -> Hindi
            'te-IN': 'hi-IN',  # Telugu -> Hindi
            'kn-IN': 'hi-IN',  # Kannada -> Hindi
            'ml-IN': 'hi-IN',  # Malayalam -> Hindi
            'bn-IN': 'hi-IN',  # Bengali -> Hindi
            'mr-IN': 'hi-IN',  # Marathi -> Hindi
            
            # Base language as fallback
            'hi-IN': 'hi',
            'en-US': 'en',
            'en-GB': 'en',
        }
        
        return fallback_mapping.get(language_code, language_code.split('-')[0] if '-' in language_code else language_code)

    def _is_valid_audio_translation(self, original: str, translated: str, source_language: str) -> bool:
        """Validate audio translation quality."""
        if not translated or not original:
            return False
        
        # Check if translation is identical (might indicate no translation occurred)
        if original.strip().lower() == translated.strip().lower():
            return False
        
        # Check reasonable length ratio for audio transcriptions
        length_ratio = len(translated) / len(original)
        if length_ratio > 10.0 or length_ratio < 0.1:  # Very loose bounds for speech
            return False
        
        # Check if translation looks reasonable (has mixed case, proper punctuation)
        if translated.isupper() or translated.islower():
            # All caps or all lowercase might indicate poor translation
            if len(translated) > 20:  # Only for longer texts
                return False
        
        return True
    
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