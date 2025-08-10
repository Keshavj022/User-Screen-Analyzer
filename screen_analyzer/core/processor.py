"""
Media processing utilities for video and audio extraction.
"""

import os
import cv2
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from datetime import timedelta

try:
    import librosa
    import soundfile as sf
    import ffmpeg
    AUDIO_PROCESSING_AVAILABLE = True
except ImportError:
    AUDIO_PROCESSING_AVAILABLE = False

from ..config.settings import Config
from ..utils.exceptions import MediaProcessingError, FileFormatError, ResourceLimitError
from ..utils.logger import logger


class MediaProcessor:
    """Handles video and audio processing operations."""
    
    def __init__(self, config: Config):
        self.config = config
        self._validate_dependencies()
    
    def _validate_dependencies(self) -> None:
        """Validate required dependencies."""
        if not AUDIO_PROCESSING_AVAILABLE:
            logger.warning("Audio processing libraries not available. Audio features will be disabled.")
    
    def extract_video_info(self, video_path: Union[str, Path]) -> Dict:
        """
        Extract basic information from video file.
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary containing video metadata
        """
        video_path = Path(video_path)
        
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        # Check file size
        file_size_mb = video_path.stat().st_size / (1024 * 1024)
        if file_size_mb > self.config.MAX_FILE_SIZE_MB:
            raise ResourceLimitError(f"File size ({file_size_mb:.1f}MB) exceeds limit ({self.config.MAX_FILE_SIZE_MB}MB)")
        
        try:
            cap = cv2.VideoCapture(str(video_path))
            
            if not cap.isOpened():
                raise MediaProcessingError(f"Cannot open video file: {video_path}")
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = frame_count / fps if fps > 0 else 0
            
            cap.release()
            
            # Check duration limit
            if duration > self.config.MAX_VIDEO_DURATION:
                raise ResourceLimitError(f"Video duration ({duration:.1f}s) exceeds limit ({self.config.MAX_VIDEO_DURATION}s)")
            
            video_info = {
                'file_path': str(video_path),
                'file_size_mb': file_size_mb,
                'fps': fps,
                'frame_count': frame_count,
                'width': width,
                'height': height,
                'duration': duration,
                'duration_formatted': str(timedelta(seconds=int(duration))),
                'aspect_ratio': width / height if height > 0 else 0,
                'total_pixels': width * height
            }
            
            logger.info(f"Video info extracted: {duration:.1f}s, {width}x{height}, {fps} FPS")
            return video_info
            
        except Exception as e:
            logger.error(f"Failed to extract video info: {e}")
            raise MediaProcessingError(f"Video info extraction failed: {e}")
    
    def extract_frames(self, video_path: Union[str, Path]) -> pd.DataFrame:
        """
        Extract frames from video based on configured sample rate.
        
        Args:
            video_path: Path to video file
            
        Returns:
            DataFrame containing frame information
        """
        video_path = Path(video_path)
        
        try:
            logger.info(f"Starting frame extraction from: {video_path}")
            
            # Get video info first
            video_info = self.extract_video_info(video_path)
            
            cap = cv2.VideoCapture(str(video_path))
            
            if not cap.isOpened():
                raise MediaProcessingError(f"Cannot open video for frame extraction: {video_path}")
            
            fps = video_info['fps']
            frame_interval = int(fps * self.config.FRAME_SAMPLE_RATE) if fps > 0 else 30
            
            frames_data = []
            frame_number = 0
            extracted_count = 0
            
            logger.info(f"Extracting frames every {self.config.FRAME_SAMPLE_RATE}s (interval: {frame_interval} frames)")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Extract frame at specified intervals
                if frame_number % frame_interval == 0:
                    timestamp = frame_number / fps if fps > 0 else extracted_count * self.config.FRAME_SAMPLE_RATE
                    
                    # Save frame to disk for memory optimization
                    frame_filename = Path(self.config.FRAMES_DIR) / f"frame_{extracted_count:06d}_{timestamp:.2f}s.jpg"
                    
                    # Save frame image
                    success = cv2.imwrite(str(frame_filename), frame)
                    if not success:
                        logger.warning(f"Failed to save frame {extracted_count}")
                        continue
                    
                    # Create frame data entry
                    frame_data = {
                        'frame_number': extracted_count,
                        'timestamp': timestamp,
                        'timestamp_formatted': str(timedelta(seconds=int(timestamp))),
                        'frame_path': str(frame_filename),
                        'frame_array': frame.copy() if not self.config.CLEANUP_FRAMES_AFTER_PROCESSING else None,
                        'width': frame.shape[1],
                        'height': frame.shape[0],
                        'channels': frame.shape[2] if len(frame.shape) > 2 else 1
                    }
                    
                    frames_data.append(frame_data)
                    extracted_count += 1
                    
                    if extracted_count % 50 == 0:
                        logger.debug(f"Extracted {extracted_count} frames...")
                
                frame_number += 1
            
            cap.release()
            
            # Convert to DataFrame
            frames_df = pd.DataFrame(frames_data)
            
            logger.info(f"Frame extraction completed: {len(frames_df)} frames from {video_info['duration_formatted']}")
            return frames_df
            
        except Exception as e:
            logger.error(f"Frame extraction failed: {e}")
            raise MediaProcessingError(f"Frame extraction failed: {e}")
    
    def extract_audio(self, video_path: Union[str, Path]) -> Optional[str]:
        """
        Extract audio from video file.
        
        Args:
            video_path: Path to video file
            
        Returns:
            Path to extracted audio file or None if extraction fails
        """
        if not AUDIO_PROCESSING_AVAILABLE:
            logger.warning("Audio processing not available")
            return None
        
        video_path = Path(video_path)
        
        try:
            logger.info(f"Extracting audio from: {video_path}")
            
            # Generate audio filename
            audio_filename = Path(self.config.AUDIO_DIR) / f"extracted_audio_{video_path.stem}.{self.config.AUDIO_ENCODING.lower()}"
            
            # Extract audio using ffmpeg
            (
                ffmpeg
                .input(str(video_path))
                .output(
                    str(audio_filename),
                    acodec='flac' if self.config.AUDIO_ENCODING.upper() == 'FLAC' else 'pcm_s16le',
                    ac=1,  # Mono channel
                    ar=self.config.AUDIO_SAMPLE_RATE
                )
                .overwrite_output()
                .run(quiet=True, capture_stdout=True, capture_stderr=True)
            )
            
            logger.info(f"Audio extracted to: {audio_filename}")
            return str(audio_filename)
            
        except ffmpeg.Error as e:
            logger.error(f"FFmpeg audio extraction failed: {e.stderr.decode() if e.stderr else str(e)}")
            return None
        except Exception as e:
            logger.error(f"Audio extraction failed: {e}")
            return None
    
    def create_audio_segments(self, audio_path: Union[str, Path], segment_length: Optional[int] = None) -> List[Dict]:
        """
        Split audio into segments for processing.
        
        Args:
            audio_path: Path to audio file
            segment_length: Length of each segment in seconds
            
        Returns:
            List of audio segment information
        """
        if not AUDIO_PROCESSING_AVAILABLE:
            logger.warning("Audio processing not available")
            return []
        
        audio_path = Path(audio_path)
        
        if not audio_path.exists():
            logger.error(f"Audio file not found: {audio_path}")
            return []
        
        if segment_length is None:
            segment_length = self.config.AUDIO_SEGMENT_LENGTH
        
        try:
            logger.info(f"Creating audio segments from: {audio_path}")
            
            # Load audio using librosa
            audio_data, sample_rate = librosa.load(str(audio_path), sr=self.config.AUDIO_SAMPLE_RATE)
            duration = len(audio_data) / sample_rate
            
            segments = []
            for start_time in range(0, int(duration), segment_length):
                end_time = min(start_time + segment_length, duration)
                
                # Extract segment
                start_sample = int(start_time * sample_rate)
                end_sample = int(end_time * sample_rate)
                segment_data = audio_data[start_sample:end_sample]
                
                # Save segment
                segment_path = Path(self.config.AUDIO_DIR) / f"segment_{int(start_time):04d}_{int(end_time):04d}.{self.config.AUDIO_ENCODING.lower()}"
                
                # Write audio segment
                sf.write(str(segment_path), segment_data, self.config.AUDIO_SAMPLE_RATE, format=self.config.AUDIO_ENCODING.upper())
                
                segments.append({
                    'start_time': start_time,
                    'end_time': end_time,
                    'duration': end_time - start_time,
                    'segment_path': str(segment_path),
                    'sample_rate': sample_rate,
                    'channels': 1
                })
            
            logger.info(f"Created {len(segments)} audio segments")
            return segments
            
        except Exception as e:
            logger.error(f"Audio segmentation failed: {e}")
            return []
    
    def cleanup_temporary_files(self) -> None:
        """Clean up temporary files created during processing."""
        try:
            # Clean up frame files
            frame_files = list(Path(self.config.FRAMES_DIR).glob("frame_*.jpg"))
            for frame_file in frame_files:
                try:
                    frame_file.unlink()
                except OSError:
                    pass
            
            # Clean up audio segment files
            audio_files = list(Path(self.config.AUDIO_DIR).glob("segment_*.flac"))
            audio_files.extend(Path(self.config.AUDIO_DIR).glob("segment_*.wav"))
            
            for audio_file in audio_files:
                try:
                    audio_file.unlink()
                except OSError:
                    pass
            
            logger.info(f"Cleaned up {len(frame_files)} frame files and {len(audio_files)} audio files")
            
        except Exception as e:
            logger.warning(f"Cleanup failed: {e}")
    
    def validate_media_file(self, media_path: Union[str, Path]) -> Tuple[bool, str]:
        """
        Validate media file format and accessibility.
        
        Args:
            media_path: Path to media file
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        media_path = Path(media_path)
        
        # Check file exists
        if not media_path.exists():
            return False, f"File not found: {media_path}"
        
        # Check file extension
        valid_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.m4v'}
        if media_path.suffix.lower() not in valid_extensions:
            return False, f"Unsupported file format: {media_path.suffix}"
        
        # Check file size
        file_size_mb = media_path.stat().st_size / (1024 * 1024)
        if file_size_mb > self.config.MAX_FILE_SIZE_MB:
            return False, f"File size ({file_size_mb:.1f}MB) exceeds limit ({self.config.MAX_FILE_SIZE_MB}MB)"
        
        # Try to open with OpenCV
        try:
            cap = cv2.VideoCapture(str(media_path))
            if not cap.isOpened():
                return False, "Cannot open video file - file may be corrupted"
            
            # Check basic properties
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            
            cap.release()
            
            if fps <= 0 or frame_count <= 0:
                return False, "Invalid video properties detected"
            
            return True, ""
            
        except Exception as e:
            return False, f"Video validation failed: {e}"