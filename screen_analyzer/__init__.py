"""
Screen Activity Analyzer

A professional-grade system for analyzing screen recordings using Google AI services.
Provides comprehensive analysis including OCR, visual understanding, speech-to-text,
and intelligent report generation.
"""

__version__ = "1.0.0"
__author__ = "Screen Analyzer Team"
__description__ = "Advanced screen recording analysis with Google AI"

from .core.analyzer import ScreenAnalyzer
from .core.processor import MediaProcessor
from .config.settings import Config

__all__ = ['ScreenAnalyzer', 'MediaProcessor', 'Config']