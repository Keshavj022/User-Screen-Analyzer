"""
Custom exceptions for Screen Analyzer.
"""


class ScreenAnalyzerError(Exception):
    """Base exception for Screen Analyzer errors."""
    pass


class ConfigurationError(ScreenAnalyzerError):
    """Raised when configuration is invalid or missing."""
    pass


class MediaProcessingError(ScreenAnalyzerError):
    """Raised when media processing fails."""
    pass


class APIError(ScreenAnalyzerError):
    """Raised when external API calls fail."""
    pass


class FileFormatError(ScreenAnalyzerError):
    """Raised when file format is unsupported or invalid."""
    pass


class ResourceLimitError(ScreenAnalyzerError):
    """Raised when resource limits are exceeded."""
    pass


class AuthenticationError(APIError):
    """Raised when API authentication fails."""
    pass


class QuotaExceededError(APIError):
    """Raised when API quota is exceeded."""
    pass