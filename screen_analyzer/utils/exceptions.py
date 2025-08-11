"""
Custom exceptions for Screen Analyzer.
"""


class ScreenAnalyzerError(Exception):
    """Base exception for Screen Analyzer application."""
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
    """Raised when file format is not supported."""
    pass


class ResourceLimitError(ScreenAnalyzerError):
    """Raised when resource limits are exceeded."""
    pass


class AuthenticationError(APIError):
    """Raised when authentication fails."""
    pass


class QuotaExceededError(APIError):
    """Raised when API quota is exceeded."""
    pass


class VisualizationError(ScreenAnalyzerError):
    """Raised when visualization generation fails."""
    pass


class RetryableError(ScreenAnalyzerError):
    """Exception for errors that can be retried."""
    def __init__(self, message: str, retry_after: int = None):
        super().__init__(message)
        self.retry_after = retry_after


class ServiceUnavailableError(APIError):
    """Raised when external service is temporarily unavailable."""
    pass


class NetworkError(APIError):
    """Raised when network connectivity issues occur."""
    pass


class RateLimitError(APIError):
    """Raised when rate limits are hit."""
    def __init__(self, message: str, retry_after: int = None):
        super().__init__(message)
        self.retry_after = retry_after