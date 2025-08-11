"""
Retry utilities for handling transient failures and API rate limits.
"""

import time
import random
from typing import Callable, Any, Tuple, Type, Union, List
from functools import wraps
import logging

from .exceptions import (
    RetryableError, ServiceUnavailableError, NetworkError, 
    RateLimitError, QuotaExceededError, APIError
)

logger = logging.getLogger(__name__)


def exponential_backoff(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    backoff_factor: float = 2.0,
    jitter: bool = True
) -> Callable:
    """
    Decorator for exponential backoff retry logic.
    
    Args:
        max_retries: Maximum number of retry attempts
        base_delay: Initial delay between retries in seconds
        max_delay: Maximum delay between retries in seconds
        backoff_factor: Multiplier for delay after each retry
        jitter: Whether to add random jitter to delays
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            last_exception = None
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                    
                except (ServiceUnavailableError, NetworkError, RateLimitError, RetryableError) as e:
                    last_exception = e
                    
                    if attempt >= max_retries:
                        logger.error(f"Max retries ({max_retries}) exceeded for {func.__name__}")
                        break
                    
                    # Calculate delay with exponential backoff
                    delay = min(base_delay * (backoff_factor ** attempt), max_delay)
                    
                    # Add jitter to prevent thundering herd
                    if jitter:
                        delay += random.uniform(0, delay * 0.1)
                    
                    # Use retry_after from exception if available
                    if hasattr(e, 'retry_after') and e.retry_after:
                        delay = max(delay, e.retry_after)
                    
                    logger.warning(f"Attempt {attempt + 1} failed for {func.__name__}: {e}. Retrying in {delay:.2f}s...")
                    time.sleep(delay)
                    
                except QuotaExceededError:
                    logger.error(f"Quota exceeded for {func.__name__}. No retry attempted.")
                    raise
                    
                except Exception as e:
                    # For non-retryable errors, fail immediately
                    logger.error(f"Non-retryable error in {func.__name__}: {e}")
                    raise
            
            # If we get here, all retries were exhausted
            raise last_exception
            
        return wrapper
    return decorator


def retry_with_circuit_breaker(
    max_retries: int = 3,
    failure_threshold: int = 5,
    recovery_timeout: float = 60.0,
    base_delay: float = 1.0
) -> Callable:
    """
    Decorator combining retry logic with circuit breaker pattern.
    
    Args:
        max_retries: Maximum retries per call
        failure_threshold: Number of failures before opening circuit
        recovery_timeout: Time to wait before attempting recovery
        base_delay: Base delay for retries
    """
    
    # Circuit breaker state (shared across all decorated functions)
    circuit_state = {
        'failures': 0,
        'last_failure_time': 0,
        'is_open': False
    }
    
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            current_time = time.time()
            
            # Check circuit breaker state
            if circuit_state['is_open']:
                if current_time - circuit_state['last_failure_time'] < recovery_timeout:
                    raise ServiceUnavailableError(
                        f"Circuit breaker is open for {func.__name__}. "
                        f"Recovery attempt in {recovery_timeout - (current_time - circuit_state['last_failure_time']):.1f}s"
                    )
                else:
                    # Attempt to close circuit (half-open state)
                    logger.info(f"Attempting to close circuit breaker for {func.__name__}")
                    circuit_state['is_open'] = False
            
            last_exception = None
            
            for attempt in range(max_retries + 1):
                try:
                    result = func(*args, **kwargs)
                    
                    # Success - reset circuit breaker
                    if circuit_state['failures'] > 0:
                        logger.info(f"Circuit breaker reset for {func.__name__}")
                        circuit_state['failures'] = 0
                        circuit_state['is_open'] = False
                    
                    return result
                    
                except (ServiceUnavailableError, NetworkError, RateLimitError, RetryableError) as e:
                    last_exception = e
                    circuit_state['failures'] += 1
                    circuit_state['last_failure_time'] = current_time
                    
                    # Open circuit if threshold exceeded
                    if circuit_state['failures'] >= failure_threshold:
                        circuit_state['is_open'] = True
                        logger.error(f"Circuit breaker opened for {func.__name__} after {failure_threshold} failures")
                        raise ServiceUnavailableError(f"Circuit breaker opened for {func.__name__}")
                    
                    if attempt >= max_retries:
                        break
                    
                    delay = base_delay * (2 ** attempt)
                    logger.warning(f"Attempt {attempt + 1} failed for {func.__name__}: {e}. Retrying in {delay:.2f}s...")
                    time.sleep(delay)
                    
                except Exception as e:
                    # Non-retryable error - increment failure count but don't retry
                    circuit_state['failures'] += 1
                    circuit_state['last_failure_time'] = current_time
                    raise
            
            raise last_exception
            
        return wrapper
    return decorator


class RetryManager:
    """
    Context manager for handling retries with detailed logging.
    """
    
    def __init__(
        self,
        operation_name: str,
        max_retries: int = 3,
        base_delay: float = 1.0,
        retryable_exceptions: Tuple[Type[Exception], ...] = None
    ):
        self.operation_name = operation_name
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.retryable_exceptions = retryable_exceptions or (
            ServiceUnavailableError, NetworkError, RateLimitError, RetryableError
        )
        self.attempt = 0
        self.last_exception = None
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type and issubclass(exc_type, self.retryable_exceptions):
            self.last_exception = exc_val
            
            if self.attempt < self.max_retries:
                delay = self.base_delay * (2 ** self.attempt)
                logger.warning(
                    f"Attempt {self.attempt + 1} failed for {self.operation_name}: {exc_val}. "
                    f"Retrying in {delay:.2f}s..."
                )
                time.sleep(delay)
                self.attempt += 1
                return True  # Suppress exception and retry
            else:
                logger.error(f"All {self.max_retries} attempts failed for {self.operation_name}")
                return False  # Let exception propagate
        
        return False  # Don't suppress non-retryable exceptions
    
    def should_retry(self) -> bool:
        """Check if we should attempt another retry."""
        return self.attempt < self.max_retries


def safe_api_call(
    api_function: Callable,
    *args,
    max_retries: int = 3,
    timeout: float = 30.0,
    **kwargs
) -> Tuple[Any, bool]:
    """
    Safely call an API function with timeout and retry logic.
    
    Args:
        api_function: The API function to call
        *args: Positional arguments for the function
        max_retries: Maximum number of retries
        timeout: Timeout for each attempt
        **kwargs: Keyword arguments for the function
    
    Returns:
        Tuple of (result, success) where success indicates if call succeeded
    """
    import signal
    from contextlib import contextmanager
    
    @contextmanager
    def timeout_context():
        def timeout_handler(signum, frame):
            raise TimeoutError(f"API call timed out after {timeout}s")
        
        old_handler = signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(int(timeout))
        try:
            yield
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    
    for attempt in range(max_retries + 1):
        try:
            with timeout_context():
                result = api_function(*args, **kwargs)
                return result, True
                
        except (ServiceUnavailableError, NetworkError, RateLimitError, TimeoutError) as e:
            if attempt >= max_retries:
                logger.error(f"API call failed after {max_retries + 1} attempts: {e}")
                return None, False
            
            delay = 2 ** attempt
            logger.warning(f"API call attempt {attempt + 1} failed: {e}. Retrying in {delay}s...")
            time.sleep(delay)
            
        except Exception as e:
            logger.error(f"Non-retryable API error: {e}")
            return None, False
    
    return None, False


def handle_api_errors(func: Callable) -> Callable:
    """
    Decorator to handle common API errors and convert them to appropriate exceptions.
    """
    @wraps(func)
    def wrapper(*args, **kwargs) -> Any:
        try:
            return func(*args, **kwargs)
        except Exception as e:
            error_msg = str(e).lower()
            
            # Map common error patterns to specific exceptions
            if any(pattern in error_msg for pattern in ['timeout', 'connection', 'network']):
                raise NetworkError(f"Network error in {func.__name__}: {e}")
            elif any(pattern in error_msg for pattern in ['rate limit', '429', 'too many requests']):
                raise RateLimitError(f"Rate limit exceeded in {func.__name__}: {e}")
            elif any(pattern in error_msg for pattern in ['service unavailable', '503', 'temporarily unavailable']):
                raise ServiceUnavailableError(f"Service unavailable in {func.__name__}: {e}")
            elif any(pattern in error_msg for pattern in ['quota', 'limit exceeded']):
                raise QuotaExceededError(f"Quota exceeded in {func.__name__}: {e}")
            elif any(pattern in error_msg for pattern in ['unauthorized', '401', 'authentication']):
                raise AuthenticationError(f"Authentication error in {func.__name__}: {e}")
            else:
                # Re-raise as generic API error
                raise APIError(f"API error in {func.__name__}: {e}")
    
    return wrapper