"""Process-wide inference concurrency protection for CPU-bounded satellite pipelines.

Prevents concurrent execution of heavy 16-patch deep learning inference jobs
(M7, M8, M9, M10, ORB+ECC registration) to avoid CPU starvation and out-of-memory crashes.
"""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from typing import Generator

logger = logging.getLogger(__name__)


class InferenceCapacityExceededError(Exception):
    """Raised when the process inference concurrency limit has been reached and timeout expired."""

    def __init__(
        self,
        message: str = "The satellite AI inference engine is currently processing another workload. Please retry in a few moments.",
        retry_after_seconds: int = 5,
    ):
        super().__init__(message)
        self.message = message
        self.retry_after_seconds = retry_after_seconds


class InferenceConcurrencyManager:
    """Thread-safe bounded semaphore managing CPU-intensive neural & vision workloads."""

    def __init__(self, max_concurrent: int = 1):
        self.max_concurrent = max_concurrent
        self._semaphore = threading.BoundedSemaphore(max_concurrent)
        self._active_requests = 0
        self._lock = threading.Lock()

    @property
    def active_requests(self) -> int:
        with self._lock:
            return self._active_requests

    @contextmanager
    def acquire(self, timeout_seconds: float = 3.0, job_name: str = "inference") -> Generator[None, None, None]:
        """Context manager attempting to acquire inference execution slot within timeout.

        Args:
            timeout_seconds: Maximum time in seconds to wait for slot availability before rejecting.
            job_name: Descriptive name for logging telemetry.

        Yields:
            None upon successful slot acquisition.

        Raises:
            InferenceCapacityExceededError: If slot cannot be acquired before timeout.
        """
        acquired = self._semaphore.acquire(timeout=timeout_seconds)
        if not acquired:
            logger.warning(
                f"[Concurrency Guard] Rejected {job_name}: capacity limit ({self.max_concurrent}) "
                f"reached (active={self._active_requests}, timeout={timeout_seconds}s)"
            )
            raise InferenceCapacityExceededError(
                message=f"The satellite inference engine is currently occupied with a compute-intensive task. "
                        f"Please retry after {int(timeout_seconds + 2)} seconds.",
                retry_after_seconds=int(timeout_seconds + 2),
            )

        with self._lock:
            self._active_requests += 1

        logger.info(f"[Concurrency Guard] Acquired slot for {job_name} (active={self._active_requests})")
        try:
            yield
        finally:
            with self._lock:
                self._active_requests = max(0, self._active_requests - 1)
            self._semaphore.release()
            logger.info(f"[Concurrency Guard] Released slot for {job_name} (active={self._active_requests})")


# Process-wide singleton limiting heavy CPU inference to 1 job at a time
inference_limiter = InferenceConcurrencyManager(max_concurrent=1)
