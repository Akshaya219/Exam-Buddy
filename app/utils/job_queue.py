"""
app/utils/job_queue.py
───────────────────────
Async in-memory job queue for background document processing.

States: queued → processing → complete | failed

Jobs are keyed by job_id and stored in a dict.
A single background asyncio.Task drains the queue sequentially
(1 concurrent job to avoid VRAM contention on single-GPU setups).
"""
from __future__ import annotations

import asyncio
import logging
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Coroutine, Dict, Optional

from app.config import settings

logger = logging.getLogger(__name__)


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETE = "complete"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    status: JobStatus = JobStatus.QUEUED
    created_at: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    doc_id: Optional[str] = None
    original_filename: Optional[str] = None

    def elapsed_seconds(self) -> Optional[float]:
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds()
        return None


class JobQueue:
    """
    Singleton async job queue.
    Call ``start_worker()`` once in the FastAPI lifespan to activate the
    background draining task.
    """

    def __init__(self):
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=settings.max_queue_size)
        self._jobs: Dict[str, Job] = {}
        self._worker_task: Optional[asyncio.Task] = None
        self._accepting_jobs: bool = True

    def enqueue(self, job: Job, coro: Coroutine) -> None:
        """Add a job + its coroutine to the queue."""
        self._jobs[job.job_id] = job
        if not self._accepting_jobs:
            job.status = JobStatus.FAILED
            job.error = "Job queue is shutting down. Try again later."
            logger.warning("Queue not accepting jobs — rejected job '%s'.", job.job_id)
            return
        try:
            self._queue.put_nowait((job.job_id, coro))
        except asyncio.QueueFull:
            job.status = JobStatus.FAILED
            job.error = "Job queue is full. Try again later."
            logger.warning("Job queue full — rejected job '%s'.", job.job_id)

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def all_jobs(self) -> Dict[str, Job]:
        return dict(self._jobs)

    def queue_size(self) -> int:
        return self._queue.qsize()

    def start_worker(self) -> None:
        """Start the background drain task (call once from lifespan)."""
        self._accepting_jobs = True
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._drain())
            logger.info("Job queue worker started.")

    async def stop_worker(self, timeout_seconds: float = 10.0) -> None:
        self._accepting_jobs = False
        if self._worker_task and not self._worker_task.done():
            try:
                await asyncio.wait_for(self._queue.join(), timeout=timeout_seconds)
            except asyncio.TimeoutError:
                for job in self._jobs.values():
                    if job.status in (JobStatus.QUEUED, JobStatus.PROCESSING):
                        job.status = JobStatus.FAILED
                        job.error = "Job interrupted during shutdown."
                        if job.completed_at is None:
                            job.completed_at = datetime.now(tz=timezone.utc)
            finally:
                self._worker_task.cancel()
                logger.info("Job queue worker stopped.")

    async def _drain(self) -> None:
        """Continuously pull jobs from the queue and execute them."""
        while True:
            try:
                job_id, coro = await self._queue.get()
                job = self._jobs.get(job_id)
                if job is None:
                    continue

                job.status = JobStatus.PROCESSING
                job.started_at = datetime.now(tz=timezone.utc)
                logger.info("Processing job '%s' (%s).", job_id, job.original_filename)

                try:
                    result = await coro
                    job.result = result
                    job.status = JobStatus.COMPLETE
                except Exception:
                    job.status = JobStatus.FAILED
                    job.error = traceback.format_exc(limit=3)
                    logger.exception("Job '%s' failed.", job_id)
                finally:
                    job.completed_at = datetime.now(tz=timezone.utc)
                    elapsed = job.elapsed_seconds()
                    logger.info(
                        "Job '%s' %s in %.1fs.",
                        job_id, job.status, elapsed or 0,
                    )
                    self._queue.task_done()

            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Unexpected error in job queue worker.")


# ── Singleton ─────────────────────────────────────────────────────────────────
job_queue = JobQueue()
