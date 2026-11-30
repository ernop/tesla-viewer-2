"""Minimal durable worker: claims Job rows and runs their handlers.

Job rows are the source of truth. On startup, jobs left in `running` state
by a dead worker are re-queued. Claiming uses an optimistic UPDATE so the
web process and the worker can share SQLite safely.
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from importlib import import_module

from django.db import close_old_connections

from jobs.models import Job

LOGGER = logging.getLogger("tv2.worker")

# type -> "module:function"; resolved lazily so heavy imports (onnxruntime)
# only happen when a job of that type actually runs.
HANDLERS = {
    Job.Type.SCAN_SOURCE: "library.scanner:run_scan_job",
    Job.Type.PLATE_SCAN: "plates.pipeline:run_plate_scan_job",
    Job.Type.VEHICLE_SCAN: "vehicles.pipeline:run_vehicle_scan_job",
}

IDLE_SLEEP_SEC = 1.5


def _resolve(handler_path: str):
    module_name, func_name = handler_path.split(":")
    return getattr(import_module(module_name), func_name)


class Worker:
    def __init__(self, threads: int = 2) -> None:
        self.threads = threads
        self._running_types: set[str] = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def requeue_orphans(self) -> None:
        requeued = Job.objects.filter(state=Job.State.RUNNING).update(
            state=Job.State.QUEUED, message="Re-queued after worker restart."
        )
        if requeued:
            LOGGER.info("Re-queued %d orphaned running job(s).", requeued)

    def claim_next(self) -> Job | None:
        with self._lock:
            busy_types = set(self._running_types)
        queued = (
            Job.objects.filter(state=Job.State.QUEUED)
            .exclude(type__in=busy_types)
            .order_by("priority", "created_at")
        )
        for candidate in queued[:10]:
            updated = Job.objects.filter(
                pk=candidate.pk, state=Job.State.QUEUED
            ).update(
                state=Job.State.RUNNING,
                started_at=datetime.now(),
                attempts=candidate.attempts + 1,
            )
            if updated == 1:
                candidate.refresh_from_db()
                with self._lock:
                    if candidate.type in self._running_types:
                        # Same-type job claimed concurrently; put it back.
                        Job.objects.filter(pk=candidate.pk).update(
                            state=Job.State.QUEUED
                        )
                        continue
                    self._running_types.add(candidate.type)
                return candidate
        return None

    def run_job(self, job: Job) -> None:
        try:
            LOGGER.info("Start job #%d %s (%s)", job.pk, job.type, job.dedup_key)
            handler = _resolve(HANDLERS[job.type])
            handler(job)
            Job.objects.filter(pk=job.pk, state=Job.State.RUNNING).update(
                state=Job.State.COMPLETE, finished_at=datetime.now(), error=""
            )
            LOGGER.info("Finished job #%d %s", job.pk, job.type)
        except Exception as exc:
            LOGGER.exception("Job #%d %s failed", job.pk, job.type)
            Job.objects.filter(pk=job.pk).update(
                state=Job.State.FAILED,
                finished_at=datetime.now(),
                error=str(exc)[:2000],
            )
        finally:
            with self._lock:
                self._running_types.discard(job.type)
            close_old_connections()

    def run_forever(self) -> None:
        self.requeue_orphans()
        LOGGER.info("Worker started (%d threads).", self.threads)
        with ThreadPoolExecutor(
            max_workers=self.threads, thread_name_prefix="job"
        ) as pool:
            try:
                while not self._stop.is_set():
                    job = None
                    with self._lock:
                        capacity = len(self._running_types) < self.threads
                    if capacity:
                        job = self.claim_next()
                    if job is None:
                        time.sleep(IDLE_SLEEP_SEC)
                        continue
                    pool.submit(self.run_job, job)
            except KeyboardInterrupt:
                LOGGER.info("Interrupted; re-queueing running jobs.")
                self._stop.set()
                pool.shutdown(wait=False, cancel_futures=True)
                Job.objects.filter(state=Job.State.RUNNING).update(
                    state=Job.State.QUEUED, message="Re-queued after interrupt."
                )
