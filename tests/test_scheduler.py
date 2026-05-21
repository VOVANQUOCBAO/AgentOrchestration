import asyncio
import pytest
from unittest.mock import patch

from src.orchestrator.scheduler import TaskScheduler, TaskState


class TestTaskScheduler:
    def setup_method(self):
        self.scheduler = TaskScheduler()

    def test_enqueue_task(self):
        task_id = self.scheduler.enqueue({"type": "test", "payload": {}})
        assert task_id is not None

    def test_dequeue_task(self):
        self.scheduler.enqueue({"type": "test", "payload": {"data": 1}})
        task = asyncio.run(self.scheduler.dequeue())
        assert task is not None
        assert task["type"] == "test"

    def test_enqueue_multiple_priorities(self):
        self.scheduler.enqueue({"type": "low"}, priority=1)
        self.scheduler.enqueue({"type": "high"}, priority=10)
        task = asyncio.run(self.scheduler.dequeue())
        assert task["type"] == "high"

    def test_complete_task(self):
        self.scheduler.enqueue({"type": "test"})
        task = asyncio.run(self.scheduler.dequeue())
        assert self.scheduler.complete(task["id"])

    def test_fail_task_with_retry(self):
        self.scheduler.enqueue({"type": "test"})
        task = asyncio.run(self.scheduler.dequeue())
        assert self.scheduler.fail(task["id"])

    # ----- Issue #1546: state-machine guard, jitter, bounded retries -----

    def test_complete_is_idempotent(self):
        """State-machine guard: completing the same task twice must not double-count."""
        self.scheduler.enqueue({"type": "test"})
        task = asyncio.run(self.scheduler.dequeue())
        assert self.scheduler.complete(task["id"]) is True
        assert self.scheduler.complete(task["id"]) is False

    def test_concurrent_complete_and_fail_only_one_wins(self):
        """Only one terminal outcome is recorded even when complete and fail race."""
        self.scheduler.enqueue({"type": "test"})
        task = asyncio.run(self.scheduler.dequeue())
        tid = task["id"]
        assert self.scheduler.complete(tid) is True
        assert self.scheduler.fail(tid) is False
        assert self.scheduler._terminal[tid] == TaskState.COMPLETED

    def test_retry_is_bounded(self):
        """fail() stops retrying at max_retries and records FAILED terminal state."""
        sched = TaskScheduler(max_retries=2)
        sched.enqueue({"type": "test"})
        task = asyncio.run(sched.dequeue())
        tid = task["id"]
        with patch.object(sched, "_jitter_delay", return_value=0.0):
            assert sched.fail(tid) is True
            t2 = asyncio.run(sched.dequeue())
            assert t2 is not None
            assert sched.fail(t2["id"]) is False
            assert sched._terminal[t2["id"]] == TaskState.FAILED

    def test_retry_uses_jitter(self):
        """_jitter_delay must return distinct values across calls (not a constant)."""
        delays = {self.scheduler._jitter_delay(1) for _ in range(30)}
        assert len(delays) > 1, "Jitter should produce varying delays"

    def test_jitter_delay_stays_within_bounds(self):
        """Jitter delay must never exceed _MAX_DELAY."""
        for n in range(20):
            d = self.scheduler._jitter_delay(n)
            assert 0 <= d <= self.scheduler._MAX_DELAY

    def test_durable_terminal_recorded_before_side_effects(self):
        """Terminal state is written to _terminal immediately upon complete()."""
        self.scheduler.enqueue({"type": "test"})
        task = asyncio.run(self.scheduler.dequeue())
        tid = task["id"]
        assert not self.scheduler._is_terminal(tid)
        self.scheduler.complete(tid)
        assert self.scheduler._is_terminal(tid)
        assert self.scheduler._terminal[tid] == TaskState.COMPLETED

    def test_no_orphaned_work_after_exhausted_retries(self):
        """After max retries task must not remain in _in_flight."""
        sched = TaskScheduler(max_retries=1)
        sched.enqueue({"type": "test"})
        task = asyncio.run(sched.dequeue())
        tid = task["id"]
        with patch.object(sched, "_jitter_delay", return_value=0.0):
            sched.fail(tid)
            t2 = asyncio.run(sched.dequeue())
            sched.fail(t2["id"])
        assert t2["id"] not in sched._in_flight
        assert sched._is_terminal(t2["id"])

    def test_scheduled_task_promoted_after_delay(self):
        """schedule() with delay=0 must make the task available on next dequeue()."""
        task = {"type": "delayed"}
        self.scheduler.schedule(task, delay=0.0)
        result = asyncio.run(self.scheduler.dequeue())
        assert result is not None
        assert result["type"] == "delayed"
