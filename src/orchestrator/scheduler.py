"""Task Scheduler — Priority-based task queuing and dispatch."""

import asyncio
import heapq
import random
import time
from enum import Enum, auto
from typing import Any, Dict, Optional
from uuid import uuid4


class TaskState(Enum):
    COMPLETED = auto()
    FAILED = auto()


class PriorityQueue:
    def __init__(self):
        self._queue = []
        self._counter = 0

    def push(self, item: Any, priority: int = 0) -> None:
        heapq.heappush(self._queue, (-priority, self._counter, item))
        self._counter += 1

    def pop(self) -> Optional[Any]:
        if self._queue:
            return heapq.heappop(self._queue)[2]
        return None

    def peek(self) -> Optional[Any]:
        if self._queue:
            return self._queue[0][2]
        return None

    def __len__(self) -> int:
        return len(self._queue)


class TaskScheduler:
    _BASE_DELAY = 0.1   # seconds
    _MAX_DELAY = 30.0   # seconds

    def __init__(self, max_retries: int = 3):
        self._queues: Dict[str, PriorityQueue] = {}
        self._scheduled: Dict[str, Dict] = {}
        self._in_flight: Dict[str, Dict] = {}
        # Durable terminal outcomes — written before any side effects
        self._terminal: Dict[str, TaskState] = {}
        self._max_retries = max_retries

    def _jitter_delay(self, retries: int) -> float:
        """Full-jitter exponential backoff: uniform(0, min(cap, base * 2^n))."""
        cap = min(self._BASE_DELAY * (2 ** retries), self._MAX_DELAY)
        return random.uniform(0, cap)

    def _is_terminal(self, task_id: str) -> bool:
        return task_id in self._terminal

    def _record_terminal(self, task_id: str, state: TaskState) -> None:
        """Persist terminal state before emitting any side effects."""
        self._terminal[task_id] = state

    def enqueue(self, task: Dict, queue: str = "default", priority: int = 0) -> str:
        task_id = task.get("id") or str(uuid4())
        task["id"] = task_id
        task.setdefault("enqueued_at", time.time())
        task.setdefault("retries", 0)
        if queue not in self._queues:
            self._queues[queue] = PriorityQueue()
        self._queues[queue].push(task, priority)
        return task_id

    def schedule(self, task: Dict, delay: float, queue: str = "default", priority: int = 0) -> str:
        task_id = task.get("id") or str(uuid4())
        task["id"] = task_id
        task.setdefault("retries", 0)
        # Fix: store full entry dict, not just float timestamp
        self._scheduled[task_id] = {
            "task": task,
            "queue": queue,
            "priority": priority,
            "run_at": time.time() + delay,
        }
        return task_id

    async def dequeue(self, queue: str = "default", timeout: float = 1.0) -> Optional[Dict]:
        now = time.time()
        # Promote due scheduled tasks into the ready queue
        due = [tid for tid, entry in self._scheduled.items() if entry["run_at"] <= now]
        for tid in due:
            entry = self._scheduled.pop(tid)
            self.enqueue(entry["task"], entry["queue"], entry["priority"])

        if queue in self._queues and len(self._queues[queue]) > 0:
            task = self._queues[queue].pop()
            # State-machine guard: skip tasks that already reached a terminal state
            if task and not self._is_terminal(task["id"]):
                self._in_flight[task["id"]] = task
                return task
        return None

    def complete(self, task_id: str) -> bool:
        if self._is_terminal(task_id):
            return False  # idempotency guard — already resolved
        task = self._in_flight.pop(task_id, None)
        if task is None:
            return False
        self._record_terminal(task_id, TaskState.COMPLETED)
        return True

    def fail(self, task_id: str, queue: str = "default") -> bool:
        if self._is_terminal(task_id):
            return False  # idempotency guard
        task = self._in_flight.pop(task_id, None)
        if task is None:
            return False
        task["retries"] += 1
        if task["retries"] >= self._max_retries:
            # Bounded retries exhausted — record terminal before any side effects
            self._record_terminal(task_id, TaskState.FAILED)
            return False
        # Re-schedule with jitter so concurrent workers don't hammer the queue
        delay = self._jitter_delay(task["retries"])
        self.schedule(task, delay=delay, queue=queue, priority=task.get("priority", 0))
        return True
