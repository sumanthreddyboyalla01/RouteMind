"""Bounded FIFO/priority request scheduler enforcing concurrency and memory backpressure."""

from __future__ import annotations

import heapq
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator, Optional

from backend.monitoring.hardware_state import HardwareStateManager
from backend.orchestration.deadlines import RequestDeadline


class QueueRejectedError(RuntimeError):
    """Raised when admission fails due to full queue, shutdown, or memory pressure."""


class QueueTimeoutError(TimeoutError):
    """Raised when a queued request waits longer than queue timeout or request deadline."""


class RequestCancelledError(RuntimeError):
    """Raised when a queued or active request is explicitly cancelled."""


@dataclass(order=True)
class _QueuedTicket:
    neg_priority: int
    seq_id: int
    request_id: str = field(compare=False)
    cancel_event: threading.Event = field(compare=False)
    cancelled: bool = field(default=False, compare=False)
    granted: bool = field(default=False, compare=False)


class ResourceAwareScheduler:
    """Coordinates bounded concurrent LLM execution slots with priority FIFO and reservations."""

    def __init__(
        self,
        max_concurrent: int = 1,
        max_queue_size: int = 16,
        default_queue_timeout_s: float = 30.0,
    ) -> None:
        self.max_concurrent = max(1, int(max_concurrent))
        self.max_queue_size = max(0, int(max_queue_size))
        self.default_queue_timeout_s = max(0.1, float(default_queue_timeout_s))

        self._cond = threading.Condition()
        self._heap: list[_QueuedTicket] = []
        self._tickets: dict[str, _QueuedTicket] = {}
        self._active: set[str] = set()
        self._reserved_mb: dict[str, float] = {}
        self._seq = 0
        self._shutting_down = False

    def stats(self) -> dict[str, float | int | bool]:
        with self._cond:
            live_queued = sum(1 for t in self._heap if not t.cancelled)
            return {
                "active_requests": len(self._active),
                "queue_depth": live_queued,
                "reserved_memory_mb": float(sum(self._reserved_mb.values())),
                "max_concurrent": self.max_concurrent,
                "max_queue_size": self.max_queue_size,
                "shutting_down": self._shutting_down,
            }

    def cancel(self, request_id: str) -> bool:
        """Mark a queued or active request cancelled and signal waiting threads."""
        with self._cond:
            t = self._tickets.get(request_id)
            if t is not None:
                t.cancelled = True
                t.cancel_event.set()
                self._cond.notify_all()
                return True
            return False

    def shutdown(self, cancel_queued: bool = True) -> None:
        with self._cond:
            self._shutting_down = True
            if cancel_queued:
                for t in self._heap:
                    t.cancelled = True
                    t.cancel_event.set()
            self._cond.notify_all()

    def _next_live_ticket(self) -> Optional[_QueuedTicket]:
        while self._heap and self._heap[0].cancelled:
            heapq.heappop(self._heap)
        return self._heap[0] if self._heap else None

    @contextmanager
    def acquire_slot(
        self,
        request_id: str,
        deadline: RequestDeadline,
        priority: int = 0,
        queue_timeout_s: Optional[float] = None,
        reserve_memory_mb: float = 0.0,
        cancel_event: Optional[threading.Event] = None,
        hardware_manager: Optional[HardwareStateManager] = None,
    ) -> Iterator[float]:
        """Acquire an execution slot honoring deadlines, queue bounds, and memory backpressure.

        Yields queue wait time in milliseconds and cleanly releases reservation + slot on exit.
        """
        t_enter = time.monotonic()
        ev = cancel_event or threading.Event()
        q_budget = (
            float(queue_timeout_s)
            if queue_timeout_s is not None
            else self.default_queue_timeout_s
        )
        max_wait_s = min(q_budget, deadline.remaining_seconds())

        # Check ResourceGuard backpressure before admitting into queue
        if hardware_manager is not None:
            hw = hardware_manager.get_state(force_refresh=False)
            if not hw.resource_guard_allowed:
                raise QueueRejectedError(
                    f"Backpressure rejection due to ResourceGuard ({hw.resource_guard_status}): "
                    f"{hw.resource_guard_reason}"
                )
            with self._cond:
                currently_reserved = sum(self._reserved_mb.values())
            if reserve_memory_mb > 0.0 and (
                hw.ram_available_mb - currently_reserved < reserve_memory_mb
            ):
                raise QueueRejectedError(
                    f"Insufficient RAM headroom for reservation ({reserve_memory_mb:.1f} MB needed, "
                    f"{hw.ram_available_mb:.1f} MB free minus {currently_reserved:.1f} MB reserved)."
                )

        with self._cond:
            if self._shutting_down:
                raise QueueRejectedError("Scheduler is shutting down; rejecting new request.")
            live_queued = sum(1 for t in self._heap if not t.cancelled)
            busy = len(self._active) >= self.max_concurrent
            if busy and live_queued >= self.max_queue_size:
                raise QueueRejectedError(
                    f"Scheduler queue full ({live_queued}/{self.max_queue_size})."
                )

            self._seq += 1
            ticket = _QueuedTicket(
                neg_priority=-int(priority),
                seq_id=self._seq,
                request_id=request_id,
                cancel_event=ev,
            )
            heapq.heappush(self._heap, ticket)
            self._tickets[request_id] = ticket
            self._cond.notify_all()
            if hardware_manager is not None:
                hardware_manager.update_concurrency(
                    len(self._active), sum(1 for t in self._heap if not t.cancelled)
                )

            try:
                while True:
                    if ticket.cancelled or ev.is_set() or self._shutting_down:
                        raise RequestCancelledError(f"Request '{request_id}' was cancelled in queue.")

                    rem_deadline = deadline.remaining_seconds()
                    rem_q = max(0.0, (t_enter + max_wait_s) - time.monotonic())
                    rem = min(rem_deadline, rem_q)
                    if rem <= 0.0:
                        raise QueueTimeoutError(
                            f"Request '{request_id}' timed out waiting in queue."
                        )

                    head = self._next_live_ticket()
                    if head is ticket and len(self._active) < self.max_concurrent:
                        heapq.heappop(self._heap)
                        ticket.granted = True
                        self._active.add(request_id)
                        if reserve_memory_mb > 0.0:
                            self._reserved_mb[request_id] = float(reserve_memory_mb)
                        if hardware_manager is not None:
                            hardware_manager.update_concurrency(
                                len(self._active),
                                sum(1 for t in self._heap if not t.cancelled),
                            )
                        break

                    self._cond.wait(timeout=min(rem, 0.25))
            except Exception:
                ticket.cancelled = True
                self._tickets.pop(request_id, None)
                self._cond.notify_all()
                if hardware_manager is not None:
                    hardware_manager.update_concurrency(
                        len(self._active), sum(1 for t in self._heap if not t.cancelled)
                    )
                raise

        queue_wait_ms = (time.monotonic() - t_enter) * 1000.0
        try:
            yield queue_wait_ms
        finally:
            with self._cond:
                self._active.discard(request_id)
                self._reserved_mb.pop(request_id, None)
                self._tickets.pop(request_id, None)
                self._cond.notify_all()
                if hardware_manager is not None:
                    hardware_manager.update_concurrency(
                        len(self._active), sum(1 for t in self._heap if not t.cancelled)
                    )
