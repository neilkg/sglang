"""Bounded best-effort export. Encoding and socket I/O run off the scheduler."""

from __future__ import annotations

import errno
import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import zmq

from .contract import VERSION, Envelope, Gap, Message, encoder

logger = logging.getLogger(__name__)
_MIN_JOB_BYTES = 256
_RequestKeys = Iterable[tuple[str, int]] | None


@dataclass
class _Job:
    make: Callable[[], Iterable[Message]]
    requests: _RequestKeys
    size: int
    ticket: object


@dataclass
class _Loss:
    keys: dict[tuple[str, int], None] | None = field(default_factory=dict)
    size: int = 0


class _Sender:
    """One worker budget and socket-owning thread, independent of allowlist size."""

    def __init__(self, producer_id, byte_limit):
        self.producer_id = producer_id
        self.limit = byte_limit
        self.retained = self.gap_bytes = 0
        self.tickets = {}
        self.active = set()
        self.condition = threading.Condition()
        self.closed = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def charge(self, job):
        size, count = self.tickets.get(job.ticket, (job.size, 0))
        if size != job.size:
            raise ValueError("Shared batch submissions must declare the same size")
        # All callbacks retain the same batch. Only their descriptors are separate.
        charge = _MIN_JOB_BYTES if count else size
        if self.retained + self.gap_bytes + charge > self.limit:
            return False
        self.retained += charge
        self.tickets[job.ticket] = (size, count + 1)
        return True

    def release(self, item):
        if isinstance(item, _Loss):
            self.gap_bytes -= item.size
        else:
            size, count = self.tickets[item.ticket]
            if count == 1:
                del self.tickets[item.ticket]
                self.retained -= size
            else:
                self.tickets[item.ticket] = (size, count - 1)
                self.retained -= _MIN_JOB_BYTES

    def _run(self):
        context = None
        try:
            context = zmq.Context()
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.closed or self.active)
                    if self.closed:
                        return
                    active = tuple(self.active)
                sockets = {}
                for lane in active:
                    try:
                        socket = lane._connect(context)
                        if socket is not None:
                            sockets[socket] = lane
                    except (zmq.ZMQError, ValueError) as exc:
                        lane._socket_error(exc)
                if not sockets:
                    with self.condition:
                        if not self.closed:
                            self.condition.wait(timeout=0.01)
                    continue
                # A newly active destination joins the poll within two milliseconds
                # even when every previously active destination is disconnected.
                try:
                    ready = zmq.zmq_poll([(s, zmq.POLLOUT) for s in sockets], 2)
                except zmq.ZMQError:
                    # Isolate a bad descriptor without abandoning healthy sockets.
                    ready = []
                    for socket, lane in sockets.items():
                        try:
                            ready.append((socket, socket.poll(0, zmq.POLLOUT)))
                        except zmq.ZMQError as exc:
                            lane._socket_error(exc)
                for socket, events in ready:
                    lane = sockets[socket]
                    if events & zmq.POLLERR:
                        lane._socket_error(zmq.ZMQError(errno.EIO))
                    elif events & zmq.POLLOUT:
                        try:
                            lane._send_one()
                        except zmq.Again:
                            pass
                        except zmq.ZMQError as exc:
                            lane._socket_error(exc)
        except Exception:
            logger.exception("Probe exporter stopped")
        finally:
            with self.condition:
                self.closed = True
                for lane in list(self.active):
                    lane._discard()
            if context is not None:
                context.destroy(linger=0)

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify()
        self.thread.join(timeout=1)


class Publisher:
    def __init__(
        self, endpoint, producer_id, byte_limit, *, _sender=None, _multiple=False
    ):
        if byte_limit <= 0:
            raise ValueError("Export queue bytes must be positive")
        self.endpoint = endpoint
        self._sender = _sender or _Sender(producer_id, byte_limit)
        self.byte_limit = byte_limit // 2 if _multiple else byte_limit
        reserve = max(_MIN_JOB_BYTES, byte_limit // 8) if _multiple else 0
        self._burst = byte_limit - reserve
        # Leave room behind a large cached prefill for decode rows and ends.
        self._max_job = max(self.byte_limit, self._burst - reserve // 2)
        self._bytes = 0
        self._queue = deque()
        self._current = self._messages = self._payload = None
        self._socket = None
        self._retry_at = 0
        self._failed = False
        self._sequence = 0

    def submit(
        self,
        make_messages: Callable[[], Iterable[Message]],
        size: int,
        requests: _RequestKeys = None,
        *,
        ticket: object | None = None,
    ) -> bool:
        sender = self._sender
        size = max(size, _MIN_JOB_BYTES)
        job = _Job(
            make_messages, requests, size, object() if ticket is None else ticket
        )
        with sender.condition:
            if sender.closed or self._failed:
                return False
            ceiling = (
                self._burst
                if max(size, self._bytes) > self.byte_limit
                else self.byte_limit
            )
            accepted = (
                size <= self._max_job
                and self._bytes + size <= ceiling
                and sender.charge(job)
            )
            if accepted:
                self._queue.append(job)
                self._bytes += size
            else:
                self._mark_gap(requests)
            sender.active.add(self)
            sender.condition.notify()
            return accepted

    def _mark_gap(self, requests, *, front=False):
        # Coalesce consecutive losses without moving them past accepted rows.
        if not front and self._queue and isinstance(self._queue[-1], _Loss):
            loss = self._queue[-1]
        else:
            loss = _Loss()
            (self._queue.appendleft if front else self._queue.append)(loss)
        if loss.keys is None:
            return
        sender = self._sender
        if requests is not None:
            for key in requests:
                if key in loss.keys:
                    continue
                size = _MIN_JOB_BYTES + 4 * len(key[0])
                if sender.gap_bytes + size > min(
                    1 << 20, sender.limit - sender.retained
                ):
                    break
                loss.keys[key] = None
                loss.size += size
                sender.gap_bytes += size
            else:
                return
        # Unknown or excessive loss invalidates this producer at this scorer only.
        sender.gap_bytes -= loss.size
        loss.keys, loss.size = None, 0

    def _connect(self, context):
        if self._socket is None:
            if time.monotonic() < self._retry_at:
                return None
            self._socket = context.socket(zmq.PUSH)
            self._socket.setsockopt(zmq.LINGER, 0)
            self._socket.setsockopt(zmq.IMMEDIATE, 1)
            self._socket.setsockopt(zmq.SNDHWM, 2)
            self._socket.connect(self.endpoint)
            self._retry_at = 0
        return self._socket

    def _send_one(self):
        if self._current is None:
            with self._sender.condition:
                self._current = self._queue.popleft()
        item = self._current
        try:
            if self._messages is None:
                if isinstance(item, _Job):
                    self._messages = iter(item.make())
                else:
                    keys = ((None, 0),) if item.keys is None else item.keys
                    self._messages = (
                        Gap(key, 0, self._sender.producer_id, epoch)
                        for key, epoch in keys
                    )
            if self._payload is None:
                message = next(self._messages)
                self._payload = encoder.encode(
                    Envelope(VERSION, self._sequence, message)
                )
        except StopIteration:
            self._finish()
            return
        except Exception:
            logger.exception("Probe feature export failed; scores unavailable")
            self._finish(failed=True)
            return
        self._socket.send(self._payload, zmq.DONTWAIT)
        self._payload = None
        self._sequence += 1

    def _finish(self, failed=False):
        with self._sender.condition:
            item = self._current
            self._current = self._messages = self._payload = None
            self._sender.release(item)
            if isinstance(item, _Job):
                self._bytes -= item.size
                if failed:
                    self._mark_gap(item.requests, front=True)
            if not self._queue:
                self._sender.active.discard(self)

    def _discard(self):
        if self._current is not None:
            self._queue.appendleft(self._current)
        self._current = self._messages = self._payload = None
        while self._queue:
            self._sender.release(self._queue.popleft())
        self._bytes = 0
        self._sender.active.discard(self)

    def _socket_error(self, exc):
        if self._socket is not None:
            self._socket.close(linger=0)
            self._socket = None
        if isinstance(exc, ValueError) or exc.errno in (
            errno.EINVAL,
            errno.EAFNOSUPPORT,
            errno.EPROTONOSUPPORT,
            errno.ENAMETOOLONG,
        ):
            logger.error("Disabling probe export to %s: %s", self.endpoint, exc)
            with self._sender.condition:
                self._failed = True
                self._discard()
        else:
            if not self._retry_at:
                logger.warning("Retrying probe export to %s: %s", self.endpoint, exc)
            self._retry_at = time.monotonic() + 1

    def close(self):
        self._sender.close()


def validate_owner_endpoints(endpoints: dict[str, str], byte_limit: int) -> None:
    if not isinstance(endpoints, dict) or not endpoints:
        raise ValueError(
            "Scorer owners require a nonempty map of owner to feature endpoint"
        )
    for owner, endpoint in endpoints.items():
        if not isinstance(owner, str) or not re.fullmatch(r"[0-9a-f]{32}", owner):
            raise ValueError("A scorer owner must be a 32-character lowercase hex ID")
        if not isinstance(endpoint, str) or not re.fullmatch(
            r"(?:tcp|ipc)://.+", endpoint
        ):
            raise ValueError(
                "Scorer feature endpoints require tcp:// or ipc:// addresses"
            )
        if endpoint.startswith("tcp://"):
            # ZeroMQ also permits an optional source interface before ';'.
            destination = endpoint.removeprefix("tcp://").rsplit(";", 1)[-1]
            address = re.fullmatch(
                r"(?:\[[^\s\]]+\]|[^:/\s]+):([0-9]{1,5})", destination
            )
            if not address or not 0 < int(address[1]) <= 65535:
                raise ValueError("Scorer TCP feature endpoints require a host and port")
    if len(set(endpoints.values())) != len(endpoints):
        raise ValueError("Scorer owners require distinct feature endpoints")
    if byte_limit < _MIN_JOB_BYTES * min(2, len(endpoints)):
        raise ValueError("Insufficient export queue bytes for scorer routing")


def owner_publishers(
    endpoints: dict[str, str], producer_id: str, byte_limit: int
) -> dict[str, Publisher]:
    validate_owner_endpoints(endpoints, byte_limit)
    sender = _Sender(producer_id, byte_limit)
    return {
        owner: Publisher(
            endpoint,
            producer_id,
            byte_limit,
            _sender=sender,
            _multiple=len(endpoints) > 1,
        )
        for owner, endpoint in endpoints.items()
    }
