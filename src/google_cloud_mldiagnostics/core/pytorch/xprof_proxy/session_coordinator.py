# Copyright 2025 Google LLC
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#      https://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Coordination of continuous profiling across the local ranks of a host.

Starting, snapshotting and stopping continuous profiling each call every local
rank. ContinuousSessionCoordinator lets one such request run at a time, so
that a start and a stop cannot interleave across the ranks of a host, and
undoes a start that must not stand.
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
import queue
import threading
import types

from google_cloud_mldiagnostics.core.pytorch.xprof_proxy import deadlines
from google_cloud_mldiagnostics.core.pytorch.xprof_proxy import profiler_proto
from google_cloud_mldiagnostics.core.pytorch.xprof_proxy import rank_client
import grpc

logger = logging.getLogger(__name__)

# Deadline for stopping the ranks that started before a sibling failed. This
# runs after the caller has been answered, so it is not tied to its deadline.
_ROLLBACK_TIMEOUT_S = 120.0


class SessionLease:
  """Exclusive right to change the continuous profiling sessions of a host.

  A lease is a context manager. Leaving its block gives the lease back, unless
  roll_back() has passed it on to the rollback of a start.
  """

  def __init__(
      self,
      lock: threading.Lock,
      rollbacks: queue.SimpleQueue[Sequence[int] | None],
  ):
    """Initializes the instance.

    Args:
      lock: Lock of the coordinator, held by the caller.
      rollbacks: Queue of the coordinator's rollback thread.
    """
    self._lock = lock
    self._rollbacks = rollbacks
    self._handed_over = False

  def __enter__(self) -> SessionLease:
    return self

  def __exit__(
      self,
      exc_type: type[BaseException] | None,
      exc_value: BaseException | None,
      traceback: types.TracebackType | None,
  ) -> None:
    if not self._handed_over:
      self._lock.release()

  def roll_back(self, ranks: Sequence[int]) -> None:
    """Has the given ranks stopped in the background.

    The lease is passed on to the rollback thread, which gives it back when it
    has stopped the ranks. No other continuous profiling request runs until
    then.

    Args:
      ranks: Local ranks to stop.
    """
    self._rollbacks.put(ranks)
    self._handed_over = True


class ContinuousSessionCoordinator:
  """Serializes continuous profiling requests and undoes failed starts."""

  def __init__(self, ranks: rank_client.RankFanOutClient):
    """Initializes the instance and starts its rollback thread.

    Args:
      ranks: Client for the profiler servers of the local ranks. It is shut down
        once shutdown() has been called and the queued rollbacks have run,
        because the rollbacks need it until then.
    """
    self._ranks = ranks
    # Held for the whole of a continuous profiling RPC, so that a start and a
    # stop cannot interleave across the ranks of this host.
    self._lock = threading.Lock()
    # Failed starts are undone on a thread of their own, because that outlives
    # the caller's deadline. The thread is started here, outside any RPC:
    # some gRPC builds apply the caller's deadline to every call made from a
    # thread or executor task that is started while its RPC is served.
    self._rollbacks: queue.SimpleQueue[Sequence[int] | None] = (
        queue.SimpleQueue()
    )
    self._shutdown_lock = threading.Lock()
    self._shutdown_requested = False
    self._rollback_thread = threading.Thread(
        target=self._run_rollbacks, name="xprof-proxy-rollback", daemon=True
    )
    self._rollback_thread.start()

  def acquire(self, context: grpc.ServicerContext) -> SessionLease | None:
    """Takes the lease within the caller's deadline.

    Args:
      context: Context of the RPC that needs the lease.

    Returns:
      The lease, if it was taken and the caller is still active. None if the
      caller's deadline passed or the caller cancelled first, in which case the
      RPC has been aborted and the lease is not held.
    """
    remaining = deadlines.caller_time_remaining(context)
    timeout = -1 if remaining is None else remaining
    if not self._lock.acquire(timeout=timeout):
      context.abort(
          grpc.StatusCode.DEADLINE_EXCEEDED,
          "Another continuous profiling request is still in progress.",
      )
      return None
    if not context.is_active():
      # The caller cancelled or timed out before or while waiting for the lock.
      self._lock.release()
      context.abort(
          grpc.StatusCode.CANCELLED,
          "The caller gave up before the continuous profiling request began.",
      )
      return None
    return SessionLease(self._lock, self._rollbacks)

  def shutdown(self) -> None:
    """Stops the rollback thread and shuts down the client after it drains."""
    with self._shutdown_lock:
      if self._shutdown_requested:
        return
      self._shutdown_requested = True
    self._rollbacks.put(None)

  def _run_rollbacks(self) -> None:
    """Undoes failed starts until shutdown, then shuts down the client."""
    try:
      while (ranks := self._rollbacks.get()) is not None:
        self._rollback_start(ranks)
    finally:
      self._ranks.shutdown()

  def _rollback_start(self, ranks: Sequence[int]) -> None:
    """Stops the given ranks and gives the lease of their start back."""
    try:
      results = self._ranks.fan_out(
          profiler_proto.STOP_CONTINUOUS_PROFILING_METHOD,
          {rank: b"" for rank in ranks},
          None,
          None,
          _ROLLBACK_TIMEOUT_S,
      )
      logger.warning(
          "Rolled back a failed continuous profiling start: %s",
          rank_client.summarize(results),
      )
    except Exception:  # pylint: disable=broad-exception-caught
      # The rollback thread has to survive for the next failed start.
      logger.exception("Rolling back a continuous profiling start failed.")
    finally:
      self._lock.release()
