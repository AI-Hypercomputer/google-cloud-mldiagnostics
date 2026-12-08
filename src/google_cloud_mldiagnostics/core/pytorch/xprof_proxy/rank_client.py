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

"""Client for the profiler servers of the local ranks of a host.

In multi-process PyTorch on TPU, every local rank runs its own C++ profiler
server on a loopback port. RankFanOutClient sends one RPC to several of these
servers in parallel and reports the outcome of every call.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import concurrent.futures
import dataclasses
import time
from typing import Any

import grpc

DEFAULT_BASE_INTERNAL_PORT = 10000

# Extra wait for a rank call to return after its own gRPC deadline.
_RANK_RESULT_GRACE_S = 1.0


def get_internal_port(
    local_rank: int,
    base_port: int = DEFAULT_BASE_INTERNAL_PORT,
) -> int:
  """Returns deterministic internal loopback port for a local rank."""
  return base_port + local_rank


@dataclasses.dataclass(frozen=True)
class RankResult:
  """Outcome of one RPC to the profiler server of a local rank.

  Attributes:
    rank: Local rank the call was sent to.
    code: gRPC status code of the call.
    details: Status details of a failed call.
    response: Response message. None if the call failed.
  """

  rank: int
  code: grpc.StatusCode = grpc.StatusCode.OK
  details: str = ""
  response: Any = None

  @property
  def ok(self) -> bool:
    """Whether the call succeeded."""
    return self.code == grpc.StatusCode.OK


def summarize(results: Sequence[RankResult]) -> str:
  """Formats the status of every rank for logs and error details."""
  parts = []
  for result in results:
    if result.ok:
      parts.append(f"rank {result.rank}: OK")
    else:
      parts.append(f"rank {result.rank}: {result.code.name} ({result.details})")
  return "; ".join(parts)


def _status_of(error: grpc.RpcError) -> tuple[grpc.StatusCode, str]:
  """Returns the status code and details carried by a gRPC error."""
  if isinstance(error, grpc.Call):
    return error.code() or grpc.StatusCode.UNKNOWN, error.details() or ""
  return grpc.StatusCode.UNKNOWN, str(error)


class RankFanOutClient:
  """Sends profiler RPCs to the profiler servers of the local ranks."""

  def __init__(
      self,
      local_world_size: int,
      base_internal_port: int = DEFAULT_BASE_INTERNAL_PORT,
  ):
    """Initializes the instance.

    Args:
      local_world_size: Number of local ranks on this host.
      base_internal_port: Loopback port of the profiler server of local rank 0.
    """
    self._local_world_size = local_world_size
    self._base_internal_port = base_internal_port
    self._executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=max(4, 2 * local_world_size)
    )

  @property
  def local_world_size(self) -> int:
    """Number of local ranks on this host."""
    return self._local_world_size

  def shutdown(self) -> None:
    """Stops taking new calls. Calls that are in flight run to their end."""
    self._executor.shutdown(wait=False)

  def fan_out(
      self,
      method: str,
      requests: Mapping[int, Any],
      request_serializer: Callable[[Any], bytes] | None,
      response_deserializer: Callable[[bytes], Any] | None,
      timeout: float,
      wait_for_ready: bool = False,
  ) -> list[RankResult]:
    """Calls `method` on the given local ranks in parallel.

    Args:
      method: Fully qualified gRPC method name.
      requests: Request message or raw bytes for each local rank to call.
      request_serializer: Serializer for the request messages, or None to pass
        raw bytes through.
      response_deserializer: Deserializer for the response messages, or None to
        return raw bytes.
      timeout: Seconds within which all rank calls have to finish.
      wait_for_ready: Whether to wait for a rank server that is not reachable
        yet, instead of failing that rank at once.

    Returns:
      One result per requested rank, ordered by rank. A rank call that fails
      or does not return is reported in its result instead of being raised.
    """
    deadline = time.monotonic() + timeout

    def call_before_deadline(rank: int, request: Any) -> RankResult:
      # A call that had to queue for a worker only gets the time that is left,
      # so that no rank is called after this method has returned.
      remaining = deadline - time.monotonic()
      if remaining <= 0:
        return RankResult(
            rank=rank,
            code=grpc.StatusCode.DEADLINE_EXCEEDED,
            details="The rank profiler server was not called in time.",
        )
      return self._call_rank(
          rank,
          method,
          request,
          request_serializer,
          response_deserializer,
          remaining,
          wait_for_ready,
      )

    futures = {
        rank: self._executor.submit(call_before_deadline, rank, request)
        for rank, request in requests.items()
    }

    wait_until = deadline + _RANK_RESULT_GRACE_S
    results = []
    for rank, future in futures.items():
      try:
        results.append(
            future.result(timeout=max(0.0, wait_until - time.monotonic()))
        )
      except concurrent.futures.TimeoutError:
        # Keeps a call that is still queued from being sent later.
        future.cancel()
        results.append(
            RankResult(
                rank=rank,
                code=grpc.StatusCode.DEADLINE_EXCEEDED,
                details="The rank profiler server did not answer in time.",
            )
        )
      except Exception as e:  # pylint: disable=broad-exception-caught
        results.append(
            RankResult(rank=rank, code=grpc.StatusCode.UNKNOWN, details=str(e))
        )
    return sorted(results, key=lambda result: result.rank)

  def _call_rank(
      self,
      rank: int,
      method: str,
      request: Any,
      request_serializer: Callable[[Any], bytes] | None,
      response_deserializer: Callable[[bytes], Any] | None,
      timeout: float,
      wait_for_ready: bool,
  ) -> RankResult:
    """Sends one RPC to the profiler server of a local rank on loopback."""
    port = get_internal_port(rank, self._base_internal_port)
    try:
      with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
        rpc = channel.unary_unary(
            method,
            request_serializer=request_serializer,
            response_deserializer=response_deserializer,
        )
        response = rpc(request, timeout=timeout, wait_for_ready=wait_for_ready)
    except grpc.RpcError as e:
      code, details = _status_of(e)
      return RankResult(rank=rank, code=code, details=details)
    return RankResult(rank=rank, response=response)
