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

"""gRPC proxy server for XProf profiling in multi-process PyTorch.

In multi-process PyTorch on TPU, every local rank runs its own C++ profiler
server on a loopback port. The proxy listens on the external profiler port of
the host and fans each request out to all local ranks. It serves on-demand
captures (Profile) and continuous profiling (StartContinuousProfiling,
GetSnapshot and StopContinuousProfiling).
"""

from __future__ import annotations

from collections.abc import Sequence
import concurrent.futures
import logging
from typing import Any

from google_cloud_mldiagnostics.core.pytorch.xprof_proxy import deadlines
from google_cloud_mldiagnostics.core.pytorch.xprof_proxy import profiler_proto
from google_cloud_mldiagnostics.core.pytorch.xprof_proxy import rank_client
from google_cloud_mldiagnostics.core.pytorch.xprof_proxy import session_coordinator
from google_cloud_mldiagnostics.utils import host_utils
import grpc

logger = logging.getLogger(__name__)

# Per-rank deadlines used when the caller sets no deadline of its own.
_DEFAULT_START_TIMEOUT_S = 8.0
_DEFAULT_SNAPSHOT_TIMEOUT_S = 280.0
_DEFAULT_STOP_TIMEOUT_S = 280.0


def _base_host(request: Any) -> str:
  """Returns the host name that per-rank file names are derived from."""
  raw_host = (
      request.opts.override_hostname
      or request.host_name
      or host_utils.get_hostname()
  )
  return raw_host.partition(":")[0]


def _merge_profile_responses(
    succeeded: Sequence[rank_client.RankResult],
) -> Any:
  """Combines the ProfileResponses of the ranks that succeeded."""
  pb2 = profiler_proto.get_profiler_service_pb2()
  consolidated = pb2.ProfileResponse()
  all_empty = True
  for result in succeeded:
    if hasattr(result.response, "tool_data"):
      consolidated.tool_data.extend(result.response.tool_data)
    if (
        hasattr(result.response, "empty_trace")
        and not result.response.empty_trace
    ):
      all_empty = False
  consolidated.empty_trace = all_empty
  return consolidated


def _answer_start(
    context: grpc.ServicerContext,
    base_host: str,
    results: Sequence[rank_client.RankResult],
    failed: Sequence[rank_client.RankResult],
    caller_gone: bool,
) -> None:
  """Reports the outcome of a continuous profiling start to its caller.

  Args:
    context: Context of the start RPC.
    base_host: Host name that the per-rank file names are derived from.
    results: Result of the start on every local rank.
    failed: The results of the ranks that neither started nor were running.
    caller_gone: Whether the caller gave up while the ranks were starting.
  """
  summary = rank_client.summarize(results)
  if failed:
    logger.error(
        "Starting continuous profiling failed on host %r: %s",
        base_host,
        summary,
    )
    context.abort(
        failed[0].code,
        f"Failed to start continuous profiling on all local ranks: {summary}",
    )
  elif caller_gone:
    logger.error(
        "The caller gave up before continuous profiling had started on host"
        " %r: %s",
        base_host,
        summary,
    )
    context.abort(
        grpc.StatusCode.CANCELLED,
        f"The caller gave up before the start completed: {summary}",
    )
  elif not any(result.ok for result in results):
    context.abort(
        grpc.StatusCode.ALREADY_EXISTS,
        "Continuous profiling is already running on all local ranks:"
        f" {summary}",
    )
  else:
    logger.info(
        "Continuous profiling is running on host %r: %s", base_host, summary
    )


class OnDemandXprofProxyHandler(grpc.GenericRpcHandler):
  """gRPC generic handler that fans profiler requests out to all local ranks."""

  def __init__(
      self,
      ranks: rank_client.RankFanOutClient,
      sessions: session_coordinator.ContinuousSessionCoordinator,
  ):
    """Initializes the instance.

    Args:
      ranks: Client for the profiler servers of the local ranks.
      sessions: Coordinator of the continuous profiling requests of this host.
        It has to use the same client.
    """
    self._ranks = ranks
    self._sessions = sessions

  def service(
      self, handler_call_details: grpc.HandlerCallDetails
  ) -> grpc.RpcMethodHandler | None:
    pb2 = profiler_proto.get_profiler_service_pb2()
    routes = {
        profiler_proto.PROFILE_METHOD: (
            self._handle_profile,
            pb2.ProfileRequest.FromString,
            pb2.ProfileResponse.SerializeToString,
        ),
        profiler_proto.START_CONTINUOUS_PROFILING_METHOD: (
            self._handle_start_continuous_profiling,
            pb2.ProfileRequest.FromString,
            None,
        ),
        profiler_proto.GET_SNAPSHOT_METHOD: (
            self._handle_get_snapshot,
            pb2.GetSnapshotRequest.FromString,
            pb2.ProfileResponse.SerializeToString,
        ),
        profiler_proto.STOP_CONTINUOUS_PROFILING_METHOD: (
            self._handle_stop_continuous_profiling,
            None,
            None,
        ),
    }
    route = routes.get(handler_call_details.method)
    if route is None:
      return None
    behavior, request_deserializer, response_serializer = route
    return grpc.unary_unary_rpc_method_handler(
        behavior,
        request_deserializer=request_deserializer,
        response_serializer=response_serializer,
    )

  def _build_rank_requests(
      self, request: Any, base_host: str
  ) -> dict[int, Any]:
    """Clones a ProfileRequest per local rank with a rank-specific hostname."""
    pb2 = profiler_proto.get_profiler_service_pb2()
    rank_requests = {}
    for rank in range(self._ranks.local_world_size):
      rank_request = pb2.ProfileRequest()
      rank_request.CopyFrom(request)
      rank_hostname = f"{base_host}_{rank}"
      rank_request.host_name = rank_hostname
      rank_request.opts.override_hostname = rank_hostname
      rank_requests[rank] = rank_request
    return rank_requests

  def _handle_profile(
      self,
      request: Any,
      context: grpc.ServicerContext,
  ) -> Any:
    """Fans out the ProfileRequest to all local rank C++ profiler servers."""
    pb2 = profiler_proto.get_profiler_service_pb2()
    base_host = _base_host(request)

    duration_ms = getattr(request, "duration_ms", 4000) or 4000
    duration_sec = duration_ms / 1000.0
    call_timeout = max(30.0, duration_sec * 2.0 + 15.0)

    logger.info(
        "OnDemandXprofProxy received ProfileRequest for host %r (%d ms, timeout"
        " %.1fs), fanning out to %d local ranks with base hostname %r.",
        request.host_name,
        duration_ms,
        call_timeout,
        self._ranks.local_world_size,
        base_host,
    )

    rank_requests = self._build_rank_requests(request, base_host)
    results = self._ranks.fan_out(
        profiler_proto.PROFILE_METHOD,
        rank_requests,
        pb2.ProfileRequest.SerializeToString,
        pb2.ProfileResponse.FromString,
        call_timeout,
        wait_for_ready=False,
    )
    summary = rank_client.summarize(results)
    succeeded = [result for result in results if result.ok]
    if not succeeded:
      logger.error("All local ranks failed profiling: %s", summary)
      context.abort(
          grpc.StatusCode.INTERNAL,
          f"Failed to profile any local ranks on host: {summary}",
      )
      return pb2.ProfileResponse()

    consolidated_response = _merge_profile_responses(succeeded)
    if len(succeeded) < len(results):
      logger.warning(
          "Profile completed with graceful degradation: %d/%d ranks succeeded:"
          " %s",
          len(succeeded),
          self._ranks.local_world_size,
          summary,
      )
    return consolidated_response

  def _handle_start_continuous_profiling(
      self,
      request: Any,
      context: grpc.ServicerContext,
  ) -> bytes:
    """Starts continuous profiling on every local rank, or on none of them."""
    pb2 = profiler_proto.get_profiler_service_pb2()
    if not request.repository_root:
      context.abort(
          grpc.StatusCode.INVALID_ARGUMENT,
          "repository_root is required: the multi-process profiler proxy"
          " cannot return snapshots in the response.",
      )
      return b""

    base_host = _base_host(request)
    # The rank server reuses this request when it writes each snapshot, so
    # the per-rank file name has to be fixed here.
    rank_requests = self._build_rank_requests(request, base_host)

    lease = self._sessions.acquire(context)
    if lease is None:
      return b""
    with lease:
      # Only a start waits for a rank server that is still coming up.
      results = self._ranks.fan_out(
          profiler_proto.START_CONTINUOUS_PROFILING_METHOD,
          rank_requests,
          pb2.ProfileRequest.SerializeToString,
          None,
          deadlines.rank_timeout(context, _DEFAULT_START_TIMEOUT_S),
          wait_for_ready=True,
      )
      failed = [
          result
          for result in results
          if not result.ok and result.code != grpc.StatusCode.ALREADY_EXISTS
      ]
      # A caller that is gone cannot be told that the ranks have started.
      caller_gone = not context.is_active()
      if failed or caller_gone:
        # A failed target is never sent a stop by the control plane, so the
        # start is undone here. A rank that failed may still have started,
        # for example if it created its session after the deadline, so every
        # rank that was not already running is stopped. A rank without a
        # session only answers NOT_FOUND.
        to_stop = [
            result.rank
            for result in results
            if result.code != grpc.StatusCode.ALREADY_EXISTS
        ]
        if to_stop:
          # The lease is given back when the ranks have been stopped.
          lease.roll_back(to_stop)

    _answer_start(context, base_host, results, failed, caller_gone)
    return b""

  def _handle_get_snapshot(
      self,
      request: Any,
      context: grpc.ServicerContext,
  ) -> Any:
    """Saves a snapshot from every local rank that has an active session."""
    pb2 = profiler_proto.get_profiler_service_pb2()
    response = pb2.ProfileResponse()
    if not request.snapshot_session_id:
      context.abort(
          grpc.StatusCode.INVALID_ARGUMENT,
          "snapshot_session_id is required: the multi-process profiler proxy"
          " cannot return snapshots in the response.",
      )
      return response

    lease = self._sessions.acquire(context)
    if lease is None:
      return response
    with lease:
      results = self._ranks.fan_out(
          profiler_proto.GET_SNAPSHOT_METHOD,
          {rank: request for rank in range(self._ranks.local_world_size)},
          pb2.GetSnapshotRequest.SerializeToString,
          pb2.ProfileResponse.FromString,
          deadlines.rank_timeout(context, _DEFAULT_SNAPSHOT_TIMEOUT_S),
      )

    summary = rank_client.summarize(results)
    succeeded = [result for result in results if result.ok]
    if not succeeded:
      logger.error("Snapshot failed on all local ranks: %s", summary)
      context.abort(
          results[0].code,
          f"Failed to snapshot any local rank: {summary}",
      )
      return response

    response = _merge_profile_responses(succeeded)

    if len(succeeded) < len(results):
      logger.warning(
          "Snapshot %r is missing some local ranks: %s",
          request.snapshot_session_id,
          summary,
      )
    else:
      logger.info("Snapshot %r saved: %s", request.snapshot_session_id, summary)
    return response

  def _handle_stop_continuous_profiling(
      self,
      request: bytes,
      context: grpc.ServicerContext,
  ) -> bytes:
    """Stops continuous profiling on every local rank."""
    lease = self._sessions.acquire(context)
    if lease is None:
      return b""
    with lease:
      results = self._ranks.fan_out(
          profiler_proto.STOP_CONTINUOUS_PROFILING_METHOD,
          {rank: request for rank in range(self._ranks.local_world_size)},
          None,
          None,
          deadlines.rank_timeout(context, _DEFAULT_STOP_TIMEOUT_S),
      )

    summary = rank_client.summarize(results)
    # A rank without a session is already in the state the caller asked for.
    failed = [
        result
        for result in results
        if not result.ok and result.code != grpc.StatusCode.NOT_FOUND
    ]
    if failed:
      logger.error("Stopping continuous profiling failed: %s", summary)
      context.abort(
          failed[0].code,
          f"Failed to stop continuous profiling on all local ranks: {summary}",
      )
    elif not any(result.ok for result in results):
      context.abort(
          grpc.StatusCode.NOT_FOUND,
          f"No continuous profiling session on any local rank: {summary}",
      )
    else:
      logger.info("Continuous profiling stopped: %s", summary)
    return b""


class OnDemandXprofProxyServer:
  """Manages the lifecycle of the XProf gRPC proxy on LOCAL_RANK 0."""

  def __init__(
      self,
      port: int = 9999,
      local_world_size: int = 1,
      base_internal_port: int = rank_client.DEFAULT_BASE_INTERNAL_PORT,
  ):
    self._port = port
    self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=10)
    self._server = grpc.server(self._executor)
    ranks = rank_client.RankFanOutClient(
        local_world_size=local_world_size,
        base_internal_port=base_internal_port,
    )
    self._sessions = session_coordinator.ContinuousSessionCoordinator(ranks)
    self._server.add_generic_rpc_handlers((
        OnDemandXprofProxyHandler(ranks, self._sessions),
    ))
    try:
      self._server.add_insecure_port(f"0.0.0.0:{port}")
    except Exception as e:  # pylint: disable=broad-exception-caught
      logger.warning("Failed to bind proxy server to 0.0.0.0:%d: %s", port, e)
    try:
      self._server.add_insecure_port(f"[::]:{port}")
    except Exception:  # pylint: disable=broad-exception-caught
      pass

  def start(self) -> None:
    self._server.start()
    logger.info("OnDemandXprofProxyServer started on port %d.", self._port)

  def stop(self, grace: float = 1.0) -> None:
    self._server.stop(grace=grace).wait()
    self._sessions.shutdown()
    self._executor.shutdown(wait=False)
    logger.info("OnDemandXprofProxyServer stopped.")
