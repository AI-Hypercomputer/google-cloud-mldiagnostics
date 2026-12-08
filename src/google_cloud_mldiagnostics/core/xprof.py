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

"""Profiling SDK wrapper for Google Cloud ML Diagnostics."""

import abc
import enum
import functools
import hashlib
import logging
import posixpath
import re
import threading
import time
import types
import typing
import urllib.parse
import uuid

from google_cloud_mldiagnostics.core import global_manager
from google_cloud_mldiagnostics.custom_types import exceptions
from google_cloud_mldiagnostics.custom_types import mlrun_types
from google_cloud_mldiagnostics.utils import host_utils


logger = logging.getLogger(__name__)

# ==============================================================================
# Continuous Profiling on the Local Profiler Server
# ==============================================================================

# The SDK starts continuous profiling with the same `ProfileRequest` as the ML
# Diagnostics agent, so the agent's later snapshot and stop calls keep working.
# The `xprof.api.continuous_profiling_snapshot` Python API cannot be used: it
# always sends an empty repository root, a timestamp session ID and the service
# address as host name.
_START_CP_METHOD = "/tensorflow.ProfilerService/StartContinuousProfiling"
_START_CP_TIMEOUT_SEC = 10.0  # Same deadline as the agent.
_STOP_CP_METHOD = "/tensorflow.ProfilerService/StopContinuousProfiling"
# Same deadline as the agent; stopping drains the TPU trace buffers.
_STOP_CP_TIMEOUT_SEC = 300.0
_SWEEP_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_GRPC_CODE_UNKNOWN = 2
_GRPC_CODE_UNIMPLEMENTED = 12

_continuous_profiling_lock = threading.Lock()
# Held while a start_continuous_profiling call starts and reports; concurrent calls are skipped.
_start_continuous_profiling_lock = threading.Lock()
# (run name, sweep ID) of continuous profiling this process started and hasn't stopped.
_started_sweeps_lock = threading.Lock()
_started_continuous_profiling_sweeps: set[tuple[str, str]] = set()
_continuous_profiling_pb2: typing.Any = None


class ContinuousProfilingError(exceptions.ProfilingError):
  """Raised when the local profiler server fails to start continuous profiling.

  Attributes:
    code: The google.rpc.Code of the failure.
    message: The error message.
  """

  def __init__(self, code: int, message: str):
    super().__init__(f"code {code}: {message}")
    self.code = code
    self.message = message


def _continuous_profiling_sweep_id(run_id: str, session_id: str | None) -> str:
  """Returns `session_id`, or a UUID4 derived from the run ID (same on all hosts)."""
  if session_id is not None:
    return session_id
  seed = f"google-cloud-mldiagnostics/continuous-profiling/{run_id}"
  digest = hashlib.sha256(seed.encode("utf-8")).digest()
  return str(uuid.UUID(bytes=digest[:16], version=4))


def _continuous_profiling_repository_root(gcs_path: str, run_id: str) -> str:
  """Returns the session GCS path the control plane uses for a run.

  Mirrors `utils.BuildSessionGCSPath(gcsPath, runID, "/plugins/profile/")` in
  the control plane (Go `path.Join` of the elements, as a `gs://` URI).

  Args:
    gcs_path: The GCS path of the ML run.
    run_id: The ML run ID.
  """
  parsed = urllib.parse.urlsplit(gcs_path)
  path = posixpath.normpath(f"/{parsed.path}/{run_id}/plugins/profile")
  path = path.lstrip("/")
  return f"gs://{parsed.netloc}/{path}" if parsed.netloc else f"gs://{path}"


def _get_continuous_profiling_pb2() -> typing.Any:
  """Returns `ProfileRequest` and `Empty` classes for continuous profiling.

  Only the `ProfileRequest` fields the SDK sets are declared, with the names
  and numbers of the TSL profiler protos; the host and Python tracer levels
  are left at 0 (disabled).
  """
  # TODO: [INTERNAL] - Use xprof_proxy._get_profiler_service_pb2() once it
  # declares these fields.
  global _continuous_profiling_pb2
  with _continuous_profiling_lock:
    if _continuous_profiling_pb2 is not None:
      return _continuous_profiling_pb2
    # pylint: disable=g-import-not-at-top
    from google.protobuf import descriptor_pb2
    from google.protobuf import descriptor_pool
    from google.protobuf import message_factory
    # pylint: enable=g-import-not-at-top

    field = getattr(descriptor_pb2, "FieldDescriptorProto")
    file_proto = getattr(descriptor_pb2, "FileDescriptorProto")(
        name="google_cloud_mldiagnostics/continuous_profiling.proto",
        package="tensorflow",
        syntax="proto3",
    )
    opts = file_proto.message_type.add(name="ProfileOptions")
    for name, number, field_type in (
        ("device_tracer_level", 3, field.TYPE_UINT32),
        ("version", 5, field.TYPE_UINT32),
        ("enable_hlo_proto", 7, field.TYPE_BOOL),
        ("session_id", 14, field.TYPE_STRING),
    ):
      opts.field.add(name=name, number=number, type=field_type)
    opts.field.add(
        name="advanced_configuration",
        number=12,
        type=field.TYPE_MESSAGE,
        label=field.LABEL_REPEATED,
        type_name=".tensorflow.ProfileOptions.AdvancedConfigurationEntry",
    )
    opts.nested_type.add(name="AdvancedConfigValue").field.add(
        name="bool_value", number=2, type=field.TYPE_BOOL
    )
    entry = opts.nested_type.add(name="AdvancedConfigurationEntry")
    entry.options.map_entry = True
    entry.field.add(name="key", number=1, type=field.TYPE_STRING)
    entry.field.add(
        name="value",
        number=2,
        type=field.TYPE_MESSAGE,
        type_name=".tensorflow.ProfileOptions.AdvancedConfigValue",
    )
    request = file_proto.message_type.add(name="ProfileRequest")
    request.field.add(
        name="opts",
        number=4,
        type=field.TYPE_MESSAGE,
        type_name=".tensorflow.ProfileOptions",
    )
    for name, number in (
        ("repository_root", 5),
        ("session_id", 6),
        ("host_name", 7),
    ):
      request.field.add(name=name, number=number, type=field.TYPE_STRING)
    # ContinuousProfilingResponse is empty.
    file_proto.message_type.add(name="Empty")
    pool = descriptor_pool.DescriptorPool()
    pool.Add(file_proto)
    _continuous_profiling_pb2 = types.SimpleNamespace(**{
        name: message_factory.GetMessageClass(
            pool.FindMessageTypeByName(f"tensorflow.{name}")
        )
        for name in ("ProfileRequest", "Empty")
    })
    return _continuous_profiling_pb2


def _stop_local_continuous_profiling(
    port: int, started_key: tuple[str, str] | None = None
) -> None:
  """Stops continuous profiling on the local profiler server at `port`.

  Args:
    port: The port of the local profiler server.
    started_key: The (run name, sweep ID) recorded when the profiling started.
  """
  import grpc  # pylint: disable=g-import-not-at-top

  pb2 = _get_continuous_profiling_pb2()
  try:
    with grpc.insecure_channel(f"localhost:{port}") as channel:
      # StopContinuousProfilingRequest is empty, like `Empty`.
      channel.unary_unary(
          _STOP_CP_METHOD,
          request_serializer=lambda message: message.SerializeToString(),
          response_deserializer=pb2.Empty.FromString,
      )(pb2.Empty(), timeout=_STOP_CP_TIMEOUT_SEC)
    if started_key is not None:
      with _started_sweeps_lock:
        _started_continuous_profiling_sweeps.discard(started_key)
    logger.info(
        "continuous_profiling_status: stopped (the control plane did not"
        " record it)"
    )
  except grpc.RpcError as e:
    logger.error("Failed to stop local continuous profiling: %s", e)


# ==============================================================================
# Profiler Engine Strategy / Factory Pattern
# ==============================================================================


class BaseProfilerEngine(abc.ABC):
  """Abstract interface for framework-specific profiler engines."""

  # --- Programmatic Profiling Methods ---
  @abc.abstractmethod
  def start_trace(self, gcs_dir: str, session_id: str) -> typing.Any:
    """Starts programmatic trace profiling and returns profiler handle."""
    pass

  def start_continuous_profiling(
      self,
      port: int,
      session_id: str,
      repository_root: str,
      hostname: str,
      device_tracer_level: int,
  ) -> None:
    """Starts continuous profiling on the local profiler server at `port`.

    Sends the same request as the ML Diagnostics agent: host and Python tracing
    disabled, TPU circular buffer tracing enabled.

    Raises:
      ContinuousProfilingError: If the profiler server fails the request.
    """
    import grpc  # pylint: disable=g-import-not-at-top

    pb2 = _get_continuous_profiling_pb2()
    request = pb2.ProfileRequest(
        session_id=session_id,
        host_name=hostname,
        repository_root=repository_root,
    )
    request.opts.version = 1  # The server ignores options with version 0.
    request.opts.session_id = session_id
    request.opts.device_tracer_level = device_tracer_level
    request.opts.enable_hlo_proto = True
    request.opts.advanced_configuration[
        "tpu_circular_buffer_tracing"
    ].bool_value = True
    try:
      with grpc.insecure_channel(f"localhost:{port}") as channel:
        channel.unary_unary(
            _START_CP_METHOD,
            request_serializer=lambda message: message.SerializeToString(),
            response_deserializer=pb2.Empty.FromString,
        )(request, timeout=_START_CP_TIMEOUT_SEC, wait_for_ready=True)
    except grpc.RpcError as e:
      code_fn = getattr(e, "code", None)
      details_fn = getattr(e, "details", None)
      code = code_fn() if callable(code_fn) else None
      details = details_fn() if callable(details_fn) else None
      raise ContinuousProfilingError(
          code.value[0] if code is not None else _GRPC_CODE_UNKNOWN,
          details or str(e),
      ) from e

  @abc.abstractmethod
  def stop_trace(self, handle: typing.Any, gcs_dir: str = "") -> None:
    """Stops programmatic trace profiling."""
    pass

  @abc.abstractmethod
  def get_trace_context(
      self, gcs_dir: str, session_id: str
  ) -> typing.ContextManager[typing.Any]:
    """Returns framework context manager instance for trace profiling."""
    pass

  @abc.abstractmethod
  def exit_trace_context(
      self,
      trace_context_manager: typing.ContextManager[typing.Any],
      exc_type: typing.Any,
      exc_val: typing.Any,
      exc_tb: typing.Any,
  ) -> None:
    """Exits the trace context manager and performs any engine-specific cleanup."""
    pass

  @abc.abstractmethod
  def should_report_session(self) -> bool:
    """Returns whether profiler sessions should be reported to the control plane."""
    pass

  def synchronize_ranks(self) -> None:
    """Synchronizes distributed ranks when profiling starts or stops."""
    pass

  # --- On-Demand Profiling Server Methods ---
  @abc.abstractmethod
  def start_server(self, port: int) -> None:
    """Starts the on-demand profiler server on the specified port."""
    pass

  @abc.abstractmethod
  def stop_server(self) -> None:
    """Stops the on-demand profiler server."""
    pass


class JaxProfilerEngine(BaseProfilerEngine):
  """Profiler engine implementation for JAX framework."""

  def __init__(self):
    self._server_started = False

  def start_trace(self, gcs_dir: str, session_id: str) -> typing.Any:
    import jax  # pylint: disable=g-import-not-at-top

    try:
      options = jax.profiler.ProfileOptions()
      options.session_id = session_id
      jax.profiler.start_trace(gcs_dir, profiler_options=options)
      return None
    except exceptions.ProfilingError as e:
      logger.error("Error starting JAX profiler: %s", e)
      raise

  def stop_trace(self, handle: typing.Any, gcs_dir: str = "") -> None:
    import jax  # pylint: disable=g-import-not-at-top

    try:
      jax.profiler.stop_trace()
    except exceptions.ProfilingError as e:
      logger.error("Error stopping JAX profiler: %s", e)
      raise

  def get_trace_context(
      self, gcs_dir: str, session_id: str
  ) -> typing.ContextManager[typing.Any]:
    import jax  # pylint: disable=g-import-not-at-top

    options = jax.profiler.ProfileOptions()
    options.session_id = session_id
    return jax.profiler.trace(gcs_dir, profiler_options=options)

  def exit_trace_context(
      self,
      trace_context_manager: typing.ContextManager[typing.Any],
      exc_type: typing.Any,
      exc_val: typing.Any,
      exc_tb: typing.Any,
  ) -> None:
    trace_context_manager.__exit__(exc_type, exc_val, exc_tb)

  def should_report_session(self) -> bool:
    return True

  def start_server(self, port: int) -> None:
    if not host_utils.is_local_master_process():
      logger.info(
          "Skipping JAX on-demand xprof server start on non-local-master"
          " process."
      )
      return
    logger.info("Defaulting to JAX framework for on-demand profiling.")
    import jax  # pylint: disable=g-import-not-at-top

    jax.profiler.start_server(port)
    self._server_started = True

  def stop_server(self) -> None:
    if not self._server_started:
      return
    import jax  # pylint: disable=g-import-not-at-top

    jax.profiler.stop_server()
    self._server_started = False


class PyTorchProfilerEngine(BaseProfilerEngine):
  """Profiler engine implementation for PyTorch framework."""

  def __init__(self):
    self._proxy_server: typing.Any | None = None

  def should_report_session(self) -> bool:
    return False

  def synchronize_ranks(self) -> None:
    """See base class."""
    self._synchronize_distributed_barrier()

  def _synchronize_distributed_barrier(self) -> None:
    """Synchronizes all distributed PyTorch ranks via barrier if initialized."""
    import torch  # pylint: disable=g-import-not-at-top

    if torch.distributed.is_initialized():
      logger.info("Synchronizing PyTorch distributed ranks via barrier.")
      torch.distributed.barrier()

  def _get_tpu_profiler_config(self, gcs_dir: str) -> typing.Any:
    from torch.tpu.profiler import TpuProfilerConfig  # pylint: disable=g-import-not-at-top  # pyrefly: ignore[missing-import]

    worker_rank = str(
        host_utils.get_process_index(mlrun_types.Framework.PYTORCH)
    )
    return TpuProfilerConfig(
        host_tracer_level=2,
        device_tracer_level=1,
        run_dir=gcs_dir,
        worker_rank=worker_rank,
    )

  def start_trace(self, gcs_dir: str, session_id: str) -> typing.Any:
    import torch  # pylint: disable=g-import-not-at-top

    config = self._get_tpu_profiler_config(gcs_dir)
    prof = torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.PrivateUse1,
        ],
        experimental_config=config,
    )
    self._synchronize_distributed_barrier()
    prof.start()
    return prof

  def start_continuous_profiling(
      self,
      port: int,
      session_id: str,
      repository_root: str,
      hostname: str,
      device_tracer_level: int,
  ) -> None:
    """See base class.

    With several processes per host, `port` is served by the profiler proxy of
    local rank 0, which forwards the request to every local rank.
    """
    try:
      super().start_continuous_profiling(
          port, session_id, repository_root, hostname, device_tracer_level
      )
    except ContinuousProfilingError as e:
      if (
          e.code == _GRPC_CODE_UNIMPLEMENTED
          and host_utils.get_local_world_size(mlrun_types.Framework.PYTORCH) > 1
      ):
        raise ContinuousProfilingError(
            e.code,
            "The multi-process PyTorch TPU profiler proxy of this SDK version"
            " does not support continuous profiling; upgrade"
            f" google-cloud-mldiagnostics. ({e.message})",
        ) from e
      raise

  def stop_trace(self, handle: typing.Any, gcs_dir: str = "") -> None:
    if handle is not None:
      self._synchronize_distributed_barrier()
      handle.stop()
    else:
      logger.warning("No active PyTorch profiler instance found to stop.")

  def get_trace_context(
      self, gcs_dir: str, session_id: str
  ) -> typing.ContextManager[typing.Any]:
    import torch  # pylint: disable=g-import-not-at-top

    config = self._get_tpu_profiler_config(gcs_dir)
    self._synchronize_distributed_barrier()
    return torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.PrivateUse1,
        ],
        experimental_config=config,
    )

  def exit_trace_context(
      self,
      trace_context_manager: typing.ContextManager[typing.Any],
      exc_type: typing.Any,
      exc_val: typing.Any,
      exc_tb: typing.Any,
  ) -> None:
    if exc_type is None:
      self._synchronize_distributed_barrier()
    trace_context_manager.__exit__(exc_type, exc_val, exc_tb)

  def start_server(self, port: int) -> None:
    logger.info("Detected PyTorch framework for on-demand profiling.")
    from torch_tpu._internal.profiler import start_server as torch_start_server  # pyrefly: ignore[missing-import] # pylint: disable=g-import-not-at-top

    local_world_size = host_utils.get_local_world_size(
        mlrun_types.Framework.PYTORCH
    )
    local_rank = host_utils.get_local_process_index(
        mlrun_types.Framework.PYTORCH
    )

    if local_world_size <= 1:
      try:
        torch_start_server(port)
        logger.info(
            "Started PyTorch TPU on-demand profiler server directly on port %d.",
            port,
        )
      except Exception as e:  # pylint: disable=broad-exception-caught
        logger.warning(
            "Failed to start PyTorch TPU profiler server on port %d: %s",
            port,
            e,
        )
      return

    from google_cloud_mldiagnostics.core.pytorch.xprof_proxy import proxy_server  # pylint: disable=g-import-not-at-top
    from google_cloud_mldiagnostics.core.pytorch.xprof_proxy import rank_client  # pylint: disable=g-import-not-at-top

    # In multi-process mode (e.g. 4 processes per host on TPU v5e), each local rank
    # deterministically binds its underlying C++ profiler server to loopback port
    # (base_internal_port + local_rank).
    base_internal_port = port + 1
    internal_port = rank_client.get_internal_port(
        local_rank, base_port=base_internal_port
    )
    try:
      torch_start_server(internal_port)
      logger.info(
          "Started PyTorch TPU C++ profiler server for local rank %d on"
          " loopback port %d.",
          local_rank,
          internal_port,
      )
    except Exception as e:  # pylint: disable=broad-exception-caught
      logger.warning(
          "Failed to start PyTorch TPU C++ profiler server for local rank %d on"
          " port %d: %s",
          local_rank,
          internal_port,
          e,
      )

    # Only the host-local master (LOCAL_RANK 0) hosts the gRPC proxy on the external port.
    if host_utils.is_local_master_process(mlrun_types.Framework.PYTORCH):
      self._proxy_server = proxy_server.OnDemandXprofProxyServer(
          port=port,
          local_world_size=local_world_size,
          base_internal_port=base_internal_port,
      )
      self._proxy_server.start()
      logger.info(
          "Started PyTorch TPU profiler proxy on external port %d,"
          " fanning out to %d local ranks.",
          port,
          local_world_size,
      )

  def stop_server(self) -> None:
    if self._proxy_server is not None:
      self._proxy_server.stop()
      self._proxy_server = None

    from torch_tpu._internal.profiler import stop_server as torch_stop_server  # pyrefly: ignore[missing-import] # pylint: disable=g-import-not-at-top

    try:
      torch_stop_server()
      logger.info("Stopped PyTorch TPU on-demand profiler server.")
    except Exception as e:  # pylint: disable=broad-exception-caught
      logger.warning("Error stopping PyTorch TPU profiler server: %s", e)


def get_profiler_engine(
    framework: mlrun_types.Framework | None,
) -> BaseProfilerEngine:
  """Returns the appropriate profiler engine based on framework."""
  if framework == mlrun_types.Framework.PYTORCH:
    logger.info("Using PyTorchProfilerEngine for profiling.")
    return PyTorchProfilerEngine()
  logger.info("Using JaxProfilerEngine for profiling.")
  return JaxProfilerEngine()


# ==============================================================================
# Main Xprof Wrapper Class
# ==============================================================================


class ProfilingState(enum.Enum):
  """Represents the current state of a programmatic profiling session."""

  IDLE = 0
  ACTIVE = 1
  SKIPPED = 2


class Xprof:
  """Wrapper for profiling with Google Cloud ML Diagnostics.

  Supports:
  - Object-oriented API (prof.start(), prof.stop())
  - Context manager (with Xprof() as prof:)
  - Decorator (@Xprof())
  """

  def __init__(
      self,
      run: mlrun_types.MLRun | None = None,
      process_index_list: list[int] | None = None,
  ):
    """Initializes the xprof profiler.

    Args:
        run: An instance of machinelearning_run to associate the profile with.
          If None, retrieve from global manager when needed.
        process_index_list: A list of process indices to profile. If None,
          profile all hosts. Default is profiling on all the hosts.
    """
    # Store input run but don't resolve until needed (lazy initialization)
    self._input_run = run
    self._resolved_run = None

    self._current_session_id = None
    self._profiling_state = ProfilingState.IDLE
    self._gcs_profile_dir = None
    self._initialized = False
    self._process_index_list = process_index_list

    self._start_time = None
    self._end_time = None
    self._session_phase = None
    self._profiler_handle = None
    self._trace_context_manager = None
    self._engine = None

  def _ensure_initialized(self):
    """Lazy initialization - resolve run and setup directories when needed."""
    if self._initialized:
      if self._resolved_run is not None:
        global_manager.ensure_run_synced(max_attempts=2, initial_delay_sec=0.0)
        refreshed_dir = global_manager.get_profile_base_dir(self._resolved_run)
        if refreshed_dir != self._gcs_profile_dir:
          self._gcs_profile_dir = refreshed_dir
          logger.info(
              "xprof refreshed profiling output path to: %s",
              self._gcs_profile_dir,
          )
      return

    # Resolve the run now (at usage time, not construction time)
    self._resolved_run = (
        self._input_run
        if self._input_run is not None
        else global_manager.get_current_run()
    )

    if self._resolved_run is None:
      raise exceptions.ProfilingError(
          "No active ML run found for profiling. Please initialize an ML run"
          " or provide a valid ML run with a configured GCS path."
      )

    global_manager.ensure_run_synced(max_attempts=2, initial_delay_sec=0.0)

    if self._resolved_run.gcs_path is None:
      raise exceptions.ProfilingError(
          "No GCS path found for profiling. Please provide a valid ML run with"
          " a GCS path."
      )

    # Set up the GCS directory path
    self._gcs_profile_dir = global_manager.get_profile_base_dir(
        self._resolved_run
    )
    self._engine = get_profiler_engine(self._resolved_run.framework)

    if self._engine is None:
      raise exceptions.ProfilingError("Failed to initialize profiling engine.")

    logger.info(
        "xprof initialized. Profiling output path set to: %s",
        self._gcs_profile_dir,
    )

    self._initialized = True

  def _should_profile(self):
    """Determines if profiling should be enabled based on the run and host info."""
    if (
        self._process_index_list is None
        or (
            self._resolved_run is not None
            and host_utils.get_process_index(self._resolved_run.framework)
            in self._process_index_list
        )
    ) and (
        self._resolved_run is not None
        and not self._resolved_run.metric_only_run
    ):
      return True
    return False

  def _report_profiler_session(
      self, create_new_session: bool, context_msg: str
  ) -> None:
    framework = (
        self._resolved_run.framework
        if self._resolved_run
        else mlrun_types.Framework.JAX
    )
    if (
        self._process_index_list is None
        and not host_utils.is_local_master_process(framework)
    ):
      logger.info(
          "Skipping programmatic profiler session report on non-local-master"
          " process."
      )
      return
    if self._start_time is None or self._session_phase is None:
      logger.error(
          "Profiler session not set start time or session phase,"
          " skipping reporting."
      )
      return

    try:
      logger.info(
          "Scheduling programmatic profiler session report in background"
          " for %r",
          self._current_session_id,
      )
      global_manager.GlobalRunManager.get_instance().create_or_update_profiler_session(
          create_new_session=create_new_session,
          session_id=self._current_session_id,  # pyrefly: ignore[bad-argument-type]
          start_time=self._start_time,
          end_time=self._end_time,
          session_phase=self._session_phase,
          context_msg=context_msg,
      )
    except Exception:  # pylint: disable=broad-exception-caught
      logger.exception(
          "Failed to report programmatic profiler session for %r %r state %r",
          self._current_session_id,
          context_msg,
          self._session_phase,
      )

  @property
  def _is_profiling(self) -> bool:
    return self._profiling_state == ProfilingState.ACTIVE

  def _update_session_state(
      self,
      session_phase: str,
      log_msg: str | None = None,
  ) -> None:
    """Updates profiler session state, timestamps, and optional status log."""
    self._session_phase = session_phase
    self._profiling_state = (
        ProfilingState.ACTIVE
        if session_phase == "ACTIVE"
        else ProfilingState.IDLE
    )
    if self._profiling_state == ProfilingState.ACTIVE:
      if self._start_time is None:
        self._start_time = time.time()
      self._end_time = None
    else:
      self._end_time = time.time()
    if log_msg:
      logger.info(
          "profiling_status: %s (session_phase: %s)" % (log_msg, session_phase)
      )

  def _start_skipped_state(self) -> None:
    """Synchronizes ranks (if applicable) and transitions to SKIPPED state."""
    if (
        self._resolved_run is not None
        and not self._resolved_run.metric_only_run
        and self._engine is not None
    ):
      self._engine.synchronize_ranks()
      self._profiling_state = ProfilingState.SKIPPED
    logger.info("profiling_status: skipped")

  def _stop_skipped_state(self, safe_to_sync: bool = True) -> None:
    """Resets from SKIPPED to IDLE state and synchronizes ranks if safe."""
    self._profiling_state = ProfilingState.IDLE
    if safe_to_sync and self._engine is not None:
      self._engine.synchronize_ranks()

  def start(self, session_id: str | None = None) -> None:
    """Starts the profiler.

    Args:
        session_id: The session ID to use for the profiling session. If None,
          use the current timestamp.
    """
    # Ensure initialization happens before starting
    self._ensure_initialized()

    if self._profiling_state != ProfilingState.IDLE:
      logger.warning("Profiling is already active. Call stop() first.")
      return

    if not self._should_profile():
      self._start_skipped_state()
      return

    if self._engine is None or self._gcs_profile_dir is None:
      raise exceptions.ProfilingError("Profiler is not properly initialized.")

    self._start_time = time.time()
    self._end_time = None
    try:
      self._current_session_id = host_utils.effective_session_id(session_id)
      self._profiler_handle = self._engine.start_trace(
          self._gcs_profile_dir, self._current_session_id
      )
      self._update_session_state(
          session_phase="ACTIVE",
          log_msg="started",
      )
    except Exception as e:  # pylint: disable=broad-exception-caught
      logger.error("Error starting profiler: %s", e)
      self._update_session_state(
          session_phase="FAILED",
      )
      self._profiling_state = ProfilingState.SKIPPED
      if self._engine.should_report_session():
        self._report_profiler_session(
            create_new_session=True, context_msg="on_start"
        )
      return

    if self._engine.should_report_session():
      self._report_profiler_session(
          create_new_session=True, context_msg="on_start"
      )

  def start_continuous_profiling(
      self,
      port: int = 9999,
      device_tracer_level: (
          mlrun_types.DeviceTracerLevel | str
      ) = mlrun_types.DeviceTracerLevel.DEVICE_TRACER_LEVEL_ENABLED,
      session_id: str | None = None,
  ) -> None:
    """Starts continuous profiling on this host and reports it.

    Args:
        port: The port of the on-demand profiler server.
        device_tracer_level: The device tracer level, or its name.
        session_id: The sweep ID shared by all hosts. If None, it is derived
          from the ML run ID.
    """
    # pylint: disable-next=protected-access
    level = mlrun_types._parse_enum_field(
        device_tracer_level,
        mlrun_types.DeviceTracerLevel,
        "device_tracer_level",
        "DEVICE_TRACER_LEVEL_",
    )
    if level is None:
      raise exceptions.MLRunConfigurationError(
          f"Invalid device_tracer_level {device_tracer_level!r}."
      )
    if session_id is not None and not _SWEEP_ID_PATTERN.fullmatch(session_id):
      raise exceptions.MLRunConfigurationError(
          f"Invalid session_id {session_id!r}."
      )
    self._ensure_initialized()
    run = self._resolved_run
    if self._engine is None or run is None:
      raise exceptions.ProfilingError("Profiler is not properly initialized.")

    if (
        not self._should_profile()
        or run.control_plane_url  # No self-hosted continuous profiling.
        or not host_utils.is_local_master_process(run.framework)
    ):
      logger.info("continuous_profiling_status: skipped")
      return

    if not _start_continuous_profiling_lock.acquire(blocking=False):
      logger.info(
          "continuous_profiling_status: skipped (another start is in progress)"
      )
      return
    try:
      self._start_continuous_profiling_locked(
          self._engine, port, level, session_id, run
      )
    finally:
      _start_continuous_profiling_lock.release()

  def _start_continuous_profiling_locked(
      self,
      engine: BaseProfilerEngine,
      port: int,
      level: mlrun_types.DeviceTracerLevel,
      session_id: str | None,
      run: mlrun_types.MLRun,
  ) -> None:
    """Starts and reports continuous profiling, holding the start lock."""
    manager = global_manager.GlobalRunManager.get_instance()
    if manager.is_continuous_profiling_report_pending():
      logger.info(
          "continuous_profiling_status: skipped (a previous start is still"
          " being reported)"
      )
      return

    # The sweep ID and repository root derive from the canonical run ID.
    if not manager.is_run_synced():
      logger.error(
          "continuous_profiling_status: failed (the ML run is not synced with"
          " the control plane yet; call start_continuous_profiling again"
          " later)"
      )
      return

    if not run.gcs_path:
      logger.error(
          "continuous_profiling_status: failed (the ML run has no GCS path)"
      )
      return

    sweep_id = _continuous_profiling_sweep_id(run.name, session_id)
    started_key = (run.name, sweep_id)
    with _started_sweeps_lock:
      already_started = started_key in _started_continuous_profiling_sweeps
    if already_started:
      logger.info(
          "continuous_profiling_status: skipped (already started for %s)",
          sweep_id,
      )
      return

    start_time = time.time()
    status = None
    try:
      engine.start_continuous_profiling(
          port,
          sweep_id,
          _continuous_profiling_repository_root(run.gcs_path, run.name),
          host_utils.get_hostname(),
          0
          if level == mlrun_types.DeviceTracerLevel.DEVICE_TRACER_LEVEL_DISABLED
          else 1,
      )
      session_phase = "SUCCEEDED"
      with _started_sweeps_lock:
        _started_continuous_profiling_sweeps.add(started_key)
      logger.info("continuous_profiling_status: started (%s)", sweep_id)
    except Exception as e:  # pylint: disable=broad-exception-caught
      logger.error("Error starting continuous profiling: %s", e)
      session_phase = "FAILED"
      status = (
          {"code": e.code, "message": e.message}
          if isinstance(e, ContinuousProfilingError)
          else {"code": _GRPC_CODE_UNKNOWN, "message": str(e)}
      )

    self._report_continuous_profiling(
        sweep_id, start_time, session_phase, level, port, status, started_key
    )

  def _report_continuous_profiling(
      self,
      sweep_id: str,
      start_time: float,
      session_phase: str,
      level: mlrun_types.DeviceTracerLevel,
      port: int,
      status: dict[str, typing.Any] | None,
      started_key: tuple[str, str],
  ) -> None:
    try:
      logger.info(
          "Reporting continuous profiling sweep %r to the control plane",
          sweep_id,
      )
      global_manager.GlobalRunManager.get_instance().start_continuous_profiling(
          sweep_id=sweep_id,
          start_time=start_time,
          session_phase=session_phase,
          device_tracer_level=level.value,
          xprof_server_port=port,
          status=status,
          stop_local=(
              functools.partial(
                  _stop_local_continuous_profiling, port, started_key
              )
              if session_phase == "SUCCEEDED"
              else None
          ),
      )
    except Exception:  # pylint: disable=broad-exception-caught
      logger.exception(
          "Failed to report continuous profiling for %r state %r",
          sweep_id,
          session_phase,
      )

  def stop(self):
    """Stops the profiler."""
    if self._profiling_state == ProfilingState.SKIPPED:
      self._stop_skipped_state(safe_to_sync=True)
      return

    if self._profiling_state != ProfilingState.ACTIVE:
      logger.warning("No active profiling session to stop.")
      return

    if self._engine is None or self._gcs_profile_dir is None:
      logger.warning("Profiler engine or GCS directory is not initialized.")
      return

    try:
      self._engine.stop_trace(self._profiler_handle, self._gcs_profile_dir)
      self._update_session_state(
          session_phase="SUCCEEDED",
          log_msg="stopped",
      )
      logger.info(
          "profiling traces should be available at: %s", self._gcs_profile_dir
      )
    except Exception:  # pylint: disable=broad-exception-caught
      self._update_session_state(
          session_phase="FAILED",
      )

    if self._engine.should_report_session():
      self._report_profiler_session(
          create_new_session=False,
          context_msg="on_stop",
      )

  def __enter__(self):
    """Context manager entry point."""
    self._ensure_initialized()
    if not self._should_profile():
      self._start_skipped_state()
      return self

    if self._engine is None or self._gcs_profile_dir is None:
      raise exceptions.ProfilingError("Profiler is not properly initialized.")

    self._current_session_id = host_utils.effective_session_id(None)
    self._start_time = time.time()
    self._end_time = None

    try:
      self._trace_context_manager = self._engine.get_trace_context(
          self._gcs_profile_dir, self._current_session_id
      )
      self._trace_context_manager.__enter__()
      self._update_session_state(
          session_phase="ACTIVE",
          log_msg="context_started",
      )
    except Exception as e:  # pylint: disable=broad-exception-caught
      logger.error("Error starting profiler in context manager: %s", e)
      self._update_session_state(
          session_phase="FAILED",
      )
      self._profiling_state = ProfilingState.SKIPPED
      if self._engine.should_report_session():
        self._report_profiler_session(
            create_new_session=True, context_msg="on_context_enter"
        )
      return self

    if self._engine.should_report_session():
      self._report_profiler_session(
          create_new_session=True, context_msg="on_context_enter"
      )

    return self

  def __exit__(self, exc_type, exc_val, exc_tb):
    """Context manager exit point."""
    if self._profiling_state == ProfilingState.SKIPPED:
      self._stop_skipped_state(safe_to_sync=exc_type is None)
      return

    if self._profiling_state == ProfilingState.ACTIVE:
      if (
          self._trace_context_manager is not None
          and self._engine is not None
      ):
        self._engine.exit_trace_context(
            self._trace_context_manager,
            exc_type,
            exc_val,
            exc_tb,
        )

      phase = "SUCCEEDED" if exc_type is None else "FAILED"
      self._update_session_state(
          session_phase=phase,
          log_msg="context_stopped",
      )
      logger.info(
          "profiling traces should be available at: %s",
          self._gcs_profile_dir,
      )

      if (
          self._engine is not None
          and self._engine.should_report_session()
      ):
        self._report_profiler_session(
            create_new_session=False,
            context_msg="on_context_exit",
        )

  def __call__(self, func):
    """Decorator for profiling a function."""

    def wrapper(*args, **kwargs):
      self._ensure_initialized()

      logger.info(
          "Profiling function '%s' with xprof decorator.", func.__name__
      )
      self.start()
      try:
        result = func(*args, **kwargs)
      finally:
        self.stop()
      return result

    return wrapper


# ==============================================================================
# Wrappers for On-Demand Xprof Profiling Server
# ==============================================================================

class _OnDemandXprofManager:
  """Manages the state of the on-demand xprof server to ensure thread safety."""

  def __init__(self):
    self._started = False
    self._lock = threading.Lock()
    self._engine = None

  def start(self, port: int = 9999):
    """Starts the on-demand xprof server if not already running."""
    with self._lock:
      if not self._started:
        logger.info(
            "Starting on-demand xprof profiling session on port %s.", port
        )

        current_run = global_manager.get_current_run()
        framework = current_run.framework if current_run else None

        self._engine = get_profiler_engine(framework)
        self._engine.start_server(port)

        self._started = True
        logger.info("On-demand xprof profiling session started.")
      else:
        logger.warning("On-demand xprof profiling session already started.")

  def stop(self):
    """Stops the on-demand xprof server if running."""
    with self._lock:
      if self._started:
        logger.info("Stopping on-demand xprof profiling session.")
        if self._engine is not None:
          self._engine.stop_server()
          self._engine = None

        self._started = False
        logger.info("On-demand xprof profiling session stopped.")


_ondemand_xprof_manager = _OnDemandXprofManager()


def start_on_demand_xprof(port: int = 9999):
  """Starts an xprofz to allow on-demand profiling."""
  _ondemand_xprof_manager.start(port)


def stop_on_demand_xprof():
  """Stops an xprofz to allow on-demand profiling."""
  _ondemand_xprof_manager.stop()


def start_continuous_profiling(
    port: int = 9999,
    device_tracer_level: (
        mlrun_types.DeviceTracerLevel | str
    ) = mlrun_types.DeviceTracerLevel.DEVICE_TRACER_LEVEL_ENABLED,
    session_id: str | None = None,
    process_index_list: list[int] | None = None,
) -> None:
  """Starts continuous profiling and reports it to Google Cloud ML Diagnostics.

  Continuous profiling keeps recording device activity in a TPU circular
  buffer, so that snapshots of the most recent activity can be taken from the
  Cluster Director UI at any time. Call this on every host after
  `machinelearning_run(..., on_demand_xprof=True)`, like `Xprof.start()`: the
  local master process of each selected host starts continuous profiling on
  the on-demand profiler server, and the result is reported to the control
  plane, which groups all hosts into one sweep. If the control plane is busy or
  not ready yet, the report is retried in the background. Host and
  Python tracing are not available. There is no stop API; stop it from the
  Cluster Director UI.

  Args:
    port: The port of the on-demand profiler server (9999 with
      `on_demand_xprof=True`).
    device_tracer_level: The device tracer level, or its name.
    session_id: The sweep ID shared by all hosts: 1 to 128 characters from
      `[A-Za-z0-9._-]`, starting with a letter or digit. If None, it is derived
      from the ML run ID. A stopped sweep cannot be restarted with the same ID,
      so pass a new session_id to start again after a stop.
    process_index_list: The process indices of the hosts to profile, as for
      `Xprof`; None profiles all hosts.
  """
  Xprof(process_index_list=process_index_list).start_continuous_profiling(
      port=port, device_tracer_level=device_tracer_level, session_id=session_id
  )
