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

"""Module for registering and managing ML runs."""

from collections.abc import Mapping, Sequence
import dataclasses
import datetime
import enum
import math
import re
from typing import Any, TypeVar

from google_cloud_mldiagnostics.custom_types import exceptions
from google_cloud_mldiagnostics.utils import gcp

_E = TypeVar("_E", bound=enum.Enum)
_MAX_PROTO_DURATION_SECONDS = 315_576_000_000
_PROFILER_TARGET_RESOURCE_RE = re.compile(
    r"^projects/[^/\s]+/locations/[^/\s]+/machineLearningRuns/"
    r"[^/\s]+/profilerTargets/[^/\s]+$"
)


class RunPhase(enum.Enum):
  """Enumeration of possible run phases for machine learning runs."""

  # Phase is not specified.
  PHASE_UNSPECIFIED = "RUN_PHASE_UNSPECIFIED"
  # Run is active.
  PHASE_ACTIVE = "ACTIVE"
  # Run is completed.
  PHASE_COMPLETED = "COMPLETED"
  # Run is failed.
  PHASE_FAILED = "FAILED"


# TODO([INTERNAL]): Separate vLLM into a serving engine enum.
class Framework(enum.Enum):
  JAX = "JAX"
  PYTORCH = "PYTORCH"


class ServingEngine(enum.Enum):
  NONE = "NONE"
  VLLM = "VLLM"


class AcceleratorOrchestrator(enum.Enum):
  NONE = "NONE"
  PATHWAYS = "PATHWAYS"


class ApplicationFramework(enum.Enum):
  """Enumeration of supported application frameworks."""

  NONE = "NONE"
  MAXTEXT = "MAXTEXT"
  AXLEARN = "AXLEARN"
  MAXDIFFUSION = "MAXDIFFUSION"


class RlOrchestrator(enum.Enum):
  """Enumeration of supported RL orchestrators."""

  NONE = "NONE"
  TUNIX = "TUNIX"


class Orchestrator(str, enum.Enum):
  """Enumeration of supported workload orchestrators."""

  GKE = "GKE"
  SLURM = "SLURM"
  CUSTOM = "CUSTOM"
  NONE = "NONE"


# Self-hosted `workload_details["kind"]` value for Slurm jobs, whose terminal
# states are reported by the cluster agent.
SLURM_WORKLOAD_KIND = "SlurmJob"

_CANONICAL_K8S_WORKLOAD_KINDS = {
    "job": "Job",
    "jobset": "JobSet",
    "leaderworkerset": "LeaderWorkerSet",
    "lws": "LeaderWorkerSet",
    "rayjob": "RayJob",
    "statefulset": "StatefulSet",
    "deployment": "Deployment",
    "raycluster": "RayCluster",
}


def normalize_k8s_workload_kind(kind: str | None) -> str:
  """Trims `kind` and canonicalizes known Kubernetes workload kinds."""
  cleaned = (kind or "").strip()
  if not cleaned:
    return ""
  return _CANONICAL_K8S_WORKLOAD_KINDS.get(cleaned.lower(), cleaned)


ALLOWED_GKE_WORKLOAD_DETAIL_KEYS = frozenset({
    "id",
    "kind",
    "cluster",
    "namespace",
    "parent_workload",
    "creation-timestamp",
    "labels",
})


class CaptureType(enum.Enum):
  """Enumeration of supported automatic profile capture types."""

  CAPTURE_TYPE_UNSPECIFIED = "CAPTURE_TYPE_UNSPECIFIED"
  SNAPSHOT_OVER_ON_DEMAND = "SNAPSHOT_OVER_ON_DEMAND"
  ON_DEMAND_OVER_SNAPSHOT = "ON_DEMAND_OVER_SNAPSHOT"
  ONLY_ON_DEMAND = "ONLY_ON_DEMAND"
  ONLY_SNAPSHOT = "ONLY_SNAPSHOT"


class HostTracerLevel(enum.Enum):
  """Enumeration of host tracer levels for profiling."""

  HOST_TRACER_LEVEL_UNSPECIFIED = "HOST_TRACER_LEVEL_UNSPECIFIED"
  HOST_TRACER_LEVEL_DISABLED = "HOST_TRACER_LEVEL_DISABLED"
  HOST_TRACER_LEVEL_CRITICAL = "HOST_TRACER_LEVEL_CRITICAL"
  HOST_TRACER_LEVEL_INFO = "HOST_TRACER_LEVEL_INFO"
  HOST_TRACER_LEVEL_VERBOSE = "HOST_TRACER_LEVEL_VERBOSE"


class DeviceTracerLevel(enum.Enum):
  """Enumeration of device tracer levels for profiling."""

  DEVICE_TRACER_LEVEL_UNSPECIFIED = "DEVICE_TRACER_LEVEL_UNSPECIFIED"
  DEVICE_TRACER_LEVEL_DISABLED = "DEVICE_TRACER_LEVEL_DISABLED"
  DEVICE_TRACER_LEVEL_ENABLED = "DEVICE_TRACER_LEVEL_ENABLED"


class PythonTracerLevel(enum.Enum):
  """Enumeration of Python tracer levels for profiling."""

  PYTHON_TRACER_LEVEL_UNSPECIFIED = "PYTHON_TRACER_LEVEL_UNSPECIFIED"
  PYTHON_TRACER_LEVEL_DISABLED = "PYTHON_TRACER_LEVEL_DISABLED"
  PYTHON_TRACER_LEVEL_ENABLED = "PYTHON_TRACER_LEVEL_ENABLED"


_AUTO_CAPTURE_KEY_MAP: dict[str, str] = {
    "enabled": "enabled",
    "default_duration": "default_duration",
    "defaultDuration": "default_duration",
    "capture_type": "capture_type",
    "captureType": "capture_type",
    "default_profiler_targets": "default_profiler_targets",
    "defaultProfilerTargets": "default_profiler_targets",
    "host_tracer_level": "host_tracer_level",
    "hostTracerLevel": "host_tracer_level",
    "device_tracer_level": "device_tracer_level",
    "deviceTracerLevel": "device_tracer_level",
    "python_tracer_level": "python_tracer_level",
    "pythonTracerLevel": "python_tracer_level",
    "max_session_count_per_event": "max_session_count_per_event",
    "maxSessionCountPerEvent": "max_session_count_per_event",
}

_AUTO_CAPTURE_CAMEL_CASE_MAP: dict[str, str] = {
    "enabled": "enabled",
    "default_duration": "defaultDuration",
    "defaultDuration": "defaultDuration",
    "capture_type": "captureType",
    "captureType": "captureType",
    "default_profiler_targets": "defaultProfilerTargets",
    "defaultProfilerTargets": "defaultProfilerTargets",
    "host_tracer_level": "hostTracerLevel",
    "hostTracerLevel": "hostTracerLevel",
    "device_tracer_level": "deviceTracerLevel",
    "deviceTracerLevel": "deviceTracerLevel",
    "python_tracer_level": "pythonTracerLevel",
    "pythonTracerLevel": "pythonTracerLevel",
    "max_session_count_per_event": "maxSessionCountPerEvent",
    "maxSessionCountPerEvent": "maxSessionCountPerEvent",
}


def _parse_enum_field(
    value: Any,
    enum_cls: type[_E],
    field_name: str,
    prefix: str,
) -> _E | None:
  """Validates and normalizes an enum field from an Enum instance or string."""
  if value is None:
    return None
  if isinstance(value, enum_cls):
    return value
  if isinstance(value, str):
    normalized = value.strip().upper()
    if normalized in enum_cls.__members__:
      return enum_cls[normalized]
    prefixed = f"{prefix}{normalized}"
    if prefixed in enum_cls.__members__:
      return enum_cls[prefixed]
    raise exceptions.MLRunConfigurationError(
        f"Invalid {field_name}: {value!r}. Supported values are:"
        f" {[e.value for e in enum_cls]}"
    )
  raise exceptions.MLRunConfigurationError(
      f"Invalid {field_name}: {value!r}. Expected {enum_cls.__name__} or str."
  )


def _normalize_duration(
    duration: str | int | float | datetime.timedelta | None,
) -> str | None:
  """Validates and normalizes a duration value into '<seconds>s' format."""
  if duration is None:
    return None
  if isinstance(duration, bool):
    raise exceptions.MLRunConfigurationError(
        "Invalid default_duration: boolean values are not supported."
    )
  if isinstance(duration, str):
    stripped = duration.strip()
    if not stripped.endswith("s"):
      raise exceptions.MLRunConfigurationError(
          f"Invalid default_duration: {duration!r}. Duration string must"
          " end with 's' (e.g., '10s')."
      )
    num_str = stripped[:-1]
    if num_str != num_str.strip():
      raise exceptions.MLRunConfigurationError(
          f"Invalid default_duration: {duration!r}. Duration prefix must"
          " be a valid number of seconds without whitespace."
      )
    try:
      duration = float(num_str)
    except ValueError as exc:
      raise exceptions.MLRunConfigurationError(
          f"Invalid default_duration: {duration!r}. Duration prefix must"
          " be a valid number of seconds."
      ) from exc
  elif isinstance(duration, datetime.timedelta):
    duration = duration.total_seconds()
  elif not isinstance(duration, (int, float)):
    raise exceptions.MLRunConfigurationError(
        f"Invalid default_duration: {duration!r}. Expected str, int, float, or"
        " datetime.timedelta."
    )
  if not math.isfinite(duration) or duration <= 0:
    raise exceptions.MLRunConfigurationError(
        "Invalid default_duration: duration must be a finite number"
        " greater than 0 seconds."
    )
  if duration > _MAX_PROTO_DURATION_SECONDS:
    raise exceptions.MLRunConfigurationError(
        "Invalid default_duration: duration must not exceed"
        f" {_MAX_PROTO_DURATION_SECONDS} seconds."
    )
  formatted = f"{duration:.9f}".rstrip("0").rstrip(".")
  if not formatted or formatted == "0":
    raise exceptions.MLRunConfigurationError(
        "Invalid default_duration: duration must be a finite number"
        " greater than 0 seconds (at least 1e-9s)."
    )
  return f"{formatted}s"


@dataclasses.dataclass(frozen=True)
class AutoCaptureSettings:
  """Configuration settings for automatic profile capture on an MLRun.

  Attributes:
    enabled: Whether automatic profile capture is enabled for the run
      (``bool | None``).
    default_duration: Default profiling duration per auto-capture session,
      normalized to ``"<seconds>s"`` (backend default is ``"10s"`` when unset).
      Accepts a ``"<s>s"`` string, positive ``int``/``float`` seconds (up to
      ``315_576_000_000``), or ``datetime.timedelta``.
    capture_type: Strategy for automatic profile capture (``CaptureType`` or
      case-insensitive string name).
    default_profiler_targets: Tuple of bare target IDs (without ``"/"``) or
      full resource names matching ``"projects/{project}/locations/{location}/``
      ``machineLearningRuns/{run}/profilerTargets/{target}"`` to profile by
      default. Note that ``SNAPSHOT`` auto-capture on the backend matches
      ``default_profiler_targets`` by exact string equality against
      ``ContinuousProfilingSweep.profiler_targets``.
    host_tracer_level: Host tracer level for auto-captured sessions
      (``HostTracerLevel`` or case-insensitive string name).
    device_tracer_level: Device tracer level for auto-captured sessions
      (``DeviceTracerLevel`` or case-insensitive string name).
    python_tracer_level: Python tracer level for auto-captured sessions
      (``PythonTracerLevel`` or case-insensitive string name).
    max_session_count_per_event: Maximum number of profiler sessions that can
      be automatically captured per performance degradation event (positive
      ``int``, backend default is ``500`` when unset).
  """

  enabled: bool | None = None
  default_duration: str | int | float | datetime.timedelta | None = None
  capture_type: CaptureType | str | None = None
  default_profiler_targets: Sequence[str] | None = None
  host_tracer_level: HostTracerLevel | str | None = None
  device_tracer_level: DeviceTracerLevel | str | None = None
  python_tracer_level: PythonTracerLevel | str | None = None
  max_session_count_per_event: int | None = None

  def __post_init__(self) -> None:
    if self.enabled is not None and not isinstance(self.enabled, bool):
      raise exceptions.MLRunConfigurationError(
          f"Invalid enabled: {self.enabled!r}. Expected bool."
      )
    object.__setattr__(
        self, "default_duration", _normalize_duration(self.default_duration)
    )
    object.__setattr__(
        self,
        "capture_type",
        _parse_enum_field(
            self.capture_type,
            CaptureType,
            "capture_type",
            "CAPTURE_TYPE_",
        ),
    )
    if self.default_profiler_targets is not None:
      if not isinstance(self.default_profiler_targets, Sequence) or isinstance(
          self.default_profiler_targets, (str, bytes, bytearray)
      ):
        raise exceptions.MLRunConfigurationError(
            "Invalid default_profiler_targets:"
            f" {self.default_profiler_targets!r}. Expected a sequence (e.g.,"
            " list or tuple) of strings."
        )
      normalized_targets: list[str] = []
      for target in self.default_profiler_targets:
        if not isinstance(target, str) or not target.strip():
          raise exceptions.MLRunConfigurationError(
              "Invalid default_profiler_targets: all targets must be"
              f" non-empty strings, got {target!r}."
          )
        stripped_target = target.strip()
        if "/" in stripped_target and not _PROFILER_TARGET_RESOURCE_RE.match(
            stripped_target
        ):
          raise exceptions.MLRunConfigurationError(
              f"Invalid profiler target {target!r} in"
              " default_profiler_targets. Expected a bare target ID (without"
              " '/') or a full resource name matching"
              " 'projects/{project}/locations/{location}/"
              "machineLearningRuns/{run}/profilerTargets/{target}'."
          )
        normalized_targets.append(stripped_target)
      object.__setattr__(
          self, "default_profiler_targets", tuple(normalized_targets)
      )

    object.__setattr__(
        self,
        "host_tracer_level",
        _parse_enum_field(
            self.host_tracer_level,
            HostTracerLevel,
            "host_tracer_level",
            "HOST_TRACER_LEVEL_",
        ),
    )
    object.__setattr__(
        self,
        "device_tracer_level",
        _parse_enum_field(
            self.device_tracer_level,
            DeviceTracerLevel,
            "device_tracer_level",
            "DEVICE_TRACER_LEVEL_",
        ),
    )
    object.__setattr__(
        self,
        "python_tracer_level",
        _parse_enum_field(
            self.python_tracer_level,
            PythonTracerLevel,
            "python_tracer_level",
            "PYTHON_TRACER_LEVEL_",
        ),
    )
    if self.max_session_count_per_event is not None:
      if (
          isinstance(self.max_session_count_per_event, bool)
          or not isinstance(self.max_session_count_per_event, int)
          or self.max_session_count_per_event <= 0
      ):
        raise exceptions.MLRunConfigurationError(
            "Invalid max_session_count_per_event:"
            f" {self.max_session_count_per_event!r}. Expected a positive"
            " integer."
        )

  def to_dict(self) -> dict[str, Any]:
    """Serializes AutoCaptureSettings to REST API camelCase dictionary."""
    result: dict[str, Any] = {}
    if self.enabled is not None:
      result["enabled"] = self.enabled
    if self.default_duration is not None:
      result["defaultDuration"] = self.default_duration
    if isinstance(self.capture_type, CaptureType):
      result["captureType"] = self.capture_type.value
    if self.default_profiler_targets is not None:
      result["defaultProfilerTargets"] = list(self.default_profiler_targets)
    if isinstance(self.host_tracer_level, HostTracerLevel):
      result["hostTracerLevel"] = self.host_tracer_level.value
    if isinstance(self.device_tracer_level, DeviceTracerLevel):
      result["deviceTracerLevel"] = self.device_tracer_level.value
    if isinstance(self.python_tracer_level, PythonTracerLevel):
      result["pythonTracerLevel"] = self.python_tracer_level.value
    if self.max_session_count_per_event is not None:
      result["maxSessionCountPerEvent"] = self.max_session_count_per_event
    return result

  @classmethod
  def from_dict(cls, data: Mapping[str, Any]) -> "AutoCaptureSettings":
    """Creates an AutoCaptureSettings instance from a mapping."""
    if not isinstance(data, Mapping):
      raise exceptions.MLRunConfigurationError(
          f"Invalid auto_capture_settings: {data!r}. Expected"
          " AutoCaptureSettings or dict."
      )
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
      if key not in _AUTO_CAPTURE_KEY_MAP:
        raise exceptions.MLRunConfigurationError(
            f"Unknown field {key!r} in auto_capture_settings. Supported"
            f" fields are: {sorted(set(_AUTO_CAPTURE_KEY_MAP.values()))}"
        )
      canonical_key = _AUTO_CAPTURE_KEY_MAP[key]
      if canonical_key in kwargs:
        raise exceptions.MLRunConfigurationError(
            f"Duplicate field {canonical_key!r} in auto_capture_settings."
        )
      kwargs[canonical_key] = value
    return cls(**kwargs)


def validate_auto_capture_settings(
    settings: AutoCaptureSettings | Mapping[str, Any] | None,
) -> AutoCaptureSettings | None:
  """Validates and normalizes auto_capture_settings into AutoCaptureSettings."""
  if settings is None:
    return None
  if isinstance(settings, AutoCaptureSettings):
    return settings
  if isinstance(settings, Mapping):
    return AutoCaptureSettings.from_dict(settings)
  raise exceptions.MLRunConfigurationError(
      f"Invalid auto_capture_settings: {settings!r}. Expected"
      " mlrun_types.AutoCaptureSettings or dict."
  )


class ConfigDict(dict):
  """A dictionary that supports both dict-style and attribute-style access."""

  def __setattr__(self, name: str, value: Any) -> None:
    """Allow setting values using dot notation."""
    self[name] = value

  def __getattr__(self, name: str) -> Any:
    """Allow getting values using dot notation."""
    try:
      return self[name]
    except KeyError as exc:
      raise AttributeError(
          f"'{self.__class__.__name__}' object has no attribute '{name}'"
      ) from exc

  def update(self, *args, **kwargs):
    """Update the dictionary and maintain attribute access."""
    super().update(*args, **kwargs)
    # Ensure new keys are accessible as attributes
    for key in self.keys():
      if not hasattr(self, key):
        setattr(self, key, self[key])
    self.control_plane_client.update_ml_run(
        self
    )  # TODO([INTERNAL]): Add support for updating ML run after client ready.

  def __delattr__(self, name: str) -> None:
    """Allow deleting values using dot notation."""
    try:
      del self[name]
    except KeyError as exc:
      raise AttributeError(
          f"'{self.__class__.__name__}' object has no attribute '{name}'"
      ) from exc


@dataclasses.dataclass
class MLRun:
  """Represents a machine learning run with configurations and metadata."""

  # Required fields
  name: str

  # fields with defaults if not provided by users
  run_group: str = ""
  configs: Mapping[str, Any] | None = None
  gcs_path: str | None = None

  # Fields with default values before GKE integration
  location: str = "us-central1"
  project: str = "supercomputer-testing"

  # Fields assigned/updated by SDK
  run_phase: RunPhase = RunPhase.PHASE_ACTIVE

  # Fields computed during initialization (excluded from __init__)
  created_at: str | None = None
  workload_details: dict[str, Any] | None = None
  workload_targets: list[dict[str, Any]] | None = None
  orchestrator: str | None = None
  display_name: str = ""
  on_demand_xprof: bool = False
  log_system_metrics: bool = False
  metric_only_run: bool = False
  environment: str = ""
  framework: Framework = Framework.JAX
  serving_engine: ServingEngine = ServingEngine.NONE
  metrics_exporter_config: dict[str, Any] | None = None
  accelerator_orchestrator: AcceleratorOrchestrator = (
      AcceleratorOrchestrator.NONE
  )
  application_framework: ApplicationFramework = ApplicationFramework.NONE
  rl_orchestrator: RlOrchestrator = RlOrchestrator.NONE
  auto_capture_settings: AutoCaptureSettings | None = None

  # Self-hosted fields.
  control_plane_url: str | None = None
  ml_run_id: str | None = None
  cluster_id: str | None = None
  workload_id: str | None = None
  namespace: str | None = None

  def __post_init__(self) -> None:
    # Self-contained runs (control_plane_url set) have no concept of a GCP
    # region, so location is not validated.
    if not self.control_plane_url:
      gcp.validate_region(self.location)
    self.auto_capture_settings = validate_auto_capture_settings(
        self.auto_capture_settings
    )
    if (
        self.metric_only_run
        and self.auto_capture_settings is not None
        and self.auto_capture_settings.enabled
    ):
      raise exceptions.MLRunConfigurationError(
          "auto_capture_settings cannot be enabled when metric_only_run=True."
          " Automatic profile capture requires the XProf profiling tool."
      )
