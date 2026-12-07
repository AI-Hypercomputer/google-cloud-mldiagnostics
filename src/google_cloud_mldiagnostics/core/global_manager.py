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

"""Module for managing global state."""

from collections.abc import Callable, Mapping
import dataclasses
import logging
import random
import threading
import time
from typing import Any, Dict, Optional

from google_cloud_mldiagnostics import _version
from google_cloud_mldiagnostics.clients import control_plane_client
from google_cloud_mldiagnostics.clients import logging_client
from google_cloud_mldiagnostics.clients import self_hosted_diagon_service_client
from google_cloud_mldiagnostics.custom_types import exceptions
from google_cloud_mldiagnostics.custom_types import metric_types
from google_cloud_mldiagnostics.custom_types import mlrun_types
from google_cloud_mldiagnostics.exporters import base_exporter
from google_cloud_mldiagnostics.exporters import cloud_logging
from google_cloud_mldiagnostics.exporters import otel_exporter
from google_cloud_mldiagnostics.utils import host_utils
import requests

logger = logging.getLogger(__name__)

_GKE_RESPONSE_FIELD_MAP = (
    ("id", "id"),
    ("kind", "kind"),
    ("cluster", "cluster"),
    ("namespace", "namespace"),
    ("createTime", "creation-timestamp"),
)


def _should_write_to_control_plane(
    mlrun: mlrun_types.MLRun,
    *,
    is_local_master: bool | None = None,
) -> bool:
  """Returns True if the current host/process should write to control plane."""
  self_contained = bool(mlrun.control_plane_url)
  if (
      mlrun.orchestrator == mlrun_types.Orchestrator.GKE or self_contained
  ) and not host_utils.is_master_host(mlrun.framework, mlrun.serving_engine):
    return False
  if is_local_master is not None:
    return is_local_master
  return host_utils.is_local_master_process(mlrun.framework)


def _merge_workload_details_from_response(
    existing_details: Mapping[str, Any] | None,
    resp_workload_details: Mapping[str, Any],
) -> dict[str, Any]:
  """Merges control-plane workloadDetails into local MLRun state.

  Preserves both the nested control-plane fields (`gke`, `targets`) and the
  flattened local GKE fields (`id`, `kind`, `cluster`, `namespace`,
  `creation-timestamp`, `parent_workload`, `labels`).

  Args:
    existing_details: Existing local workload details dictionary.
    resp_workload_details: Workload details dictionary from the control-plane
      response.

  Returns:
    Merged workload details dictionary.
  """
  merged = (
      dict(existing_details) if isinstance(existing_details, Mapping) else {}
  )
  merged.update(resp_workload_details)
  gke_details = resp_workload_details.get("gke")
  if isinstance(gke_details, Mapping):
    for resp_key, local_key in _GKE_RESPONSE_FIELD_MAP:
      if gke_details.get(resp_key):
        merged[local_key] = gke_details[resp_key]
    if "parentWorkload" in gke_details:
      merged["parent_workload"] = gke_details.get("parentWorkload") or None
    if "labels" in gke_details:
      merged["labels"] = gke_details.get("labels")
  return merged


_find_profiler_target = host_utils.find_profiler_target


class GlobalRunManager:
  """Manages the global active run state using singleton pattern."""

  _instance: Optional["GlobalRunManager"] = None
  _lock = threading.RLock()
  _PROFILER_SESSION_CREATION_TIMEOUT_SEC = 20
  # The control plane runs one mutation per ML run and queues at most one more,
  # so it rejects concurrent reports from other hosts with HTTP 409 until
  # earlier reports finish. Large jobs need minutes.
  _CONTINUOUS_PROFILING_START_TIMEOUT_SEC = 600
  _MAX_GET_ML_RUN_ATTEMPTS = 2

  def __new__(cls, *args, **kwargs) -> "GlobalRunManager":
    """Ensure only one instance is created (thread-safe singleton)."""
    del args, kwargs
    if cls._instance is None:
      with cls._lock:
        if cls._instance is None:
          cls._instance = super(GlobalRunManager, cls).__new__(cls)
          cls._instance._initialized = False
          cls._instance._ml_run: Optional[mlrun_types.MLRun] = None  # pyrefly: ignore[bad-assignment]
          cls._instance._current_logging_client: Optional[  # pyrefly: ignore[bad-assignment]
              logging_client.LoggingClient
          ] = None
          cls._instance._metrics_exporter = None
          cls._instance._logs_exporter = None
          cls._instance._resource_attributes = None
          cls._instance._control_plane_client: (  # pyrefly: ignore[bad-assignment]
              control_plane_client.ControlPlaneClient
              | self_hosted_diagon_service_client.SelfHostedDiagonServiceClient
              | None
          ) = None
          cls._instance._timer_ps_creation: threading.Timer | None = None  # pyrefly: ignore[bad-assignment]
          cls._instance._ps_creation_start_time: float | None = None  # pyrefly: ignore[bad-assignment]
          cls._instance._timer_cp_start: threading.Timer | None = None  # pyrefly: ignore[bad-assignment]
          cls._instance._cp_start_time: float | None = None  # pyrefly: ignore[bad-assignment]
          cls._instance._run_synced: bool = False  # pyrefly: ignore[bad-assignment]
    return cls._instance

  def __init__(
      self, accelerator_type: metric_types.AcceleratorType | None = None
  ):
    """Initialize the instance.

    Args:
        accelerator_type: An optional accelerator type enum. If not provided, it
          will default to retrieving it from host_utils.
    """
    if not hasattr(self, "_initialized_constructor"):
      self._initialized_constructor = True
      self._initialized: bool = False
      self._ml_run: Optional[mlrun_types.MLRun] = None
      self._current_logging_client: Optional[logging_client.LoggingClient] = (
          None
      )

      self._metrics_exporter: Optional[base_exporter.BaseMetricsExporter] = None
      self._logs_exporter: Optional[base_exporter.BaseLogsExporter] = None
      self._resource_attributes: Optional[Dict[str, Any]] = None
      self._control_plane_client: (
          control_plane_client.ControlPlaneClient
          | self_hosted_diagon_service_client.SelfHostedDiagonServiceClient
          | None
      ) = None
      self._timer_ps_creation: threading.Timer | None = None
      self._ps_creation_start_time: float | None = None
      self._timer_cp_start: threading.Timer | None = None
      self._cp_start_time: float | None = None
      self._run_synced: bool = False

    if not hasattr(self, "_accelerator_type") or accelerator_type is not None:
      self._accelerator_type = (
          accelerator_type or host_utils.get_accelerator_type(framework=None)
      )

  def initialize(self, mlrun: mlrun_types.MLRun) -> None:
    """Initialize or update the singleton with new run information.

    Args:
        mlrun: The ML run to initialize. It may be mutated (e.g., its name
          updated to the canonical run ID) based on the control plane response.
    """
    with self._lock:
      if self._initialized:
        logger.info(
            "GlobalRunManager already initialized. Updating with new run"
            " information."
        )

      self._ml_run = mlrun
      self._run_synced = False
      if self._accelerator_type == metric_types.AcceleratorType.UNKNOWN:
        self._accelerator_type = host_utils.get_accelerator_type(
            mlrun.framework, mlrun.serving_engine
        )

      self_contained = bool(mlrun.control_plane_url)
      if self_contained:
        workload_kind = (
            mlrun.workload_details.get("kind")
            if isinstance(mlrun.workload_details, Mapping)
            else None
        )
        self._control_plane_client = (
            self_hosted_diagon_service_client.SelfHostedDiagonServiceClient(
                control_plane_url=mlrun.control_plane_url or "",
                cluster_id=mlrun.cluster_id,
                workload_kind=workload_kind,
            )
        )
      else:
        self._control_plane_client = control_plane_client.ControlPlaneClient(
            project_id=mlrun.project,
            location=mlrun.location,
            environment=mlrun.environment,
        )

      is_local_master = host_utils.is_local_master_process(mlrun.framework)
      is_master = _should_write_to_control_plane(
          mlrun, is_local_master=is_local_master
      )
      if not is_master:
        logger.info(
            "Skipping ML run initialization on control plane (run_group=%s,"
            " name=%s): Current host is not the master host.",
            mlrun.run_group,
            mlrun.name,
        )
        if not self._is_run_sync_needed(mlrun):
          self._run_synced = True
        elif is_local_master:
          self._sync_run_from_control_plane(mlrun)
      else:
        self._create_ml_run_on_control_plane(mlrun)

      resource_attributes = {
          "project_id": mlrun.project,
          "run_id": mlrun.name,
          "location": mlrun.location,
      }
      self._resource_attributes = resource_attributes

      self._current_logging_client = (
          None
          if self_contained
          else logging_client.LoggingClient(project_id=mlrun.project)
      )

      metrics_exporter_config = mlrun.metrics_exporter_config or {}
      default_mode = ["otel"] if self_contained else ["cloud_logging"]
      mode = metrics_exporter_config.get("mode", default_mode)
      user_config_destinations = metrics_exporter_config.get(
          "userConfig", default_mode
      )

      inner_metrics_exporters = []
      inner_logs_exporters = []

      otel_metrics_exporter = None
      otel_logs_exporter = None
      cloud_metrics_exporter = None
      cloud_logs_exporter = None

      if "otel" in mode:
        otel_metrics_ok = otel_exporter.OTelMetricsExporter.is_available()
        otel_logs_ok = otel_exporter.OTelLogsExporter.is_available()

        if otel_metrics_ok:
          otel_metrics_exporter = otel_exporter.OTelMetricsExporter(
              resource_attributes
          )
          inner_metrics_exporters.append(otel_metrics_exporter)

        if otel_logs_ok:
          otel_logs_exporter = otel_exporter.OTelLogsExporter(
              resource_attributes
          )
          inner_logs_exporters.append(otel_logs_exporter)

        if otel_metrics_ok and otel_logs_ok:
          logger.info("OpenTelemetry exporting enabled for mode.")
        else:
          logger.warning(
              "OpenTelemetry exporters are not fully available (metrics: %s,"
              " logs: %s). Falling back to Cloud Logging where unavailable.",
              otel_metrics_ok,
              otel_logs_ok,
          )

      if not self_contained and (
          "cloud_logging" in mode or not inner_metrics_exporters
      ):
        cloud_metrics_exporter = cloud_logging.CloudLoggingMetricsExporter(
            resource_attributes, client=self._current_logging_client
        )
        inner_metrics_exporters.append(cloud_metrics_exporter)
        logger.info("Cloud Logging metrics exporting enabled.")

      if not self_contained and (
          "cloud_logging" in mode or not inner_logs_exporters
      ):
        cloud_logs_exporter = cloud_logging.CloudLoggingLogsExporter(
            resource_attributes, client=self._current_logging_client
        )
        inner_logs_exporters.append(cloud_logs_exporter)
        logger.info("Cloud Logging logs exporting enabled.")

      # Wrap in composite for uniform handling
      self._metrics_exporter = base_exporter.CompositeMetricsExporter(
          inner_metrics_exporters, resource_attributes
      )
      self._logs_exporter = base_exporter.CompositeLogsExporter(
          inner_logs_exporters, resource_attributes
      )

      # Prepare userConfig exporters
      user_config_logs_exporters = []
      if "otel" in user_config_destinations:
        if otel_logs_exporter:
          user_config_logs_exporters.append(otel_logs_exporter)
        else:
          if otel_exporter.OTelLogsExporter.is_available():
            user_config_logs_exporters.append(
                otel_exporter.OTelLogsExporter(resource_attributes)
            )
          else:
            logger.warning(
                "OpenTelemetry logs dependencies not available for userConfig."
            )

      if not self_contained and (
          "cloud_logging" in user_config_destinations
          or not user_config_logs_exporters
      ):
        if cloud_logs_exporter:
          user_config_logs_exporters.append(cloud_logs_exporter)
        else:
          user_config_logs_exporters.append(
              cloud_logging.CloudLoggingLogsExporter(
                  resource_attributes, client=self._current_logging_client
              )
          )

      if not is_master:
        self._initialized = True
        return

      logger.debug(
          "GlobalRunManager: Checking mlrun.configs: %s", mlrun.configs
      )
      # Write userConfigs to Cloud Logging if available.
      if (
          mlrun.configs
          and isinstance(mlrun.configs, dict)
          and "userConfigs" in mlrun.configs
      ):
        logger.debug("GlobalRunManager: userConfigs found in mlrun.configs")
        try:
          if user_config_logs_exporters:
            logger.debug(
                "GlobalRunManager: Exporting userConfigs to %d exporters",
                len(user_config_logs_exporters),
            )
            entry = base_exporter.LogEntry(
                body={"userConfigs": mlrun.configs.get("userConfigs")},
                labels={
                    "namespace": "mlrun_configs",
                },
            )
            user_composite_exporter = base_exporter.CompositeLogsExporter(
                user_config_logs_exporters, resource_attributes
            )
            user_composite_exporter.export([entry])
            user_composite_exporter.force_flush()
          else:
            logger.warning("No logs exporters available to export userConfigs.")
        except Exception:  # pylint: disable=broad-exception-caught
          logger.exception(
              "Failed to write configs to Cloud Logging for run: %s",
              mlrun.name,
          )
        del mlrun.configs["userConfigs"]
      else:
        logger.debug(
            "GlobalRunManager: userConfigs NOT found in mlrun.configs or"
            " invalid type"
        )

      self._initialized = True

  def _sync_exporters_run_id(self, run_id: str) -> None:
    """Synchronizes run_id on active exporters and resource attributes."""
    if hasattr(self, "_resource_attributes") and isinstance(
        self._resource_attributes, dict
    ):
      self._resource_attributes["run_id"] = run_id

    exporters = []
    if self._metrics_exporter is not None:
      exporters.append(self._metrics_exporter)
    if self._logs_exporter is not None:
      exporters.append(self._logs_exporter)

    for exp in exporters:
      all_to_sync = [exp]
      if hasattr(exp, "_exporters") and isinstance(
          exp._exporters, (list, tuple)
      ):
        all_to_sync.extend(exp._exporters)

      for target in all_to_sync:
        if hasattr(target, "_run_id"):
          target._run_id = run_id
        if hasattr(target, "resource_attributes") and isinstance(
            target.resource_attributes, dict
        ):
          target.resource_attributes["run_id"] = run_id

  def _update_ml_run_from_response(
      self, response: Optional[Dict[str, Any]]
  ) -> None:
    """Updates active ML run state from an API response.

    Mutates ``self._ml_run.name`` in-place to the canonical run ID returned
    by the control plane and synchronizes resource attributes across exporters.

    Args:
        response: The response dictionary from the control plane API.
    """
    if not isinstance(response, dict) or self._ml_run is None:
      return

    resp_name = response.get("name")
    if isinstance(resp_name, str) and resp_name.strip():
      resp_id = resp_name.strip("/").split("/")[-1]
      if resp_id:
        self._ml_run.name = resp_id
        if self._ml_run.control_plane_url:
          self._ml_run.ml_run_id = resp_id
        self._run_synced = True
        self._sync_exporters_run_id(resp_id)

    if self._ml_run.control_plane_url and response.get("clusterId"):
      self._ml_run.cluster_id = response["clusterId"]

    resp_workload_details = response.get("workloadDetails")
    if isinstance(resp_workload_details, dict) and resp_workload_details:
      self._ml_run.workload_details = _merge_workload_details_from_response(
          self._ml_run.workload_details, resp_workload_details
      )

    if "autoCaptureSettings" in response:
      resp_auto_capture = response.get("autoCaptureSettings")
      if isinstance(resp_auto_capture, Mapping):
        # pylint: disable=protected-access
        known_settings = {
            k: v
            for k, v in resp_auto_capture.items()
            if k in mlrun_types._AUTO_CAPTURE_KEY_MAP
        }
        # pylint: enable=protected-access
        if known_settings:
          known_settings.setdefault("enabled", False)
        elif (
            not resp_auto_capture
            and self._ml_run.auto_capture_settings is not None
            and self._ml_run.auto_capture_settings.enabled is not None
            and not self._ml_run.auto_capture_settings.enabled
        ):
          known_settings["enabled"] = False
        if known_settings:
          try:
            self._ml_run.auto_capture_settings = (
                mlrun_types.AutoCaptureSettings.from_dict(known_settings)
            )
          except exceptions.MLRunConfigurationError:
            logger.warning(
                "Ignoring invalid autoCaptureSettings in control plane"
                " response: %s",
                resp_auto_capture,
            )
        else:
          self._ml_run.auto_capture_settings = None
      else:
        self._ml_run.auto_capture_settings = None

  def _is_run_sync_needed(self, mlrun: mlrun_types.MLRun) -> bool:
    """Returns True if the ML run requires resolution from the control plane."""
    if self._control_plane_client is None:
      return False
    if mlrun.control_plane_url:
      return True
    workload_details = mlrun.workload_details
    if not isinstance(workload_details, Mapping):
      return False
    orchestrator = mlrun.orchestrator
    is_gke = orchestrator == mlrun_types.Orchestrator.GKE or (
        orchestrator is None
        and host_utils.is_gke_workload_details(workload_details)
    )
    if not is_gke:
      return False
    return not bool(workload_details.get("creation-timestamp"))

  def _sync_run_from_control_plane(
      self, mlrun: mlrun_types.MLRun, **resolve_kwargs: Any
  ) -> None:
    """Synchronizes canonical ML run details from the control plane."""
    if self._control_plane_client is None:
      self._run_synced = True
      return
    if not self._is_run_sync_needed(mlrun):
      self._run_synced = True
      return
    try:
      response = self._control_plane_client.resolve_active_ml_run(
          mlrun,
          hostname=host_utils.get_hostname(),
          **resolve_kwargs,
      )
      if response:
        self._update_ml_run_from_response(response)
        logger.info("Synchronized ML run from control plane: %s", mlrun.name)
    except requests.exceptions.RequestException as e_sync:
      logger.warning("Failed to sync ML run from control plane: %s", e_sync)

  def ensure_run_synced(
      self,
      max_attempts: int | None = None,
      initial_delay_sec: float | None = None,
  ) -> None:
    """Ensures that the active ML run ID is synchronized with the control plane.

    Guarded by ``self._lock`` and ``self._run_synced``. If the run is not yet
    synchronized, polls the control plane client to resolve the canonical ID.
    """
    with self._lock:
      if self._run_synced or self._ml_run is None:
        return
      resolve_kwargs: dict[str, Any] = {}
      if max_attempts is not None:
        resolve_kwargs["max_attempts"] = max_attempts
      if initial_delay_sec is not None:
        resolve_kwargs["initial_delay_sec"] = initial_delay_sec
      self._sync_run_from_control_plane(self._ml_run, **resolve_kwargs)

  def _create_ml_run_on_control_plane(self, mlrun: mlrun_types.MLRun) -> None:
    """Helper to call create_ml_run on control plane client."""
    artifacts = None
    if mlrun.gcs_path:
      artifacts = {"gcsPath": mlrun.gcs_path}

    tools = None if mlrun.metric_only_run else [{"xprof": {}}]
    labels = {
        "created_by": "diagon_sdk",
        "create-tool-mode": "regular",
        "diagon_sdk_version": _version.get_version().replace(".", "-"),
        "on_demand_xprof": "enabled" if mlrun.on_demand_xprof else "disabled",
        "sdk_report_system_metrics": (
            "true" if mlrun.log_system_metrics else "false"
        ),
        "metric_only_run": "true" if mlrun.metric_only_run else "false",
        "accelerator_type": self._accelerator_type.value,
        "framework": mlrun.framework.value.lower(),
    }
    if mlrun.serving_engine != mlrun_types.ServingEngine.NONE:
      labels["serving_engine"] = mlrun.serving_engine.value.lower()

    if (
        mlrun.accelerator_orchestrator
        != mlrun_types.AcceleratorOrchestrator.NONE
    ):
      labels["accelerator_orchestrator"] = (
          mlrun.accelerator_orchestrator.value.lower()
      )

    if mlrun.application_framework != mlrun_types.ApplicationFramework.NONE:
      labels["application_framework"] = (
          mlrun.application_framework.value.lower()
      )

    if mlrun.rl_orchestrator != mlrun_types.RlOrchestrator.NONE:
      labels["rl_orchestrator"] = mlrun.rl_orchestrator.value.lower()
    auto_capture_settings = None
    if isinstance(
        mlrun.auto_capture_settings, mlrun_types.AutoCaptureSettings
    ):
      auto_capture_settings = mlrun.auto_capture_settings.to_dict()
    try:
      response = self._control_plane_client.create_ml_run(  # pyrefly: ignore[missing-attribute]
          name=mlrun.name,
          display_name=mlrun.display_name,
          run_phase=str(mlrun.run_phase.value),
          run_group=mlrun.run_group,
          configs=mlrun.configs,
          tools=tools,
          artifacts=artifacts,
          labels=labels,
          orchestrator=mlrun.orchestrator,
          workload_details=mlrun.workload_details,
          workload_targets=mlrun.workload_targets,
          auto_capture_settings=auto_capture_settings,
      )
      logger.info(
          "Successfully created ML run: %s",
          response.get("name") if response else "unknown",
      )
      self._update_ml_run_from_response(response)

    except requests.exceptions.HTTPError as e_create:
      if e_create.response is not None and e_create.response.status_code == 409:
        logger.info(
            "ML run %r already exists. Updating existing run details.",
            mlrun.name,
        )
        # pyrefly: ignore[missing-attribute]
        response = self._control_plane_client.update_ml_run(
            name=mlrun.name,
            display_name=mlrun.display_name,
            tools=tools,
            artifacts=artifacts,
            run_phase=mlrun_types.RunPhase.PHASE_ACTIVE.value,
            labels=labels,
            configs=mlrun.configs,
            workload_targets=mlrun.workload_targets,
            auto_capture_settings=auto_capture_settings,
        )
        self._update_ml_run_from_response(response)
      else:
        logger.error("Failed to create ML run: %s", e_create)
        raise
    except Exception as e_create:
      logger.error("Failed to create ML run: %s", e_create)
      raise

  def _start_report_profiler_session_timer(
      self,
      wait_time_sec: float,
      create_new_session: bool,
      session_id: str,
      start_time: float,
      end_time: Optional[float],
      session_phase: str,
      context_msg: str,
  ) -> None:
    """Starts a timer to retry profiler session creation."""
    if (
        self._ps_creation_start_time is not None
        and time.time() - self._ps_creation_start_time
        > self._PROFILER_SESSION_CREATION_TIMEOUT_SEC
    ):
      raise TimeoutError(
          "Profiler session creation time exceeded wait time of"
          f" {self._PROFILER_SESSION_CREATION_TIMEOUT_SEC} seconds."
      )
    logger.info(
        "Starting profiler session creation timer with wait time: %s",
        wait_time_sec,
    )
    self._timer_ps_creation = threading.Timer(
        wait_time_sec,
        self.create_or_update_profiler_session,
        args=(
            create_new_session,
            session_id,
            start_time,
            end_time,
            session_phase,
            context_msg,
        ),
    )
    self._timer_ps_creation.start()

  def create_or_update_profiler_session(
      self,
      create_new_session: bool,
      session_id: str,
      start_time: float,
      end_time: Optional[float],
      session_phase: str,
      context_msg: str,
  ) -> None:
    """Create profiler session for the ML run.

    Args:
        create_new_session: Whether to create a new session or update an
          existing one.
        session_id: The session ID to use for the profiling session.
        start_time: Requested start time of the profile.
        end_time: Requested end time of the profile.
        session_phase: The phase of the session (e.g., "SUCCEEDED").
        context_msg: Context message for logging (e.g., "on stop").
    """
    with self._lock:
      timer = self._timer_ps_creation
      if timer is not None:
        logger.info("Cancelling profiler session creation timer.")
        timer_args = getattr(timer, "args", ())
        if (
            not create_new_session
            and isinstance(timer_args, tuple)
            and len(timer_args) >= 2
            and timer_args[0] is True
            and timer_args[1] == session_id
        ):
          create_new_session = True
        timer.cancel()
        self._timer_ps_creation = None

      if self._ps_creation_start_time is None:
        self._ps_creation_start_time = time.time()

      if (
          not self._initialized
          or self._ml_run is None
          or self._control_plane_client is None
      ):
        logger.warning(
            "Prerequisites not met for session creation. Retrying after 0.2"
            " seconds."
        )
        self._start_report_profiler_session_timer(
            0.2,
            create_new_session,
            session_id,
            start_time,
            end_time,
            session_phase,
            context_msg,
        )
        return

      client = self._control_plane_client

      try:
        if not self._ml_run.gcs_path:
          logger.error(
              "No GCS path found for ML Run %r, aborting session creation.",
              self._ml_run.name,
          )
          self._ps_creation_start_time = None
          return

        hostname = host_utils.get_hostname()
        if not self._run_synced:
          self.ensure_run_synced(max_attempts=2, initial_delay_sec=0.0)
        if isinstance(
            client,
            self_hosted_diagon_service_client.SelfHostedDiagonServiceClient,
        ):
          profiler_target = hostname
          base_dir = get_profile_base_dir(self._ml_run)
          profile_path = f"{base_dir}/plugins/profile/{session_id}"
        else:
          profiler_target = _find_profiler_target(
              self._ml_run.workload_details, hostname
          )
          if profiler_target is None:
            # Attempt to fetch targets, and if missing, try updating
            # workload_details and fetch again as the backend might populate it.
            for i in range(self._MAX_GET_ML_RUN_ATTEMPTS):
              resp = client.get_ml_run(self._ml_run.name)
              workload_details = _merge_workload_details_from_response(
                  self._ml_run.workload_details,
                  resp.get("workloadDetails") or {},
              )
              self._ml_run.workload_details = workload_details
              profiler_target = _find_profiler_target(
                  workload_details, hostname
              )
              if profiler_target is not None:
                break

              if i == 0:
                logger.info(
                    "No targets found in ML Run workload details, trying to"
                    " update ML Run."
                )
                client.update_ml_run(
                    name=self._ml_run.name,
                    force=True,
                    run_phase=mlrun_types.RunPhase.PHASE_ACTIVE.value,
                    update_mask="workload_details",
                    workload_targets=self._ml_run.workload_targets,
                )
                continue

              if not workload_details.get("targets"):
                logger.error(
                    "No targets found in ML Run workload details even after"
                    " update ML Run, aborting session creation."
                )
                self._ps_creation_start_time = None
                return

          profile_path = self._ml_run.gcs_path + "/" + session_id  # pyrefly: ignore[unsupported-operation]

        if not profiler_target:
          logger.error(
              "No profiler target found for hostname %r, aborting session"
              " creation.",
              hostname,
          )
          self._ps_creation_start_time = None
          return

        report_function = (
            client.create_profiler_session
            if create_new_session
            else client.update_profiler_session
        )
        resp = report_function(
            ml_run_id=self._ml_run.name,
            profiler_session_id=session_id,
            gsc_file_path=profile_path,
            profiler_target=profiler_target,
            start_time=start_time,
            end_time=end_time,
            session_phase=session_phase,
        )
        if resp == {"done": True}:
          logger.info(
              "Programmatic session lifecycle not enabled on server, session"
              " not persisted."
          )
        else:
          logger.info(
              "Successfully reported profiler session to Control Plane %s.",
              context_msg,
          )
        self._ps_creation_start_time = None
      except requests.exceptions.HTTPError as e:
        response = e.response
        if response is not None and response.status_code == 404:
          logger.warning(
              "ML Run or Target not found, retrying profiler session"
              " creation..."
          )
          self._start_report_profiler_session_timer(
              0.5,
              create_new_session,
              session_id,
              start_time,
              end_time,
              session_phase,
              context_msg,
          )
          return

        logger.exception("Failed to create profiler session")
        self._ps_creation_start_time = None
        raise
      except Exception:
        logger.exception("Unexpected error reporting profiler session")
        self._ps_creation_start_time = None
        raise

  def _start_continuous_profiling_timer(
      self,
      wait_time_sec: float,
      sweep_id: str,
      start_time: float,
      session_phase: str,
      device_tracer_level: str,
      xprof_server_port: int,
      status: Optional[Dict[str, Any]],
      stop_local: Optional[Callable[[], None]] = None,
  ) -> None:
    """Starts a timer to retry reporting continuous profiling."""
    if (
        self._cp_start_time is not None
        and time.time() - self._cp_start_time
        > self._CONTINUOUS_PROFILING_START_TIMEOUT_SEC
    ):
      self._give_up_continuous_profiling(stop_local)
      raise TimeoutError(
          "Continuous profiling report time exceeded wait time of"
          f" {self._CONTINUOUS_PROFILING_START_TIMEOUT_SEC} seconds."
      )
    logger.info(
        "Starting continuous profiling report timer with wait time: %s",
        wait_time_sec,
    )
    self._timer_cp_start = threading.Timer(
        wait_time_sec,
        self.start_continuous_profiling,
        args=(
            sweep_id,
            start_time,
            session_phase,
            device_tracer_level,
            xprof_server_port,
            status,
            stop_local,
        ),
    )
    # Pending retries must not keep the process alive after the workload ends.
    self._timer_cp_start.daemon = True
    self._timer_cp_start.start()

  def _give_up_continuous_profiling(
      self, stop_local: Optional[Callable[[], None]]
  ) -> None:
    """Stops tracking the report and, if given, stops local profiling.

    Continuous profiling that the control plane never recorded can't be
    snapshotted or stopped by it, so it is stopped locally (in the background,
    since stopping drains the trace buffers).

    Args:
        stop_local: Stops the local continuous profiling, or None.
    """
    self._cp_start_time = None
    if stop_local is not None:
      threading.Thread(
          target=stop_local,
          name="mldiagnostics-stop-continuous-profiling",
          daemon=True,
      ).start()

  def start_continuous_profiling(
      self,
      sweep_id: str,
      start_time: float,
      session_phase: str,
      device_tracer_level: str,
      xprof_server_port: int,
      status: Optional[Dict[str, Any]] = None,
      stop_local: Optional[Callable[[], None]] = None,
  ) -> None:
    """Reports continuous profiling started on this host for the ML run.

    Args:
        sweep_id: The continuous profiling sweep ID shared by all hosts.
        start_time: When continuous profiling was started.
        session_phase: The result of the local start ("SUCCEEDED", "FAILED").
        device_tracer_level: The `DeviceTracerLevel` name of the profiling.
        xprof_server_port: The port of the local profiler server.
        status: An optional `google.rpc.Status` dict of the local start.
        stop_local: Stops the local continuous profiling if the report can't be
          recorded, or None if it wasn't started.
    """
    with self._lock:
      timer = self._timer_cp_start
      if timer is not None:
        logger.info("Cancelling continuous profiling report timer.")
        timer.cancel()
        self._timer_cp_start = None

      if self._cp_start_time is None:
        self._cp_start_time = time.time()

      if (
          not self._initialized
          or self._ml_run is None
          or self._control_plane_client is None
      ):
        logger.warning(
            "Prerequisites not met for continuous profiling report. Retrying"
            " after 0.2 seconds."
        )
        self._start_continuous_profiling_timer(
            0.2,
            sweep_id,
            start_time,
            session_phase,
            device_tracer_level,
            xprof_server_port,
            status,
            stop_local,
        )
        return

      client = self._control_plane_client
      if isinstance(
          client,
          self_hosted_diagon_service_client.SelfHostedDiagonServiceClient,
      ):
        logger.warning(
            "Continuous profiling is not supported with a self-hosted control"
            " plane; not reporting sweep %r.",
            sweep_id,
        )
        self._give_up_continuous_profiling(stop_local)
        return

      try:
        if not self._ml_run.gcs_path:
          logger.error(
              "No GCS path found for ML Run %r, aborting continuous profiling"
              " report.",
              self._ml_run.name,
          )
          self._give_up_continuous_profiling(stop_local)
          return

        hostname = host_utils.get_hostname()
        if not self._run_synced:
          self.ensure_run_synced(max_attempts=2, initial_delay_sec=0.0)
        profiler_target = _find_profiler_target(
            self._ml_run.workload_details, hostname
        )
        if profiler_target is None:
          # Attempt to fetch targets, and if missing, try updating
          # workload_details and fetch again as the backend might populate it.
          for i in range(self._MAX_GET_ML_RUN_ATTEMPTS):
            resp = client.get_ml_run(self._ml_run.name)
            workload_details = _merge_workload_details_from_response(
                self._ml_run.workload_details,
                resp.get("workloadDetails") or {},
            )
            self._ml_run.workload_details = workload_details
            profiler_target = _find_profiler_target(workload_details, hostname)
            if profiler_target is not None:
              break

            if i == 0:
              logger.info(
                  "No targets found in ML Run workload details, trying to"
                  " update ML Run."
              )
              client.update_ml_run(
                  name=self._ml_run.name,
                  force=True,
                  run_phase=mlrun_types.RunPhase.PHASE_ACTIVE.value,
                  update_mask="workload_details",
                  workload_targets=self._ml_run.workload_targets,
              )
              continue

            if not workload_details.get("targets"):
              logger.error(
                  "No targets found in ML Run workload details even after"
                  " update ML Run, aborting continuous profiling report."
              )
              self._give_up_continuous_profiling(stop_local)
              return
        if profiler_target:
          # The full profiler target resource name, as the UI sends it.
          profiler_target = (
              f"projects/{client.project_id}/locations/{client.location}"
              f"/machineLearningRuns/{self._ml_run.name}/profilerTargets/"
              f"{profiler_target}"
          )

        if not profiler_target:
          logger.error(
              "No profiler target found for hostname %r, aborting continuous"
              " profiling report.",
              hostname,
          )
          self._give_up_continuous_profiling(stop_local)
          return

        client.start_continuous_profiling(
            ml_run_id=self._ml_run.name,
            sweep_id=sweep_id,
            profiler_target=profiler_target,
            start_time=start_time,
            session_phase=session_phase,
            device_tracer_level=device_tracer_level,
            xprof_server_port=xprof_server_port,
            status=status,
        )
        logger.info(
            "Successfully reported continuous profiling sweep %r to Control"
            " Plane.",
            sweep_id,
        )
        self._cp_start_time = None
      except requests.exceptions.HTTPError as e:
        response = e.response
        if response is not None and response.status_code == 409:
          # Another report or mutation of the run is running and one is
          # queued; retry after a jittered delay to spread the hosts.
          delay = random.uniform(0.5, 5.0)
          logger.info(
              "Control Plane is busy with another mutation of the run,"
              " retrying continuous profiling report in %.1f seconds.",
              delay,
          )
          self._start_continuous_profiling_timer(
              delay,
              sweep_id,
              start_time,
              session_phase,
              device_tracer_level,
              xprof_server_port,
              status,
              stop_local,
          )
          return
        if response is not None and response.status_code == 404:
          logger.warning(
              "ML Run or Target not found, retrying continuous profiling"
              " report..."
          )
          self._start_continuous_profiling_timer(
              0.5,
              sweep_id,
              start_time,
              session_phase,
              device_tracer_level,
              xprof_server_port,
              status,
              stop_local,
          )
          return

        logger.exception("Failed to report continuous profiling")
        self._give_up_continuous_profiling(stop_local)
        raise
      except Exception:
        logger.exception("Unexpected error reporting continuous profiling")
        self._give_up_continuous_profiling(stop_local)
        raise

  def has_active_run(self) -> bool:
    """Check if there's an active run.

    Returns:
        True if there's an active run, False otherwise.
    """
    with self._lock:
      return self._initialized and self._ml_run is not None

  def is_run_synced(self) -> bool:
    """Returns whether the run ID is synced with the control plane."""
    with self._lock:
      return self._run_synced

  def is_continuous_profiling_report_pending(self) -> bool:
    """Returns whether a continuous profiling report is still being retried."""
    with self._lock:
      return self._cp_start_time is not None

  def is_initialized(self) -> bool:
    """Check if the manager has been initialized."""
    with self._lock:
      return self._initialized

  @property
  def run(self) -> Optional[mlrun_types.MLRun]:
    """Get the currently active MLRun object."""
    with self._lock:
      logger.debug("current run details: %s", self._ml_run)
      return self._ml_run

  @property
  def run_group(self) -> Optional[str]:
    """Get the current run set."""
    with self._lock:
      ml_run = self._ml_run
      if ml_run is None:
        return None
      return ml_run.run_group

  @property
  def run_id(self) -> Optional[str]:
    """Get the currently active run ID."""
    with self._lock:
      ml_run = self._ml_run
      if ml_run is None:
        return None
      return ml_run.name

  @property
  def location(self) -> Optional[str]:
    """Get the currently active run location."""
    with self._lock:
      ml_run = self._ml_run
      if ml_run is None:
        return None
      return ml_run.location

  @property
  def project_id(self) -> Optional[str]:
    """Get the currently active run project ID."""
    with self._lock:
      if self._ml_run is None:
        return None
      # Try both 'project' and 'project_id' attributes
      return getattr(self._ml_run, "project_id", None) or getattr(
          self._ml_run, "project", None
      )

  @property
  def logging_client(self) -> Optional[logging_client.LoggingClient]:
    """Get the current logging client."""
    with self._lock:
      return self._current_logging_client

  @property
  def metrics_exporters(self) -> list[base_exporter.BaseMetricsExporter]:
    """Get the list of metrics exporters."""
    with self._lock:
      return [self._metrics_exporter] if self._metrics_exporter else []

  @property
  def logs_exporters(self) -> list[base_exporter.BaseLogsExporter]:
    """Get the list of logs exporters."""
    with self._lock:
      return [self._logs_exporter] if self._logs_exporter else []

  @property
  def control_plane_client(
      self,
  ) -> (
      control_plane_client.ControlPlaneClient
      | self_hosted_diagon_service_client.SelfHostedDiagonServiceClient
      | None
  ):
    """Get the current control plane client."""
    with self._lock:
      if self._ml_run and host_utils.is_master_host(
          self._ml_run.framework, self._ml_run.serving_engine
      ):
        return self._control_plane_client
      return None

  @property
  def last_updated_run(self) -> Optional[Dict[str, Any]]:
    """Get the raw dictionary of the last updated run from the control plane."""
    with self._lock:
      if self._control_plane_client is not None:
        return getattr(self._control_plane_client, "last_updated_run", None)
      return None

  def update_auto_capture_settings(
      self,
      auto_capture_settings: (
          mlrun_types.AutoCaptureSettings | Mapping[str, Any] | None
      ),
  ) -> dict[str, Any] | None:
    """Updates auto_capture_settings for the currently active ML run.

    Args:
        auto_capture_settings: The new AutoCaptureSettings (or dict) to apply,
          or None to clear auto_capture_settings on the control plane.

    Returns:
        The updated MLRun dictionary from the control plane, or None if
        skipped on a non-master host/process or when using a self-hosted
        control plane client.

    Raises:
        exceptions.NoActiveRunError: If no active ML run is initialized.
        exceptions.ControlPlaneClientNotInitializedError: If the control plane
          client is not initialized on the master host.
        exceptions.MLRunConfigurationError: If auto_capture_settings is invalid
          or enabled when metric_only_run is True.
    """
    validated_settings = mlrun_types.validate_auto_capture_settings(
        auto_capture_settings
    )
    with self._lock:
      if not self._initialized or self._ml_run is None:
        raise exceptions.NoActiveRunError(
            "No active ML run found. Please initialize an ML run before"
            " updating auto_capture_settings."
        )
      if (
          self._ml_run.metric_only_run
          and validated_settings is not None
          and validated_settings.enabled
      ):
        raise exceptions.MLRunConfigurationError(
            "auto_capture_settings cannot be enabled when"
            " metric_only_run=True. Automatic profile capture requires the"
            " XProf profiling tool."
        )
      if not _should_write_to_control_plane(self._ml_run):
        logger.info(
            "Skipping auto_capture_settings update on control plane"
            " (name=%s): Current host is not the master host.",
            self._ml_run.name,
        )
        self._ml_run.auto_capture_settings = validated_settings
        return None
      if self._control_plane_client is None:
        raise exceptions.ControlPlaneClientNotInitializedError(
            "Control plane client is not initialized on the master host."
        )
      serialized_settings = (
          validated_settings.to_dict()
          if validated_settings is not None
          else None
      )
      if serialized_settings is not None and isinstance(
          auto_capture_settings, Mapping
      ):
        for raw_key, raw_val in auto_capture_settings.items():
          if raw_val is None:
            # pylint: disable=protected-access
            camel_key = mlrun_types._AUTO_CAPTURE_CAMEL_CASE_MAP.get(
                raw_key, raw_key
            )
            # pylint: enable=protected-access
            serialized_settings[camel_key] = None
      response = self._control_plane_client.update_ml_run(
          name=self._ml_run.name,
          auto_capture_settings=serialized_settings,
          update_mask="auto_capture_settings",
      )
      if (
          validated_settings is not None
          and serialized_settings
          and validated_settings.enabled is None
          and self._ml_run.auto_capture_settings is not None
          and self._ml_run.auto_capture_settings.enabled is not None
          and not self._ml_run.auto_capture_settings.enabled
      ):
        validated_settings = dataclasses.replace(
            validated_settings, enabled=False
        )
      self._ml_run.auto_capture_settings = validated_settings
      self._update_ml_run_from_response(response)
      return response

  def clear(self) -> None:
    """Clear the current run state."""
    with self._lock:
      if self._timer_ps_creation is not None:
        logger.info("Cancelling profiler session creation timer during clear.")
        self._timer_ps_creation.cancel()
        self._timer_ps_creation = None
      self._ps_creation_start_time = None
      if self._timer_cp_start is not None:
        self._timer_cp_start.cancel()
        self._timer_cp_start = None
      self._cp_start_time = None
      self._run_synced = False
      self._ml_run = None
      self._resource_attributes = None
      self._current_logging_client = None
      self._control_plane_client = None
      self._initialized = False

  @classmethod
  def get_instance(cls) -> "GlobalRunManager":
    """Get the singleton instance.

    Returns:
        The singleton GlobalRunManager instance.
    """
    return cls()


# Module-level convenience functions
def get_global_run_manager() -> GlobalRunManager:
  """Get the global run manager instance.

  Returns:
      The GlobalRunManager singleton instance.
  """
  return GlobalRunManager.get_instance()


def initialize_with_mlrun(mlrun: mlrun_types.MLRun) -> GlobalRunManager:
  """Initialize the global manager with an MLRun instance.

  Args:
      mlrun: The MLRun instance to register.

  Returns:
      The initialized GlobalRunManager instance.
  """
  manager = get_global_run_manager()
  manager.initialize(mlrun)
  return manager


def register_run(mlrun: mlrun_types.MLRun) -> None:
  """Register an MLRun instance with the global manager.

  Args:
      mlrun: The MLRun instance to register.
  """
  manager = get_global_run_manager()
  manager.initialize(mlrun)


def get_current_run() -> Optional[mlrun_types.MLRun]:
  """Get the current MLRun from the global manager.

  Returns:
      The current MLRun or None if not initialized.
  """
  manager = get_global_run_manager()
  return manager.run


def get_current_run_id() -> Optional[str]:
  """Get the current run ID from the global manager.

  Returns:
      The current run ID or None if not initialized.
  """
  manager = get_global_run_manager()
  return manager.run_id


def get_logging_client() -> Optional[logging_client.LoggingClient]:
  """Get the logging client from the global manager.

  Returns:
      The logging client or None if not initialized.
  """
  manager = get_global_run_manager()
  return manager.logging_client


def get_last_updated_run() -> Optional[Dict[str, Any]]:
  """Get the last updated run dict from the global manager.

  Returns:
      The last updated run dictionary or None if not initialized.
  """
  manager = get_global_run_manager()
  return manager.last_updated_run


def get_profile_base_dir(mlrun: mlrun_types.MLRun) -> str:
  """Returns the base profile directory for an MLRun."""
  base_path = (mlrun.gcs_path or "").rstrip("/")
  if mlrun.control_plane_url and mlrun.cluster_id:
    return f"{base_path}/{mlrun.cluster_id}/{mlrun.name}"
  return f"{base_path}/{mlrun.name}"


def ensure_run_synced(
    max_attempts: int | None = None,
    initial_delay_sec: float | None = None,
) -> None:
  """Ensures that the active ML run ID is synchronized with the control plane."""
  get_global_run_manager().ensure_run_synced(
      max_attempts=max_attempts, initial_delay_sec=initial_delay_sec
  )


def update_auto_capture_settings(
    auto_capture_settings: (
        mlrun_types.AutoCaptureSettings | Mapping[str, Any] | None
    ),
) -> dict[str, Any] | None:
  """Update auto_capture_settings on the active MLRun via the global manager."""
  manager = get_global_run_manager()
  return manager.update_auto_capture_settings(auto_capture_settings)
