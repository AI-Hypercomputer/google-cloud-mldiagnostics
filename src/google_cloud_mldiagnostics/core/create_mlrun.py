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

from collections.abc import Mapping
import datetime
import logging
import threading
from typing import Any

from google_cloud_mldiagnostics.core import global_manager
from google_cloud_mldiagnostics.core import metrics
from google_cloud_mldiagnostics.custom_types import exceptions
from google_cloud_mldiagnostics.custom_types import metric_types
from google_cloud_mldiagnostics.custom_types import mlrun_types
from google_cloud_mldiagnostics.utils import config_utils
from google_cloud_mldiagnostics.utils import gcp
from google_cloud_mldiagnostics.utils import host_utils
from google_cloud_mldiagnostics.utils import metric_utils
from google_cloud_mldiagnostics.utils import orchestrator_utils
from google_cloud_mldiagnostics.utils import run_phase_utils
from google_cloud_mldiagnostics.utils.gpu_utils import gpu_metric

_METRICS_RECORDER_THREAD_LOCK = threading.Lock()
_METRICS_RECORDER_THREAD_STARTED = False

logger = logging.getLogger(__name__)


def _create_metric_collector(
    metric_name: str,
    collect_func: Any,
    framework: mlrun_types.Framework,
    accelerator_type: str | None = None,
) -> tuple[str, Any, dict[str, str]]:
  """Creates a metric collector tuple with standardized labels."""
  labels = {
      "hostname": host_utils.get_hostname(),
      "process_index": str(host_utils.get_process_index(framework)),
      "unit": "%",
  }
  if accelerator_type is not None:
    labels["accelerator_type"] = accelerator_type
  return (metric_name, collect_func, labels)


def initialize_mlrun(
    name: str,
    environment: str,
    on_demand_xprof: bool,
    log_system_metrics: bool = False,
    metric_only_run: bool = False,
    run_group: str | None = None,
    configs: Mapping[str, Any] | None = None,
    gcs_path: str | None = None,
    project: str | None = None,
    region: str | None = None,
    metrics_record_interval_sec: float = 10.0,
    framework: mlrun_types.Framework = mlrun_types.Framework.JAX,
    serving_engine: mlrun_types.ServingEngine = mlrun_types.ServingEngine.NONE,
    run_workload_id: str | None = None,
    metrics_exporter_config: dict[str, Any] | None = None,
    accelerator_orchestrator: mlrun_types.AcceleratorOrchestrator = (
        mlrun_types.AcceleratorOrchestrator.NONE
    ),
    application_framework: mlrun_types.ApplicationFramework = (
        mlrun_types.ApplicationFramework.NONE
    ),
    rl_orchestrator: mlrun_types.RlOrchestrator = (
        mlrun_types.RlOrchestrator.NONE
    ),
    auto_capture_settings: mlrun_types.AutoCaptureSettings | None = None,
    base_url: str | None = None,
    cluster_id: str | None = None,
    ml_run_id: str | None = None,
    workload_id: str | None = None,
    namespace: str | None = None,
    workload_details: Mapping[str, Any] | None = None,
    workload_kind: str | None = None,
) -> mlrun_types.MLRun:
  """Initializes a new ML run.

  Args:
      name: The name of the run.
      environment: The environment to use for the control plane client
        (autopush, staging, prod).
      on_demand_xprof: Whether to start an on-demand xprof profiling server. If
        enabled, the port is set to 9999.
      log_system_metrics: Whether to log system metrics to Cloud Logging. By
        default, system metrics are logged to Cloud Logging.
      metric_only_run: Whether to create a metric-only run. Default is False.
      run_group: The run set this run belongs to.
      configs: Dictionary of configuration parameters.
      gcs_path: GCS path for storing run artifacts.
      project: The Google Cloud project ID.
      region: The Google Cloud region.
      metrics_record_interval_sec: The metrics record interval in seconds.
      framework: The framework used for the run.
      serving_engine: The serving engine used for the run.
      run_workload_id: Optional shared workload identifier for CUSTOM
        Orchestrator workloads.
      metrics_exporter_config: Optional configuration for metrics exporter.
      accelerator_orchestrator: The orchestrator managing the ML run workload.
        Default is NONE, but auto-detected if pathways is used.
      application_framework: The application framework used for the ML run.
        Default is NONE.
      rl_orchestrator: The RL orchestrator used for the ML run. Default is NONE.
      auto_capture_settings: Optional settings for automatic profile capture.
      base_url: Optional URL for the self-hosted Diagon Control Plane.
      cluster_id: Optional cluster identifier for self-hosted runs.
      ml_run_id: Optional deterministic ML run ID for self-hosted runs.
      workload_id: Optional workload identifier for self-hosted runs.
      namespace: Optional Kubernetes namespace for self-hosted runs.
      workload_details: Optional user-injected dictionary of workload details
        (e.g., GKE workload metadata such as id, kind, namespace, cluster).
      workload_kind: Optional workload kind for self-hosted runs, such as a
        Kubernetes controller kind (e.g. `JobSet`) or
        `mlrun_types.SLURM_WORKLOAD_KIND`.

  Returns:
      The initialized ML run object. It may be mutated (e.g., its name
      updated to the canonical run ID) based on the control plane response.
  """
  # Combine default configs with user configs.
  software_configs = config_utils.get_software_config(
      framework, serving_engine, accelerator_orchestrator
  )
  accelerator_orchestrator = mlrun_types.AcceleratorOrchestrator(
      software_configs.get(
          "accelerator_orchestrator", accelerator_orchestrator.value
      )
  )
  hardware_configs = config_utils.get_hardware_config(framework, serving_engine)
  user_configs = configs if configs else {}
  configs = mlrun_types.ConfigDict({
      "softwareConfigs": software_configs,
      "hardwareConfigs": hardware_configs,
      "userConfigs": config_utils.sanitize_config(user_configs),
  })

  self_contained = bool(base_url)

  if not self_contained:
    if region is None and isinstance(workload_details, Mapping):
      cluster_path = workload_details.get("cluster")
      if isinstance(cluster_path, str) and "/" in cluster_path:
        region = gcp.extract_region_from_location(cluster_path)
    if region is None:
      region = gcp.get_instance_region()
    gcp.validate_region(region)
    if project is None:
      project = gcp.get_project_id()
  else:
    region = region or ""
    project = project or ""

  # TODO([INTERNAL]): Add support for checking the repetitive registered ML
  # name in Spanner after control plane client ready.
  # Otherwise, generate new UUID.

  created_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
  run_phase = mlrun_types.RunPhase.PHASE_ACTIVE

  user_workload_details = workload_details
  if self_contained:
    orchestrator = mlrun_types.Orchestrator.NONE
    workload_details = {"id": workload_id}
    if namespace:
      workload_details["namespace"] = namespace
    normalized_kind = mlrun_types.normalize_k8s_workload_kind(workload_kind)
    if normalized_kind:
      workload_details["kind"] = normalized_kind
  else:
    orchestrator = orchestrator_utils.detect_orchestrator()
    if (
        orchestrator == mlrun_types.Orchestrator.CUSTOM
        and user_workload_details
        and host_utils.is_gke_workload_details(user_workload_details)
    ):
      orchestrator = mlrun_types.Orchestrator.GKE
    if user_workload_details is not None:
      if orchestrator != mlrun_types.Orchestrator.GKE:
        raise exceptions.MLRunConfigurationError(
            "workload_details is only supported for GKE workloads and requires"
            " non-empty 'id', 'cluster', and 'namespace' (when not"
            " auto-detected in-cluster), but resolved orchestrator is"
            f" {orchestrator}."
        )
      workload_details = host_utils.get_workload_details(
          orchestrator,
          run_workload_id=run_workload_id,
          workload_details=user_workload_details,
          project=project,
          region=region,
      )
    else:
      workload_details = host_utils.get_workload_details(
          orchestrator, run_workload_id=run_workload_id
      )

  # Generate display name and name for the MLRun.
  display_name = name
  if orchestrator == mlrun_types.Orchestrator.GKE:
    if not workload_details:
      raise ValueError(
          "Detected GKE environment but GKE metadata is missing. This might"
          " be because environment variables 'GKE_DIAGON_IDENTIFIER' or"
          " 'GKE_DIAGON_METADATA' are not set or are incomplete, or"
          " 'workload_details' was not provided. Please"
          " ensure you are running SDK in a GKE environment with the GKE"
          " diagon operator webhook enabled or pass 'workload_details' to"
          " machinelearning_run(). For more details on GKE"
          " configuration, please see"
          " https://github.com/AI-Hypercomputer/google-cloud-mldiagnostics?tab=readme-ov-file#configure-gke-cluster."
      )
    name = host_utils.get_identifier(orchestrator, workload_details)
  elif orchestrator == mlrun_types.Orchestrator.SLURM:
    if not workload_details:
      raise ValueError(
          "Detected Slurm environment but Slurm workload details are missing."
      )
    name = host_utils.get_identifier(orchestrator, workload_details)
  elif orchestrator == mlrun_types.Orchestrator.CUSTOM:
    if not workload_details:
      raise ValueError(
          "Detected CUSTOM environment but CUSTOM workload details are missing."
      )
    name = host_utils.get_identifier(orchestrator, workload_details)
  else:
    name = name + "-" + str(datetime.datetime.now().strftime("%Y%m%d%H%M%S"))

  # sanitize the name and use it as the MLRun name for the control plane.
  sanitized_name = host_utils.sanitize_identifier(name)
  if self_contained:
    sanitized_name = ml_run_id or ""

  workload_targets = host_utils.get_workload_targets(
      orchestrator, workload_details
  )

  ml_run = mlrun_types.MLRun(
      run_group=run_group,  # pyrefly: ignore[bad-argument-type]
      name=sanitized_name,
      configs=configs,
      gcs_path=gcs_path,
      location=region,  # pyrefly: ignore[bad-argument-type]
      project=project,  # pyrefly: ignore[bad-argument-type]
      run_phase=run_phase,
      created_at=created_at,
      workload_details=workload_details,
      workload_targets=workload_targets,
      orchestrator=orchestrator,
      display_name=display_name,
      on_demand_xprof=on_demand_xprof,
      log_system_metrics=log_system_metrics,
      metric_only_run=metric_only_run,
      environment=environment,
      framework=framework,
      serving_engine=serving_engine,
      metrics_exporter_config=metrics_exporter_config,
      accelerator_orchestrator=accelerator_orchestrator,
      application_framework=application_framework,
      rl_orchestrator=rl_orchestrator,
      auto_capture_settings=auto_capture_settings,
      control_plane_url=base_url,
      cluster_id=cluster_id,
      ml_run_id=ml_run_id,
      workload_id=workload_id,
      namespace=namespace,
  )

  logger.debug("Initializing MLRun: %s", ml_run)

  # register the run to global manager.
  manager = global_manager.get_global_run_manager()
  manager.initialize(ml_run)

  logging.info("MLRun '%s' created successfully.", ml_run.display_name)
  if not self_contained:
    ml_diagnostics_url = create_diagnostics_url(
        region, project, ml_run.name  # pyrefly: ignore[bad-argument-type]
    )
    xprof_url = create_xprof_url(ml_diagnostics_url)
    logging.info(
        "ML Diagnostics URL: %s : %s",
        ml_run.display_name,
        ml_diagnostics_url,
    )
    logging.info(
        "Xprof URL: %s : %s",
        ml_run.display_name,
        xprof_url,
    )

    if orchestrator == mlrun_types.Orchestrator.GKE:
      gke_url = create_gke_url(region, project, ml_run.name)  # pyrefly: ignore[bad-argument-type]
      logging.info(
          "GKE detail view URL: %s : %s",
          ml_run.display_name,
          gke_url,
      )

  run_phase_monitor = run_phase_utils.RunPhaseMonitor()
  run_phase_monitor.start()

  global _METRICS_RECORDER_THREAD_STARTED
  if (
      metrics_record_interval_sec > 0
      and not _METRICS_RECORDER_THREAD_STARTED
      and host_utils.is_local_master_process(ml_run.framework)
  ):
    framework = ml_run.framework
    with _METRICS_RECORDER_THREAD_LOCK:
      if not _METRICS_RECORDER_THREAD_STARTED:
        # Avoid starting the metrics recorder thread repeatedly if the run is
        # already initialized.
        metric_collectors = []
        if log_system_metrics:
          logger.debug("System metrics logging is enabled.")
          accelerator_type = config_utils.get_accelerator_type(framework)
          logger.debug("Accelerator type: %s", accelerator_type)
          if accelerator_type == metric_types.AcceleratorType.GPU.value:
            metric_collectors = [
                _create_metric_collector(
                    metric_types.MetricType.GPU_DUTY_CYCLE.value,
                    gpu_metric.get_gpu_duty_cycle,
                    framework,
                    metric_types.AcceleratorType.GPU.value,
                ),
                _create_metric_collector(
                    metric_types.MetricType.GPU_UTILIZATION.value,
                    gpu_metric.get_gpu_utilization,
                    framework,
                    metric_types.AcceleratorType.GPU.value,
                ),
                _create_metric_collector(
                    metric_types.MetricType.GPU_TENSORCORE_UTILIZATION.value,
                    gpu_metric.get_gpu_tensorcore_utilization,
                    framework,
                    metric_types.AcceleratorType.GPU.value,
                ),
                _create_metric_collector(
                    metric_types.MetricType.VRAM_UTILIZATION.value,
                    gpu_metric.get_vram_utilization,
                    framework,
                    metric_types.AcceleratorType.GPU.value,
                ),
                _create_metric_collector(
                    metric_types.MetricType.HOST_CPU_UTILIZATION.value,
                    metric_utils.get_host_cpu_utilization,
                    framework,
                ),
                _create_metric_collector(
                    metric_types.MetricType.HOST_MEMORY_UTILIZATION.value,
                    metric_utils.get_host_memory_utilization,
                    framework,
                ),
            ]
          else:
            metric_collectors = [
                _create_metric_collector(
                    metric_types.MetricType.TPU_DUTY_CYCLE.value,
                    metric_utils.get_tpu_duty_cycle,
                    framework,
                    metric_types.AcceleratorType.TPU.value,
                ),
                _create_metric_collector(
                    metric_types.MetricType.TPU_TENSORCORE_UTILIZATION.value,
                    metric_utils.get_tpu_tensorcore_utilization,
                    framework,
                    metric_types.AcceleratorType.TPU.value,
                ),
                _create_metric_collector(
                    metric_types.MetricType.HBM_UTILIZATION.value,
                    metric_utils.get_hbm_utilization,
                    framework,
                    metric_types.AcceleratorType.TPU.value,
                ),
                _create_metric_collector(
                    metric_types.MetricType.HOST_CPU_UTILIZATION.value,
                    metric_utils.get_host_cpu_utilization,
                    framework,
                ),
                _create_metric_collector(
                    metric_types.MetricType.HOST_MEMORY_UTILIZATION.value,
                    metric_utils.get_host_memory_utilization,
                    framework,
                ),
            ]
        else:
          logging.info("System metrics logging is disabled.")
        default_metrics_recorder = metrics.MetricsRecorderThread(
            metric_collectors=metric_collectors,
            interval_seconds=metrics_record_interval_sec,
        )
        default_metrics_recorder.start()
        _METRICS_RECORDER_THREAD_STARTED = True
        run_phase_monitor.register_cleanup_handler(
            default_metrics_recorder.stop
        )

  logger.info(
      "Check and start xprof server => on_demand_xprof: %s,"
      " metric_only_run: %s",
      on_demand_xprof,
      metric_only_run,
  )
  if on_demand_xprof and not metric_only_run:
    # LINT.IfChange(xprof_port)
    xprof_port = 9999
    # LINT.ThenChange(//depot/google3/cloud/hosted/hypercomputecluster/clh/diagnostics/consumerservice/utils.go:DefaultCapturePort)
    from google_cloud_mldiagnostics.core import xprof  # pylint: disable=g-import-not-at-top

    xprof.start_on_demand_xprof(port=xprof_port)
    run_phase_monitor.register_cleanup_handler(xprof.stop_on_demand_xprof)

  return ml_run


def create_gke_url(region: str, project: str, name: str) -> str:
  """Creates GKE detail view URL."""
  return f"https://console.cloud.google.com/kubernetes/aiml/run/{region}/{name}?project={project}"


def create_diagnostics_url(region: str, project: str, name: str) -> str:
  return f"https://console.cloud.google.com/cluster-director/diagnostics/details/{region}/{name}?project={project}"


def create_xprof_url(ml_diagnostics_url: str) -> str:
  return f"{ml_diagnostics_url}&pageState=(%22nav%22:(%22section%22:%22profiles%22))"
