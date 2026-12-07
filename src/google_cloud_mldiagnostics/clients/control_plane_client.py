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

"""Client for sending requests to Diagon Control Plane."""

import ast
from collections.abc import Mapping
import copy
import datetime
import logging
import pprint
import random
import time
from typing import Any, Dict, List, Optional, Protocol

import google.auth
from google.auth.transport import requests as google_auth_requests
from google_cloud_mldiagnostics.custom_types import mlrun_types
from google_cloud_mldiagnostics.utils import gcp
from google_cloud_mldiagnostics.utils import host_utils
import requests

logger = logging.getLogger(__name__)
_MAX_RETRIES = 3
_UPDATE_ML_RUN_MAX_RETRIES = 5
_RETRY_INITIAL_DELAY_SEC = 1.0
_ERROR_CODE_ALREADY_EXISTS = 6
_CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
_GKE_RESOLVE_MAX_ATTEMPTS = 8
_GKE_RESOLVE_INITIAL_DELAY_SEC = 1.0
_GKE_RESOLVE_BASE_DELAY_SEC = 1.0
_GKE_RESOLVE_MAX_DELAY_SEC = 16.0
_PROTO3_AUTO_CAPTURE_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "captureType": "CAPTURE_TYPE_UNSPECIFIED",
    "defaultProfilerTargets": [],
    "hostTracerLevel": "HOST_TRACER_LEVEL_UNSPECIFIED",
    "deviceTracerLevel": "DEVICE_TRACER_LEVEL_UNSPECIFIED",
    "pythonTracerLevel": "PYTHON_TRACER_LEVEL_UNSPECIFIED",
}


def _jittered_delay(delay: float) -> float:
  """Returns `delay` scaled by a uniform jitter factor in [0.25, 1.0)."""
  return delay * (0.25 + 0.75 * random.random())


def _escape_filter_value(value: Any) -> str:
  """Escapes backslashes and double quotes for AIP-160 filter literals."""
  return str(value).replace("\\", "\\\\").replace('"', '\\"')


def _build_gke_active_run_filter(
    workload_details: Mapping[str, Any] | None,
) -> Optional[str]:
  """Builds a ListMachineLearningRuns filter for an active GKE workload."""
  if not isinstance(workload_details, Mapping):
    return None
  workload_id = workload_details.get("id")
  kind = workload_details.get("kind")
  namespace = workload_details.get("namespace")
  cluster = workload_details.get("cluster")
  if not (workload_id and kind and namespace and cluster):
    return None
  # Note: `workload_details.gke.cluster_name` (added in cl/995815673) is
  # matched client-side in `_list_active_gke_ml_run` until that derived filter
  # field is rolled out across all CLH environments.
  clauses = [
      'run_phase = "ACTIVE"',
      f'workload_details.gke.id = "{_escape_filter_value(workload_id)}"',
      f'workload_details.gke.kind = "{_escape_filter_value(kind)}"',
      f'workload_details.gke.namespace = "{_escape_filter_value(namespace)}"',
  ]
  parent_workload = workload_details.get("parent_workload")
  if parent_workload:
    escaped_parent = _escape_filter_value(parent_workload)
    clauses.append(f'workload_details.gke.parent_workload = "{escaped_parent}"')
  return " AND ".join(clauses)


def _extract_run_id_from_error(err: Exception) -> Optional[str]:
  """Extract the existing run ID from HTTPError.

  This function parses the string representation or HTTP response of an
  HTTPError to find a previously created run ID when a resource already exists
  error (code 6) is returned by the API.

  Args:
    err: The exception raised, typically a requests.exceptions.HTTPError.

  Returns:
    The extracted run ID as a string if found, otherwise None.
  """
  try:
    response = getattr(err, "response", None)
    if response is not None and getattr(response, "status_code", None) == 409:
      resp_json = response.json()
      if isinstance(resp_json, dict):
        err_obj = resp_json.get("error", resp_json)
        if isinstance(err_obj, dict):
          for detail in err_obj.get("details", []):
            if (
                isinstance(detail, dict)
                and detail.get("@type")
                == "type.googleapis.com/google.rpc.ResourceInfo"
            ):
              resource_name = detail.get("resourceName")
              if resource_name:
                return resource_name.strip("/").split("/")[-1]
  except Exception as e:  # pylint: disable=broad-exception-caught
    logger.debug("Failed to extract run ID from HTTP response: %s", e)

  try:
    err_str = str(err)
    if "failed: {" in err_str:
      dict_str = err_str.split("failed: ", 1)[1]
      err_dict = ast.literal_eval(dict_str)
      if err_dict.get("code") == _ERROR_CODE_ALREADY_EXISTS:
        for detail in err_dict.get("details", []):
          if (
              detail.get("@type")
              == "type.googleapis.com/google.rpc.ResourceInfo"
          ):
            resource_name = detail.get("resourceName")
            if resource_name:
              return resource_name.strip("/").split("/")[-1]
  except Exception as e:
    logger.debug("Failed to extract run ID from error string: %s", e)
  return None



class ControlPlaneClientProtocol(Protocol):
  """Protocol defining the interface for control plane clients."""

  def create_ml_run(
      self,
      name: str,
      display_name: str,
      run_phase: Any,
      configs: Any = None,
      tools: Any = None,
      artifacts: Any = None,
      run_group: Any = None,
      labels: Any = None,
      orchestrator: Any = None,
      workload_details: Any = None,
      workload_targets: Any = None,
  ) -> Any:
    ...

  def update_ml_run(
      self,
      name: str,
      force: bool = False,
      run_phase: Any = None,
      *,
      display_name: Any = None,
      tools: Any = None,
      artifacts: Any = None,
      labels: Any = None,
      configs: Any = None,
      workload_targets: Any = None,
      update_mask: str = "*",
  ) -> Any:
    ...

  def resolve_active_ml_run(
      self,
      mlrun: mlrun_types.MLRun | None,
      *,
      hostname: str | None = None,
      max_attempts: int = _GKE_RESOLVE_MAX_ATTEMPTS,
      initial_delay_sec: float = _GKE_RESOLVE_INITIAL_DELAY_SEC,
      base_delay_sec: float = _GKE_RESOLVE_BASE_DELAY_SEC,
      max_delay_sec: float = _GKE_RESOLVE_MAX_DELAY_SEC,
  ) -> dict[str, Any] | None:
    ...

  def create_profiler_session(
      self,
      ml_run_id: str,
      profiler_session_id: str,
      gsc_file_path: str,
      profiler_target: str,
      start_time: float,
      end_time: float | None,
      session_phase: str,
  ) -> Any:
    ...

  def update_profiler_session(
      self,
      ml_run_id: str,
      profiler_session_id: str,
      gsc_file_path: str,
      profiler_target: str,
      start_time: float,
      end_time: float | None,
      session_phase: str,
  ) -> Any:
    ...


class ControlPlaneClient:
  """Client for communicating with the Hypercompute Cluster ML Run service."""

  def __init__(
      self,
      project_id: str,
      environment: str,
      location: str = "us-central1",
  ):
    """Initializes a new ControlPlaneClient.

    Args:
        project_id: Google Cloud project ID
        environment: Environment to use (autopush, staging, prod)
        location: Google Cloud location/region
    """
    gcp.validate_region(location)
    if environment == "prod":
      base_url = "https://hypercomputecluster.googleapis.com/v1alpha"
    else:
      base_url = f"https://{environment}-hypercomputecluster.sandbox.googleapis.com/v1alpha"
    self.project_id = project_id
    self.location = location
    self.base_url = base_url
    self.ml_runs_path = f"{base_url}/projects/{project_id}/locations/{location}/machineLearningRuns"
    self.last_updated_run: Optional[Dict[str, Any]] = None

    # Initialize Google Cloud credentials
    self.credentials, _ = google.auth.default(scopes=[_CLOUD_PLATFORM_SCOPE])

  def _sanitize_ml_run_dict(self, run: Any) -> Any:
    """Sanitizes an ML run dictionary by stripping protobuf Any metadata."""
    if not isinstance(run, dict):
      return run
    sanitized = run.copy()
    sanitized.pop("@type", None)
    return sanitized

  def _is_matching_run(
      self, run: Optional[Dict[str, Any]], target_name: str
  ) -> bool:
    """Checks whether the cached run matches the target run name."""
    if not isinstance(run, dict):
      return False
    if not isinstance(target_name, str):
      return False
    run_name = run.get("name")
    if not isinstance(run_name, str):
      return False
    run_name = run_name.strip().rstrip("/")
    target_name = target_name.strip().rstrip("/")
    if not run_name or not target_name:
      return False
    if run_name == target_name:
      return True
    if "/" in target_name and "/" in run_name:
      return False
    return run_name.split("/")[-1] == target_name.split("/")[-1]

  def _get_access_token(self) -> str:
    """Get Google Cloud access token for authentication."""
    if not self.credentials.valid:
      self.credentials.refresh(google_auth_requests.Request())

    return self.credentials.token

  def _get_headers(self) -> Dict[str, str]:
    """Get HTTP headers with authentication."""
    return {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {self._get_access_token()}",
    }

  def get_operation(self, operation_name: str) -> Dict[str, Any]:
    """Get an existing operation using the Google Cloud API.

    Args:
        operation_name: Name of the operation to retrieve.

    Returns:
        Response from the API as a dictionary.

    Raises:
        requests.exceptions.RequestException: If the HTTP request fails.
    """
    operation_url = f"{self.base_url}/{operation_name}"
    logger.debug("Get Operation request: url=%s", operation_url)
    response = requests.get(
        operation_url,
        headers=self._get_headers(),
    )
    try:
      response.raise_for_status()
    except requests.exceptions.HTTPError:
      logger.error(
          "Get Operation request failed: status_code=%s, content=%s",
          response.status_code,
          response.text,
      )
      raise
    json_response = response.json()
    if logger.isEnabledFor(logging.DEBUG):
      logger.debug("Get Operation response: %s", pprint.pformat(json_response))
    return json_response

  def _wait_for_operation(
      self,
      operation_name: str,
      polling_interval_sec: int = 1,
      timeout_sec: int = 300,
  ) -> Dict[str, Any]:
    """Waits for an operation to complete.

    Args:
        operation_name: The name of the operation to wait for.
        polling_interval_sec: The initial interval in seconds to poll the
          operation.
        timeout_sec: The maximum time in seconds to wait for the operation to
          complete.

    Returns:
        The completed operation.

    Raises:
        requests.exceptions.HTTPError: If the operation fails.
        TimeoutError: If the operation does not complete within the timeout.
    """
    start_time = time.time()
    delay = float(polling_interval_sec)
    while True:
      try:
        operation = self.get_operation(operation_name)
      except requests.exceptions.HTTPError:
        # Re-raise HTTP errors to fail fast.
        raise
      except requests.exceptions.RequestException as e:
        logger.warning(
            "Failed to get operation status for %s: %s", operation_name, e
        )
      else:
        if operation.get("done"):
          if operation.get("error"):
            raise requests.exceptions.HTTPError(
                f"Operation {operation_name} failed: {operation['error']}"
            )
          return operation

      if time.time() - start_time >= timeout_sec:
        raise TimeoutError(
            f"Timed out waiting for operation {operation_name} to complete."
        )

      # Operation not done or request failed, sleep with backoff
      time.sleep(delay * (0.5 + random.random() * 0.5))
      delay = min(delay * 2, 60.0)

  def create_ml_run(
      self,
      name: str,
      display_name: str,
      run_phase: str,
      configs: Optional[Dict[str, Any]] = None,
      tools: Optional[List[Dict[str, Any]]] = None,
      artifacts: Optional[Dict[str, str]] = None,
      run_group: Optional[str] = None,
      labels: Optional[Dict[str, str]] = None,
      orchestrator: Optional[str] = None,
      workload_details: Optional[Dict[str, Any]] = None,
      workload_targets: Optional[List[Dict[str, Any]]] = None,
      auto_capture_settings: Mapping[str, Any] | None = None,
  ) -> Dict[str, Any]:
    """Create a new ML run using the Google Cloud API.

    Args:
        name: Name of the run
        display_name: Display name for the run
        run_phase: Phase of the run (ACTIVE, COMPLETE, FAILED)
        configs: Configuration settings (softwareConfigs, hardwareConfigs)
        tools: List of tools to enable (e.g., XProf, NSys)
        artifacts: Artifacts configuration (e.g., gcsPath)
        run_group: Run group grouping identifier
        labels: Custom labels for the run
        orchestrator: Orchestrator the workload is running on (e.g., CUSTOM,
          GKE)
        workload_details: Details about the workload
        workload_targets: Targets for the workload
        auto_capture_settings: Automatic profile capture settings

    Returns:
        Response from the API as a dictionary

    Raises:
        requests.exceptions.RequestException: If the HTTP request fails
    """
    payload: dict[str, Any] = {"displayName": display_name, "name": name}

    if configs:
      payload["configs"] = configs

    if artifacts:
      payload["artifacts"] = artifacts

    if run_group:
      payload["runSet"] = run_group

    if labels:
      payload["labels"] = labels

    if run_phase:
      payload["runPhase"] = run_phase

    if tools:
      payload["tools"] = tools

    if auto_capture_settings:
      payload["autoCaptureSettings"] = dict(auto_capture_settings)

    if orchestrator:
      payload["orchestrator"] = orchestrator
      if orchestrator == mlrun_types.Orchestrator.GKE and workload_details:
        gke_workload_details = {
            "id": workload_details["id"],
            "kind": workload_details["kind"],
            "cluster": workload_details["cluster"],
            "namespace": workload_details["namespace"],
        }
        if workload_details.get("parent_workload"):
          gke_workload_details["parentWorkload"] = workload_details[
              "parent_workload"
          ]
        if workload_details.get("labels"):
          gke_workload_details["labels"] = workload_details["labels"]
        creation_timestamp = workload_details.get("creation-timestamp")
        if creation_timestamp:
          gke_workload_details["createTime"] = creation_timestamp
        payload["workloadDetails"] = {"gke": gke_workload_details}  # pyrefly: ignore[bad-assignment]
      elif orchestrator == mlrun_types.Orchestrator.CUSTOM and workload_details:
        custom_workload_details = {
            "id": workload_details["id"],
            "display_name": workload_details["display_name"],
            "create_time": workload_details["create_time"],
        }
        payload["workloadDetails"] = {"custom": custom_workload_details}  # pyrefly: ignore[bad-assignment]
      elif orchestrator == mlrun_types.Orchestrator.SLURM and workload_details:
        slurm_workload_details = {
            "jobId": workload_details.get("job_id"),
            "cluster": workload_details.get("cluster"),
            "displayName": workload_details.get("display_name"),
            "submitTime": workload_details.get("submit_time"),
        }
        payload["workloadDetails"] = {"slurm": slurm_workload_details}  # pyrefly: ignore[bad-assignment]

    if workload_targets:
      if not payload.get("workloadDetails", None):
        payload["workloadDetails"] = {}  # pyrefly: ignore[bad-assignment]

      payload["workloadDetails"]["targets"] = workload_targets  # pyrefly: ignore[unsupported-operation]

    # Sanitize the name for machineLearningRunId
    sanitized_name = host_utils.sanitize_identifier(name)
    params = {"machine_learning_run_id": sanitized_name}

    logger.debug(
        "Create ML Run request: url=%s, params=%s, json=%s",
        self.ml_runs_path,
        params,
        payload,
    )
    response = requests.post(
        self.ml_runs_path,
        headers=self._get_headers(),
        params=params,
        json=payload,
    )

    post_failed = False
    try:
      post_failed = True
      response.raise_for_status()
      post_failed = False

      json_response = response.json()
      if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "Create ML Run response: %s", pprint.pformat(json_response)
        )

      operation = (
          self._wait_for_operation(json_response["name"])
          if not json_response.get("done")
          else json_response
      )

      if logger.isEnabledFor(logging.INFO):
        logger.info("Create ML Run operation: %s", pprint.pformat(operation))

      if operation.get("error"):
        raise requests.exceptions.HTTPError(
            f"Operation {operation['name']!r} failed: {operation['error']!r}"
        )
    except requests.exceptions.HTTPError as err_http:
      existing_run_id = _extract_run_id_from_error(err_http)
      if existing_run_id:
        return self._recover_existing_ml_run(
            existing_run_id,
            display_name=display_name,
            run_phase=run_phase,
            run_group=run_group,
            tools=tools,
            artifacts=artifacts,
            labels=labels,
            configs=configs,
            orchestrator=orchestrator,
            workload_targets=workload_targets,
            auto_capture_settings=auto_capture_settings,
        )
      if post_failed:
        logger.error(
            "Create ML Run request failed: status_code=%s, content=%s",
            response.status_code,
            response.text,
        )
      raise

    if operation.get("response"):
      result = operation["response"]
    else:
      # If no response field, fetch mlrun using target in metadata
      metadata = operation.get("metadata", {})
      target = metadata.get("target")
      if not target:
        raise ValueError(
            "Could not find target in operation metadata for operation"
            f" {operation.get('name')}"
        )
      mlrun_name = target.split("/")[-1]
      result = self.get_ml_run(mlrun_name)
    sanitized_result = self._sanitize_ml_run_dict(result)
    self.last_updated_run = sanitized_result
    return sanitized_result

  def create_profiler_session(
      self,
      ml_run_id: str,
      profiler_session_id: str,
      gsc_file_path: str,
      profiler_target: str,
      start_time: float,
      end_time: Optional[float],
      session_phase: str,
  ) -> Dict[str, Any]:
    """Create a ProfilerSession resource.

    Args:
        ml_run_id: The ID of the ML run.
        profiler_session_id: The ID for the profiler session.
        gsc_file_path: The GCS path for storing profiler session data.
        profiler_target: The profiler target resource name.
        start_time: Start time of the profiler session.
        end_time: End time of the profiler session.
        session_phase: The phase of the session (e.g., "SUCCEEDED").

    Returns:
        The response JSON dictionary.

    Raises:
        requests.exceptions.RequestException: If the HTTP request fails.
    """
    parent = f"projects/{self.project_id}/locations/{self.location}/machineLearningRuns/{ml_run_id}"
    url = f"{self.base_url}/{parent}/profilerSessions"

    if end_time is not None:
      duration_sec = end_time - start_time
      duration_str = f"{max(0.001, duration_sec):.3f}s"
      end_time_str = datetime.datetime.fromtimestamp(
          end_time, datetime.timezone.utc
      ).strftime("%Y-%m-%dT%H:%M:%SZ")
    else:
      duration_str = "0.001s"
      end_time_str = "0001-01-01T00:00:00Z"

    start_time_str = datetime.datetime.fromtimestamp(
        start_time, datetime.timezone.utc
    ).strftime("%Y-%m-%dT%H:%M:%SZ")

    target_session = {
        "startTime": start_time_str,
        "sessionPhase": session_phase,
    }
    if end_time_str:
      target_session["endTime"] = end_time_str

    payload = {
        "profilerTargets": [profiler_target],
        "targetSessions": {
            profiler_target: target_session,
        },
        "storageFolderUri": gsc_file_path,
        "dashboardUri": "",
        "duration": duration_str,
        "kind": "KIND_PROGRAMMATIC",
        "hostTracerLevel": "HOST_TRACER_LEVEL_INFO",
        "deviceTracerLevel": "DEVICE_TRACER_LEVEL_ENABLED",
        "pythonTracerLevel": "PYTHON_TRACER_LEVEL_DISABLED",
    }

    params = {"profiler_session_id": profiler_session_id}

    if logger.isEnabledFor(logging.DEBUG):
      logger.debug(
          "Create Profiler Session request: url=%s, params=%s, json=%s",
          url,
          pprint.pformat(params),
          pprint.pformat(payload),
      )

    with requests.post(
        url,
        headers=self._get_headers(),
        params=params,
        json=payload,
    ) as response:
      try:
        response.raise_for_status()
      except requests.exceptions.HTTPError:
        if response.status_code == 409:
          err_dict = ast.literal_eval(response.text)
          logger.info("error dict: %s", err_dict)
          for detail in err_dict.get("error", {}).get("details", []):
            if (
                detail.get("@type", "")
                == "type.googleapis.com/google.rpc.ResourceInfo"
            ):
              resource_name = detail.get("resourceName", None)
              if resource_name:
                existing_session_id = resource_name.split("/")[-1]
                logger.info(
                    "Profiler session '%s' already exists, updating it.",
                    profiler_session_id,
                )
                return self.update_profiler_session(
                    ml_run_id=ml_run_id,
                    profiler_session_id=existing_session_id,
                    gsc_file_path=gsc_file_path,
                    profiler_target=profiler_target,
                    start_time=start_time,
                    end_time=end_time,
                    session_phase=session_phase,
                )

        logger.exception(
            "Create Profiler Session request failed: status_code=%s,"
            " content=%s",
            response.status_code,
            response.text,
        )
        raise

      json_response = response.json()

    logger.debug(
        "Create Profiler Session response: %s", pprint.pformat(json_response)
    )

    if not json_response.get("done"):
      operation = self._wait_for_operation(json_response["name"])
    else:
      operation = json_response

    return operation

  def start_continuous_profiling(
      self,
      ml_run_id: str,
      sweep_id: str,
      profiler_target: str,
      start_time: float,
      session_phase: str,
      device_tracer_level: str,
      xprof_server_port: int,
      status: Optional[Mapping[str, Any]] = None,
  ) -> Dict[str, Any]:
    """Reports continuous profiling started on a target by the SDK.

    Args:
        ml_run_id: The ID of the ML run.
        sweep_id: The continuous profiling sweep ID shared by all hosts.
        profiler_target: The profiler target resource name.
        start_time: Start time of the continuous profiling.
        session_phase: The result of the local start ("SUCCEEDED", "FAILED").
        device_tracer_level: The `DeviceTracerLevel` name of the profiling.
        xprof_server_port: The port of the local profiler server.
        status: An optional `google.rpc.Status` dict of the local start.

    Returns:
        The response JSON dictionary.

    Raises:
        requests.exceptions.RequestException: If the HTTP request fails.
    """
    parent = f"projects/{self.project_id}/locations/{self.location}/machineLearningRuns/{ml_run_id}"
    url = f"{self.base_url}/{parent}:startContinuousProfiling"

    target_session: Dict[str, Any] = dict(
        self.build_target_session(start_time, None, session_phase)
    )
    if status is not None:
      target_session["status"] = dict(status)

    payload = {
        "profilerTargets": [profiler_target],
        "targetSessions": {
            profiler_target: target_session,
        },
        "kind": "KIND_PROGRAMMATIC",
        "sweepId": sweep_id,
        "deviceTracerLevel": device_tracer_level,
        "xprofServerPort": xprof_server_port,
    }

    if logger.isEnabledFor(logging.DEBUG):
      logger.debug(
          "Start Continuous Profiling request: url=%s, json=%s",
          url,
          pprint.pformat(payload),
      )

    with requests.post(
        url,
        headers=self._get_headers(),
        json=payload,
    ) as response:
      try:
        response.raise_for_status()
      except requests.exceptions.HTTPError:
        # HTTP 409 means the run is busy with another mutation; the caller
        # retries it, so don't log it as an error.
        log = logger.info if response.status_code == 409 else logger.exception
        log(
            "Start Continuous Profiling request failed: status_code=%s,"
            " content=%s",
            response.status_code,
            response.text,
        )
        raise

      json_response = response.json()

    logger.debug(
        "Start Continuous Profiling response: %s", pprint.pformat(json_response)
    )

    if not json_response.get("done"):
      operation = self._wait_for_operation(json_response["name"])
    else:
      operation = json_response

    if operation.get("error"):
      raise requests.exceptions.HTTPError(
          f"Operation {operation.get('name')!r} failed: {operation['error']!r}"
      )
    return operation

  @staticmethod
  def build_target_session(
      start_time: float,
      end_time: Optional[float],
      session_phase: str,
  ) -> Dict[str, str]:
    """Builds a single `targetSessions` map entry for a ProfilerSession.

    Args:
        start_time: Start time of the target capture (POSIX seconds).
        end_time: End time of the target capture (POSIX seconds), or None if
          still running.
        session_phase: The phase of the target session (e.g. "ACTIVE",
          "SUCCEEDED", "FAILED").

    Returns:
        A dict with RFC 3339 `startTime`/`endTime` and `sessionPhase`.
    """
    start_time_str = datetime.datetime.fromtimestamp(
        start_time, datetime.timezone.utc
    ).strftime("%Y-%m-%dT%H:%M:%SZ")
    if end_time is not None:
      end_time_str = datetime.datetime.fromtimestamp(
          end_time, datetime.timezone.utc
      ).strftime("%Y-%m-%dT%H:%M:%SZ")
    else:
      end_time_str = "0001-01-01T00:00:00Z"
    return {
        "startTime": start_time_str,
        "sessionPhase": session_phase,
        "endTime": end_time_str,
    }

  def update_profiler_session(
      self,
      ml_run_id: str,
      profiler_session_id: str,
      gsc_file_path: str,
      profiler_target: Optional[str] = None,
      start_time: Optional[float] = None,
      end_time: Optional[float] = None,
      session_phase: Optional[str] = None,
      *,
      target_sessions: Optional[Dict[str, Dict[str, str]]] = None,
      kind: str = "KIND_PROGRAMMATIC",
  ) -> Dict[str, Any]:
    """Update an existing ProfilerSession resource.

    Reports the completion state of one or more profiler targets for an
    existing session via `PATCH ...?update_mask=target_sessions`. The control
    plane aggregates the target phases into the session state (and, on
    SUCCEEDED, triggers proactive XProf cache generation), so this is the
    single completion signal for programmatic and on-demand captures alike.

    Either pass a single target (`profiler_target`, `start_time`, `end_time`,
    `session_phase`) - the programmatic SDK path - or pass a prebuilt
    multi-target `target_sessions` map (see `build_target_session`), which is
    what the on-demand `collect_profile` command uses to report every captured
    host in one call.

    Args:
        ml_run_id: The ID of the ML run.
        profiler_session_id: The ID of the existing profiler session.
        gsc_file_path: The GCS path for the profiler session data.
        profiler_target: The profiler target resource name (single-target mode).
        start_time: Start time of the capture (single-target mode).
        end_time: End time of the capture, or None (single-target mode).
        session_phase: The phase of the target session (single-target mode).
        target_sessions: Map of profiler target name to target session dict
          (multi-target mode). Mutually exclusive with `profiler_target`.
        kind: The ProfilerSession kind to send in the body (e.g.
          "KIND_PROGRAMMATIC", "KIND_ON_DEMAND"). The control plane ignores it
          for partial updates but it keeps the request self-describing.

    Returns:
        The completed operation as a dictionary.

    Raises:
        ValueError: If neither or both of `profiler_target` and
          `target_sessions` are provided.
        requests.exceptions.HTTPError: If the request fails with a non-409
          error.
        RuntimeError: If the request keeps failing with 409 after retries.
    """
    if (profiler_target is None) == (target_sessions is None):
      raise ValueError(
          "Exactly one of profiler_target or target_sessions must be provided."
      )
    parent = f"projects/{self.project_id}/locations/{self.location}/machineLearningRuns/{ml_run_id}"
    url = f"{self.base_url}/{parent}/profilerSessions/{profiler_session_id}"

    if target_sessions is None:
      if not profiler_target or start_time is None or session_phase is None:
        raise ValueError(
            "profiler_target, start_time and session_phase are required in"
            " single-target mode."
        )
      target_sessions = {
          profiler_target: self.build_target_session(
              start_time, end_time, session_phase
          )
      }
      if end_time is not None:
        duration_str = f"{max(0.001, end_time - start_time):.3f}s"
      else:
        duration_str = "0.001s"
    else:
      if not target_sessions:
        raise ValueError("target_sessions must not be empty.")
      duration_str = "0.001s"

    payload = {
        "profilerTargets": list(target_sessions.keys()),
        "targetSessions": target_sessions,
        "storageFolderUri": gsc_file_path,
        "dashboardUri": "",
        "duration": duration_str,
        "kind": kind,
        "hostTracerLevel": "HOST_TRACER_LEVEL_INFO",
        "deviceTracerLevel": "DEVICE_TRACER_LEVEL_ENABLED",
        "pythonTracerLevel": "PYTHON_TRACER_LEVEL_DISABLED",
    }
    params = {"update_mask": "target_sessions"}
    logger.debug(
        "Update Profiler Session request: url=%s, params=%s, json=%s",
        url,
        pprint.pformat(params),
        pprint.pformat(payload),
    )
    retry_count = 0
    while retry_count < _MAX_RETRIES:
      retry_count += 1
      with requests.patch(
          url,
          headers=self._get_headers(),
          params=params,
          json=payload,
      ) as response:
        try:
          response.raise_for_status()
        except requests.exceptions.HTTPError:
          logger.error(
              "Try %s: Update Profiler Session request failed: status_code=%s,"
              " content=%s",
              retry_count,
              response.status_code,
              response.text,
          )
          # This is possible when multiple host try to update the session
          # when its getting created.
          if response.status_code == 409:
            time.sleep(0.5)
            continue

          raise
        json_response = response.json()

      logger.debug(
          "Update Profiler Session response: %s",
          pprint.pformat(json_response),
      )
      if not json_response.get("done"):
        operation = self._wait_for_operation(json_response["name"])
      else:
        operation = json_response

      return operation

    raise RuntimeError(
        f"update_profiler_session failed to return a response and max retries"
        f" %s reached",
        _MAX_RETRIES,
    )

  def get_profiler_session(
      self, ml_run_id: str, profiler_session_id: str
  ) -> Dict[str, Any]:
    """Gets an existing ProfilerSession resource.

    Args:
        ml_run_id: The ID of the ML run that owns the session.
        profiler_session_id: The ID of the profiler session.

    Returns:
        The ProfilerSession resource as a dictionary.

    Raises:
        requests.exceptions.HTTPError: If the request fails (e.g. 404 when the
          session does not exist).
    """
    url = f"{self.ml_runs_path}/{ml_run_id}/profilerSessions/{profiler_session_id}"
    logger.debug("Get Profiler Session request: url=%s", url)
    response = requests.get(url, headers=self._get_headers())
    try:
      response.raise_for_status()
    except requests.exceptions.HTTPError:
      logger.error(
          "Get Profiler Session request failed: status_code=%s, content=%s",
          response.status_code,
          response.text,
      )
      raise
    json_response = response.json()
    if logger.isEnabledFor(logging.DEBUG):
      logger.debug(
          "Get Profiler Session response: %s", pprint.pformat(json_response)
      )
    return json_response

  def get_ml_run(self, name: str) -> Dict[str, Any]:
    """Get an existing ML run using the Google Cloud API.

    Args:
        name: Name of the run to retrieve.

    Returns:
        Response from the API as a dictionary.

    Raises:
        requests.exceptions.RequestException: If the HTTP request fails.
    """
    run_url = f"{self.ml_runs_path}/{name}"
    logger.debug("Get ML Run request: url=%s", run_url)
    response = requests.get(
        run_url,
        headers=self._get_headers(),
    )

    try:
      response.raise_for_status()
    except requests.exceptions.HTTPError:
      if response.status_code == 404:
        logger.warning("ML run '%s' not found.", name)
      else:
        logger.error(
            "Get ML Run request failed: status_code=%s, content=%s",
            response.status_code,
            response.text,
        )
      raise
    json_response = response.json()
    if logger.isEnabledFor(logging.DEBUG):
      logger.debug("Get ML Run response: %s", pprint.pformat(json_response))
    sanitized_response = self._sanitize_ml_run_dict(json_response)
    self.last_updated_run = sanitized_response
    return sanitized_response

  def _has_matching_gke_target(
      self, run: Mapping[str, Any], hostname: Optional[str]
  ) -> bool:
    """Returns True if `run` has populated targets matching `hostname`."""
    workload_details = run.get("workloadDetails")
    if not isinstance(workload_details, Mapping):
      return False
    targets = workload_details.get("targets")
    if not targets:
      return False
    if not hostname:
      return True
    return (
        host_utils.find_profiler_target(workload_details, hostname) is not None
    )

  def resolve_active_gke_ml_run(
      self,
      workload_details: Mapping[str, Any] | None,
      *,
      hostname: Optional[str] = None,
      max_attempts: int = _GKE_RESOLVE_MAX_ATTEMPTS,
      initial_delay_sec: float = _GKE_RESOLVE_INITIAL_DELAY_SEC,
      base_delay_sec: float = _GKE_RESOLVE_BASE_DELAY_SEC,
      max_delay_sec: float = _GKE_RESOLVE_MAX_DELAY_SEC,
  ) -> Optional[Dict[str, Any]]:
    """Resolves an active GKE ML run using read-only queries with backoff.

    Polls ListMachineLearningRuns and GetMachineLearningRun with exponential
    backoff and random jitter so worker processes synchronize the canonical
    run ID and enriched targets without mutating control plane state.

    Args:
        workload_details: GKE workload details dictionary, or None.
        hostname: Optional local pod/instance hostname used to verify that the
          resolved run's targets belong to the current workload incarnation.
        max_attempts: Maximum number of polling attempts.
        initial_delay_sec: Initial jittered delay before the first poll attempt.
        base_delay_sec: Base backoff delay in seconds between attempts.
        max_delay_sec: Maximum backoff delay in seconds between attempts.

    Returns:
        The resolved ML run dictionary if found, or None if not found or if
        required workload filter fields are missing.
    """
    filter_str = _build_gke_active_run_filter(workload_details)
    if not filter_str or not isinstance(workload_details, Mapping):
      return None
    cluster_name = str(workload_details.get("cluster", "")).split("/")[-1]

    if initial_delay_sec > 0:
      time.sleep(_jittered_delay(initial_delay_sec))

    delay = base_delay_sec
    resolved_run: Optional[Dict[str, Any]] = None
    resolved_run_id: Optional[str] = None

    for attempt in range(max_attempts):
      candidate: Optional[Dict[str, Any]] = None
      try:
        candidate = self._list_active_gke_ml_run(filter_str, cluster_name)
      except requests.exceptions.RequestException as e:
        logger.warning(
            "Transient error listing active GKE ML run (attempt %d/%d): %s",
            attempt + 1,
            max_attempts,
            e,
        )

      if candidate is not None:
        resolved_run = candidate
        run_name = candidate.get("name", "")
        resolved_run_id = (
            run_name.strip("/").split("/")[-1]
            if isinstance(run_name, str) and run_name.strip()
            else None
        )
        if self._has_matching_gke_target(resolved_run, hostname):
          return resolved_run
        if resolved_run_id:
          try:
            resolved_run = self.get_ml_run(resolved_run_id)
            if self._has_matching_gke_target(resolved_run, hostname):
              return resolved_run
          except requests.exceptions.RequestException as e:
            logger.warning(
                "Transient error fetching GKE ML run %r (attempt %d/%d): %s",
                resolved_run_id,
                attempt + 1,
                max_attempts,
                e,
            )

      if attempt < max_attempts - 1:
        time.sleep(_jittered_delay(delay))
        delay = min(delay * 2, max_delay_sec)

    if resolved_run is not None:
      targets = resolved_run.get("workloadDetails", {}).get("targets")
      if targets and hostname:
        logger.warning(
            "Active GKE ML run %r targets did not match local hostname %r"
            " after %s attempts; ignoring stale run.",
            resolved_run_id,
            hostname,
            max_attempts,
        )
        return None
      logger.warning(
          "GKE workload targets for ML run %r are not yet populated; targets"
          " will be refreshed lazily when creating a profiler session.",
          resolved_run_id,
      )
      return resolved_run

    logger.warning(
        "Could not resolve active GKE ML run from control plane after %s"
        " attempts; proceeding with local run ID.",
        max_attempts,
    )
    return None

  def resolve_active_ml_run(
      self,
      mlrun: mlrun_types.MLRun | None,
      *,
      hostname: str | None = None,
      max_attempts: int = _GKE_RESOLVE_MAX_ATTEMPTS,
      initial_delay_sec: float = _GKE_RESOLVE_INITIAL_DELAY_SEC,
      base_delay_sec: float = _GKE_RESOLVE_BASE_DELAY_SEC,
      max_delay_sec: float = _GKE_RESOLVE_MAX_DELAY_SEC,
  ) -> dict[str, Any] | None:
    """Resolves an active ML run from the control plane using read-only queries.

    Polymorphic entrypoint matching SelfHostedDiagonServiceClient.

    Args:
        mlrun: The active MLRun instance.
        hostname: Optional local pod/instance hostname.
        max_attempts: Maximum number of polling attempts.
        initial_delay_sec: Initial jittered delay before the first poll attempt.
        base_delay_sec: Base backoff delay in seconds between attempts.
        max_delay_sec: Maximum backoff delay in seconds between attempts.

    Returns:
        The resolved ML run dictionary if found, or None if the run is non-GKE,
        workload details are missing or invalid, creation-timestamp is already
        populated, or no active run matches within the retry budget.
    """
    if mlrun is None:
      return None
    workload_details = mlrun.workload_details
    if not isinstance(workload_details, Mapping):
      return None
    orchestrator = mlrun.orchestrator
    is_gke = orchestrator == mlrun_types.Orchestrator.GKE or (
        orchestrator is None
        and host_utils.is_gke_workload_details(workload_details)
    )
    if is_gke:
      # If creation-timestamp is already populated, the deterministic run name
      # is identical across all hosts and does not require resolution.
      if workload_details.get("creation-timestamp"):
        return None
      return self.resolve_active_gke_ml_run(
          workload_details,
          hostname=hostname,
          max_attempts=max_attempts,
          initial_delay_sec=initial_delay_sec,
          base_delay_sec=base_delay_sec,
          max_delay_sec=max_delay_sec,
      )
    return None

  def _list_active_gke_ml_run(
      self, filter_str: str, cluster_name: str
  ) -> Optional[Dict[str, Any]]:
    """Queries ListMachineLearningRuns for the most recent active GKE run."""
    params = {
        "filter": filter_str,
        "order_by": "create_time desc",
        "page_size": 5,
    }
    logger.debug(
        "List ML Runs request: url=%s, params=%s", self.ml_runs_path, params
    )
    response = requests.get(
        self.ml_runs_path,
        headers=self._get_headers(),
        params=params,
    )
    response.raise_for_status()
    json_response = response.json()
    runs = (
        json_response.get("machineLearningRuns")
        if isinstance(json_response, dict)
        else None
    )
    if isinstance(runs, list):
      for run in runs:
        if not isinstance(run, dict):
          continue
        gke_cluster = (
            (run.get("workloadDetails") or {}).get("gke", {}).get("cluster", "")
        )
        if (
            cluster_name
            and gke_cluster
            and str(gke_cluster).split("/")[-1] != cluster_name
        ):
          continue
        sanitized = self._sanitize_ml_run_dict(run)
        self.last_updated_run = sanitized
        return sanitized
    return None

  def _recover_existing_ml_run(
      self,
      existing_run_id: str,
      *,
      display_name: str,
      run_phase: str,
      run_group: str | None = None,
      tools: list[dict[str, Any]] | None = None,
      artifacts: dict[str, str] | None = None,
      labels: dict[str, str] | None = None,
      configs: dict[str, Any] | None = None,
      orchestrator: str | None = None,
      workload_targets: list[dict[str, Any]] | None = None,
      auto_capture_settings: Mapping[str, Any] | None = None,
  ) -> dict[str, Any]:
    """Recovers an existing ML run on ALREADY_EXISTS conflict."""
    logger.info("ML run already exists. Recovering run ID %r.", existing_run_id)
    update_mask = (
        "*,workload_details"
        if orchestrator == mlrun_types.Orchestrator.GKE
        else "*"
    )
    try:
      return self.update_ml_run(
          name=existing_run_id,
          display_name=display_name,
          run_group=run_group,
          tools=tools,
          artifacts=artifacts,
          run_phase=run_phase,
          labels=labels,
          configs=configs,
          workload_targets=workload_targets,
          auto_capture_settings=auto_capture_settings,
          update_mask=update_mask,
      )
    except requests.exceptions.RequestException as e:
      if orchestrator == mlrun_types.Orchestrator.GKE:
        logger.warning(
            "Failed to update recovered GKE ML run %r (falling back to"
            " get_ml_run): %s",
            existing_run_id,
            e,
        )
        return self.get_ml_run(existing_run_id)
      raise

  def update_ml_run(
      self,
      name: str,
      force: bool = False,
      run_phase: Optional[str] = None,
      *,
      display_name: Optional[str] = None,
      run_group: Optional[str] = None,
      tools: Optional[List[Dict[str, Any]]] = None,
      artifacts: Optional[Dict[str, str]] = None,
      labels: Optional[Dict[str, str]] = None,
      configs: Optional[Dict[str, Any]] = None,
      workload_targets: Optional[List[Dict[str, Any]]] = None,
      auto_capture_settings: Mapping[str, Any] | None = None,
      update_mask: str = "*",
  ) -> Dict[str, Any]:
    """Update an existing ML run.

    This method updates the ML run by sending the full resource to the Google
    Cloud API. It retries on HTTP errors.

    Args:
        name: Name of the run to update
        force: If True, forces an update even if no fields have changed.
        run_phase: Phase of the run (ACTIVE, COMPLETE, FAILED)
        display_name: Optional new display name for the run
        run_group: Optional run group / runSet identifier for the run
        tools: Optional new list of tools to enable (e.g., XProf, NSys)
        artifacts: Optional new artifacts configuration (e.g., gcsPath)
        labels: Optional new dictionary of labels to merge
        configs: Optional new dictionary of configs to merge
        workload_targets: Optional new list of workload targets
        auto_capture_settings: Optional new dictionary of auto capture settings
        update_mask: Update mask for the ML run

    Returns:
        Response from the API as a dictionary

    Raises:
        requests.exceptions.RequestException: If the HTTP request fails
        RuntimeError: If the update fails to return a response or raise an error
    """
    # TODO([INTERNAL]): Replace client-side retry backoff with master-only
    # MLRun creation and server-side Slurm target enrichment for the long-term
    # multi-node fix.
    for attempt in range(_UPDATE_ML_RUN_MAX_RETRIES):
      try:
        result = self._attempt_update_ml_run(
            name,
            force,
            run_phase,
            display_name=display_name,
            run_group=run_group,
            tools=tools,
            artifacts=artifacts,
            labels=labels,
            configs=configs,
            workload_targets=workload_targets,
            auto_capture_settings=auto_capture_settings,
            update_mask=update_mask,
        )
        sanitized_result = self._sanitize_ml_run_dict(result)
        self.last_updated_run = sanitized_result
        return sanitized_result
      except requests.exceptions.HTTPError as e:
        self.last_updated_run = None
        logger.warning(
            "Update for ML run '%s' (phase: %s) failed. "
            "(Attempt %s/%s). Error: %s",
            name,
            run_phase,
            attempt + 1,
            _UPDATE_ML_RUN_MAX_RETRIES,
            e,
        )
        if attempt == _UPDATE_ML_RUN_MAX_RETRIES - 1:
          raise
        delay = _RETRY_INITIAL_DELAY_SEC * (2**attempt)
        sleep_sec = _jittered_delay(delay)
        logger.info(
            "Retrying update for ML run '%s' in %.2fs (attempt %s/%s).",
            name,
            sleep_sec,
            attempt + 2,
            _UPDATE_ML_RUN_MAX_RETRIES,
        )
        time.sleep(sleep_sec)

    raise RuntimeError(
        "update_ml_run failed to return a response or raise an error"
    )

  def _attempt_update_ml_run(
      self,
      name: str,
      force: bool = False,
      run_phase: Optional[str] = None,
      *,
      display_name: Optional[str] = None,
      run_group: Optional[str] = None,
      tools: Optional[List[Dict[str, Any]]] = None,
      artifacts: Optional[Dict[str, str]] = None,
      labels: Optional[Dict[str, str]] = None,
      configs: Optional[Dict[str, Any]] = None,
      workload_targets: Optional[List[Dict[str, Any]]] = None,
      auto_capture_settings: Mapping[str, Any] | None = None,
      update_mask: str = "*",
  ) -> Dict[str, Any]:
    """Attempt to update an existing ML run once."""
    if (
        self.last_updated_run
        and self.last_updated_run.get("etag")
        and self._is_matching_run(self.last_updated_run, name)
    ):
      payload = copy.deepcopy(self.last_updated_run)
    else:
      payload = copy.deepcopy(self.get_ml_run(name))
    need_update = force

    # When adopting a run pre-created by the GKE operator / XMON (created_by !=
    # "diagon_sdk"), enrich the user-supplied displayName and runSet/runGroup
    # while preserving original provenance labels ("created_by",
    # "create-tool-mode") below.
    if display_name is not None and payload.get("displayName") != display_name:
      payload["displayName"] = display_name
      need_update = True

    if run_group and (
        payload.get("runSet") != run_group
        or payload.get("runGroup") != run_group
    ):
      payload["runSet"] = run_group
      payload["runGroup"] = run_group
      need_update = True

    if run_phase is not None and payload.get("runPhase") != run_phase:
      payload["runPhase"] = run_phase
      need_update = True

    if tools is not None:
      existing_tools = payload.get("tools", [])
      if {"xprof": {}} in tools and {"xprof": {}} not in existing_tools:
        payload["tools"] = existing_tools + [{"xprof": {}}]
        need_update = True

    if artifacts is not None and payload.get("artifacts") != artifacts:
      payload["artifacts"] = artifacts
      need_update = True

    if labels is not None:
      existing_labels = payload.get("labels")
      if not isinstance(existing_labels, dict):
        existing_labels = {}
      labels_modified = False
      is_foreign_run = (
          "created_by" in existing_labels
          and existing_labels.get("created_by") != "diagon_sdk"
      )
      for key, value in labels.items():
        if key in ("created_by", "create-tool-mode"):
          if key in existing_labels or is_foreign_run:
            continue
        if existing_labels.get(key) != value:
          existing_labels[key] = value
          labels_modified = True
      if labels_modified:
        payload["labels"] = existing_labels
        need_update = True

    if configs is not None:
      existing_configs = payload.get("configs")
      if not isinstance(existing_configs, dict):
        existing_configs = {}
      configs_modified = False
      for key, value in configs.items():
        if existing_configs.get(key) != value:
          existing_configs[key] = value
          configs_modified = True
      if configs_modified:
        payload["configs"] = existing_configs
        need_update = True

    if auto_capture_settings is not None:
      existing_auto_capture = payload.get("autoCaptureSettings")
      if not isinstance(existing_auto_capture, dict):
        existing_auto_capture = {}
      had_existing_auto_capture = bool(existing_auto_capture)
      if not auto_capture_settings:
        if had_existing_auto_capture:
          payload["autoCaptureSettings"] = {}
          need_update = True
      else:
        auto_capture_modified = False
        for raw_key, value in auto_capture_settings.items():
          # pylint: disable=protected-access
          key = mlrun_types._AUTO_CAPTURE_CAMEL_CASE_MAP.get(raw_key, raw_key)
          # pylint: enable=protected-access
          if value is None:
            if key in existing_auto_capture:
              del existing_auto_capture[key]
              auto_capture_modified = True
            continue
          default_val = None
          if had_existing_auto_capture:
            default_val = _PROTO3_AUTO_CAPTURE_DEFAULTS.get(key)
          existing_val = existing_auto_capture.get(key, default_val)
          if existing_val != value:
            auto_capture_modified = True
          existing_auto_capture[key] = value
        if auto_capture_modified:
          payload["autoCaptureSettings"] = existing_auto_capture
          need_update = True
    elif "auto_capture_settings" in (
        m.strip() for m in update_mask.split(",")
    ):
      if payload.get("autoCaptureSettings"):
        del payload["autoCaptureSettings"]
        need_update = True
      else:
        payload.pop("autoCaptureSettings", None)

    if workload_targets is not None:
      logger.info("check and update workload_targets: %s", workload_targets)
      workload_details = payload.get("workloadDetails")
      if not isinstance(workload_details, dict):
        workload_details = {}

      existing_targets = workload_details.get("targets")
      if not isinstance(existing_targets, list):
        existing_targets = []

      targets_modified = False
      for new_target in workload_targets:
        if not isinstance(new_target, dict):
          continue
        target_key = (
            new_target.get("instance_id")
            or new_target.get("hostname")
            or new_target.get("display_name")
        )
        if not target_key:
          continue
        matched_idx = -1
        for idx, existing_target in enumerate(existing_targets):
          if not isinstance(existing_target, dict):
            continue
          existing_key = (
              existing_target.get("instance_id")
              or existing_target.get("hostname")
              or existing_target.get("display_name")
          )
          if existing_key and existing_key == target_key:
            matched_idx = idx
            break

        if matched_idx >= 0:
          if existing_targets[matched_idx] != new_target:
            existing_targets[matched_idx].update(new_target)
            targets_modified = True
        else:
          existing_targets.append(new_target)
          targets_modified = True

      if targets_modified:
        workload_details["targets"] = existing_targets
        payload["workloadDetails"] = workload_details
        need_update = True

    # Backend contract: UpdateMachineLearningRun with "workload_details" in
    # update_mask re-runs GKE target enrichment (enrichGKEWorkloadDetails) on
    # ACTIVE GKE runs. Force the PATCH when targets are not yet populated.
    if (
        "workload_details" in update_mask.split(",")
        and payload.get("orchestrator") == mlrun_types.Orchestrator.GKE
        and not payload.get("workloadDetails", {}).get("targets")
    ):
      need_update = True

    if not need_update:
      return self._sanitize_ml_run_dict(payload)

    # Remove fields that are output-only or internal protobuf Any wrappers
    for field in ["createTime", "updateTime", "endTime", "state", "@type"]:
      payload.pop(field, None)

    run_url = f"{self.ml_runs_path}/{name}"
    params = {"update_mask": update_mask}

    logger.debug(
        "Update ML Run request: url=%s, params=%s, json=%s",
        run_url,
        params,
        payload,
    )
    response = requests.patch(
        run_url,
        headers=self._get_headers(),
        params=params,
        json=payload,
    )

    try:
      response.raise_for_status()
    except requests.exceptions.HTTPError:
      logger.error(
          "Update ML Run request failed: status_code=%s, content=%s",
          response.status_code,
          response.text,
      )
      raise
    json_response = response.json()
    if logger.isEnabledFor(logging.DEBUG):
      logger.debug("Update ML Run response: %s", pprint.pformat(json_response))

    # If it's a resource (no "done" field), return it directly
    if "done" not in json_response:
      return self._sanitize_ml_run_dict(json_response)

    operation = (
        self._wait_for_operation(json_response["name"])
        if not json_response.get("done")
        else json_response
    )

    if operation.get("error"):
      err = operation["error"]
      raise requests.exceptions.HTTPError(f"Operation failed: {err}")

    return self._sanitize_ml_run_dict(operation.get("response", operation))
