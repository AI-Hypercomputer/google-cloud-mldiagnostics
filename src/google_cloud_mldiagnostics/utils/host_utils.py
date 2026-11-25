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

"""Utility functions for host- related checks."""

from collections.abc import Mapping
import datetime
import hashlib
import json
import logging
import os
import re
import socket
from typing import Any

from google_cloud_mldiagnostics.custom_types import metric_types
from google_cloud_mldiagnostics.custom_types import mlrun_types
from google_cloud_mldiagnostics.utils import gcp
import requests

logger = logging.getLogger(__name__)

_K8S_NAMESPACE_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/namespace"
_USER_INJECTED_GKE_DETAILS_KEY = "_user_injected"
_SLURM_TASK_BLOCK_RE = re.compile(r"^(\d+)(?:\(x(\d+)\))?$")
_MATCHABLE_TARGET_STATES = frozenset({"", "RUNNING", "STATE_UNSPECIFIED"})


def _parse_non_negative_env_int(env_var: str) -> int | None:
  """Parses `env_var` as a non-negative integer (>= 0), or returns None."""
  val = os.environ.get(env_var)
  if val is None:
    return None
  try:
    parsed = int(val)
    if parsed >= 0:
      return parsed
  except ValueError:
    pass
  logger.warning("Invalid non-negative integer value for %s: %r", env_var, val)
  return None


def _parse_positive_env_int(env_var: str) -> int | None:
  """Parses `env_var` as a positive integer (> 0), or returns None."""
  val = os.environ.get(env_var)
  if val is None:
    return None
  try:
    parsed = int(val)
    if parsed > 0:
      return parsed
  except ValueError:
    pass
  logger.warning("Invalid positive integer value for %s: %r", env_var, val)
  return None


def _parse_slurm_tasks_per_node(spec: str, node_id: int) -> int | None:
  """Parses Slurm task-per-node syntax (e.g. '8(x2),4') for `node_id`."""
  if node_id < 0:
    return None
  offset = 0
  for part in spec.split(","):
    match = _SLURM_TASK_BLOCK_RE.match(part.strip())
    if not match:
      return None
    count = int(match.group(1))
    repeat = int(match.group(2)) if match.group(2) is not None else 1
    if count <= 0 or repeat <= 0:
      return None
    if node_id < offset + repeat:
      return count
    offset += repeat
  return None


def _parse_slurm_tasks_per_node_env(env_var: str) -> int | None:
  """Resolves a Slurm tasks-per-node env var for `SLURM_NODEID`."""
  spec = os.environ.get(env_var)
  if spec is None:
    return None
  raw_node_id = os.environ.get("SLURM_NODEID", "0")
  try:
    node_id = int(raw_node_id)
  except ValueError:
    node_id = -1
  if node_id < 0:
    logger.warning("Invalid integer value for SLURM_NODEID: %r", raw_node_id)
    return None
  parsed = _parse_slurm_tasks_per_node(spec, node_id)
  if parsed is None:
    logger.warning("Invalid Slurm tasks-per-node %s: %r", env_var, spec)
  return parsed


def _get_in_cluster_namespace() -> str:
  """Returns the Kubernetes namespace from serviceaccount secret or env var."""
  try:
    if os.path.exists(_K8S_NAMESPACE_PATH):
      with open(_K8S_NAMESPACE_PATH, encoding="utf-8") as f:
        ns = f.read().strip()
      if ns:
        return ns
  except OSError:
    pass
  return os.environ.get("POD_NAMESPACE", "").strip()


def find_profiler_target(
    workload_details: Mapping[str, Any] | None, hostname: str
) -> str | None:
  """Finds the running profiler target displayName matching `hostname`.

  Skips targets whose `state` is explicitly non-running (such as `FAILED` or
  `SUCCEEDED` pods from earlier GKE Indexed JobSet attempts), while matching
  targets whose `state` is `RUNNING`, `STATE_UNSPECIFIED`, or omitted/empty by
  exact `hostname`, exact `displayName`, or a `"{hostname}-"` `displayName`
  prefix.

  Args:
    workload_details: Workload metadata mapping containing `targets`, or None
      when no workload metadata is available.
    hostname: Hostname or pod name prefix to match.

  Returns:
    The matching running target's `displayName`, or None if `hostname` is
    empty, `workload_details` has no matching running target, or the matched
    target omits `displayName`.
  """
  if not hostname:
    return None
  display_prefix = f"{hostname}-"
  for target in (workload_details or {}).get("targets") or []:
    if (target.get("state") or "") not in _MATCHABLE_TARGET_STATES:
      continue
    # In GKE, target["hostname"] is the node name and target["displayName"] is
    # the pod name (exact match or "{hostname}-{suffix}" on Indexed JobSets).
    # In Slurm / Other orchestrators, hostname is the instance name.
    display_name = target.get("displayName") or ""
    if (
        target.get("hostname") == hostname
        or display_name == hostname
        or display_name.startswith(display_prefix)
    ):
      return target.get("displayName")
  return None


def is_gke_workload_details(
    workload_details: Mapping[str, Any] | None,
) -> bool:
  """Returns True if workload_details contains required GKE workload fields."""
  if not isinstance(workload_details, Mapping):
    return False
  has_id = bool(workload_details.get("id"))
  has_namespace = bool(
      workload_details.get("namespace") or _get_in_cluster_namespace()
  )
  if not (has_id and has_namespace):
    return False
  if workload_details.get("cluster"):
    return True
  if os.getenv("KUBERNETES_SERVICE_HOST"):
    return bool(gcp.get_instance_attribute("cluster-name", timeout=1))
  return False


# GKE related functions
def _get_gke_diagon_identifier() -> dict[str, Any] | None:
  """Returns GKE Diagon identifier as a dictionary if set, otherwise None."""
  diagon_identifier_str = os.environ.get("GKE_DIAGON_IDENTIFIER")
  if not diagon_identifier_str:
    logger.info("GKE_DIAGON_IDENTIFIER environment variable not set.")
    return None

  try:
    diagon_identifier = json.loads(diagon_identifier_str)
    return diagon_identifier
  except json.JSONDecodeError:
    logger.exception(
        "Failed to parse GKE_DIAGON_IDENTIFIER: %s", diagon_identifier_str
    )
    return None


def _get_gke_diagon_metadata() -> dict[str, Any] | None:
  """Returns GKE Diagon metadata as a dictionary if set, otherwise None."""
  diagon_metadata_str = os.environ.get("GKE_DIAGON_METADATA")
  if not diagon_metadata_str:
    logger.info("GKE_DIAGON_METADATA environment variable not set.")
    return None

  try:
    diagon_metadata = json.loads(diagon_metadata_str)
    return diagon_metadata
  except json.JSONDecodeError:
    logger.exception(
        "Failed to parse GKE_DIAGON_METADATA: %s", diagon_metadata_str
    )
    return None


def _parse_gke_labels(labels_str: str | None) -> dict[str, str] | None:
  """Parses comma-separated key=value label strings from GKE metadata."""
  if not labels_str:
    return None
  gke_labels: dict[str, str] = {}
  for pair in labels_str.split(","):
    if "=" in pair:
      key, value = pair.split("=", 1)
      gke_labels[key.strip()] = value.strip()
  return gke_labels


def _resolve_gke_cluster(
    current_cluster: str,
    workload_details: Mapping[str, Any],
    project: str | None,
    region: str | None,
) -> str:
  """Resolves and normalizes a GKE cluster resource path."""
  raw_cluster = workload_details.get("cluster")
  if raw_cluster:
    cluster = str(raw_cluster)
  elif not current_cluster and os.getenv("KUBERNETES_SERVICE_HOST"):
    cluster = gcp.get_instance_attribute("cluster-name", timeout=1) or ""
  else:
    cluster = current_cluster

  if not cluster or "/" in cluster:
    return cluster

  cluster_location = None
  if os.getenv("KUBERNETES_SERVICE_HOST"):
    cluster_location = gcp.get_instance_attribute("cluster-location", timeout=1)
  if not cluster_location:
    cluster_location = region
  if not cluster_location:
    return cluster

  if project:
    return f"projects/{project}/locations/{cluster_location}/clusters/{cluster}"
  return f"locations/{cluster_location}/clusters/{cluster}"


def _apply_user_gke_workload_details(
    details: dict[str, Any],
    workload_details: Mapping[str, Any],
    project: str | None,
    region: str | None,
) -> None:
  """Merges user-supplied GKE workload metadata into `details` in-place."""
  details[_USER_INJECTED_GKE_DETAILS_KEY] = True

  workload_id = workload_details.get("id")
  if workload_id:
    details["id"] = str(workload_id)

  raw_kind = workload_details.get("kind")
  if raw_kind:
    details["kind"] = mlrun_types.normalize_k8s_workload_kind(str(raw_kind))
  elif not details["kind"]:
    details["kind"] = "JobSet"

  details["cluster"] = _resolve_gke_cluster(
      details["cluster"], workload_details, project, region
  )

  raw_namespace = workload_details.get("namespace")
  if raw_namespace:
    details["namespace"] = str(raw_namespace)
  elif not details["namespace"]:
    details["namespace"] = _get_in_cluster_namespace()

  raw_parent = workload_details.get("parent_workload")
  if raw_parent:
    details["parent_workload"] = str(raw_parent)
  elif "parent_workload" in workload_details:
    details["parent_workload"] = None

  raw_timestamp = workload_details.get("creation-timestamp")
  if raw_timestamp:
    details["creation-timestamp"] = str(raw_timestamp)

  raw_labels = workload_details.get("labels")
  if isinstance(raw_labels, Mapping):
    merged_labels = dict(details["labels"] or {})
    merged_labels.update({str(k): str(v) for k, v in raw_labels.items()})
    details["labels"] = merged_labels


def _get_gke_workload_details(
    workload_details: Mapping[str, Any] | None = None,
    project: str | None = None,
    region: str | None = None,
) -> dict[str, Any] | None:
  """Returns workload details if available, otherwise None."""
  identifier = _get_gke_diagon_identifier() or {}
  metadata = _get_gke_diagon_metadata() or {}

  details: dict[str, Any] = {
      "id": identifier.get("metadata.name", ""),
      "kind": identifier.get("metadata.kind", ""),
      "cluster": identifier.get("clustername", ""),
      "namespace": identifier.get("namespace", ""),
      "parent_workload": metadata.get("parent-workload", None),
      "creation-timestamp": metadata.get("creation-timestamp", ""),
      "labels": _parse_gke_labels(metadata.get("associated-labels", None)),
  }

  if workload_details:
    _apply_user_gke_workload_details(details, workload_details, project, region)

  if all(
      not v for k, v in details.items() if k != _USER_INJECTED_GKE_DETAILS_KEY
  ):
    return None

  return details


def _get_custom_workload_details(
    run_workload_id: str | None = None,
) -> dict[str, Any] | None:
  """Returns workload details if available, otherwise None."""
  workload_id = run_workload_id or os.environ.get("RUN_WORKLOAD_ID")

  # CUSTOM orchestrator type serves as a catch-all for any environment not
  # natively recognized (including local laptops, on-prem clusters,
  # and non-GCE VMs). We must provide safe string fallbacks because fetching
  # Google-specific metadata like instance_id will fail in these scenarios.
  try:
    instance_id = get_instance_id()
  except (RuntimeError, requests.exceptions.RequestException) as e:
    logger.info(
        "Could not fetch instance ID from metadata server: %s. Using fallback"
        " instance ID.",
        e,
    )
    instance_id = "unknown-instance-id"

  try:
    hostname = get_hostname()
  except OSError as e:
    logger.info("Could not fetch hostname: %s. Using fallback hostname.", e)
    hostname = "unknown-hostname"

  details = {
      "id": workload_id if workload_id else instance_id,
      "display_name": workload_id if workload_id else hostname,
      "create_time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
      "_instance_id": instance_id,
      "_is_workload_id_set": bool(workload_id),
      "_hostname": hostname,
  }
  return details


def _custom_workload_targets(
    workload_details: dict[str, Any] | None,
) -> list[dict[str, Any]] | None:
  """Returns workload targets if available, otherwise None."""
  if not workload_details:
    return None
  hostname = workload_details.get("_hostname")
  instance_id = workload_details.get("_instance_id")
  if not hostname and not instance_id:
    return None
  details = [{
      "display_name": hostname or "",
      "instance_id": instance_id,
      "hostname": hostname or "",
      "zone": gcp.get_instance_zone(),
      "state": "RUNNING",
  }]
  return details


def _format_slurm_start_time(raw_time: str | None) -> str | None:
  if not raw_time:
    return None
  if raw_time.isdigit():
    return datetime.datetime.fromtimestamp(
        int(raw_time), tz=datetime.timezone.utc
    ).strftime("%Y-%m-%dT%H:%M:%SZ")
  return raw_time


def _get_slurm_workload_details() -> dict[str, Any] | None:
  """Returns workload details if available, otherwise None."""
  job_id = os.getenv("SLURM_JOB_ID")
  cluster_name = os.getenv("SLURM_CLUSTER_NAME")
  if not job_id or not cluster_name:
    return None

  cluster_path = f"projects/{gcp.get_project_id()}/locations/{gcp.get_instance_zone()}/clusters/{cluster_name}"

  job_name = os.getenv("SLURM_JOB_NAME")
  display_name = job_name if job_name else f"slurm-job-{job_id}"

  return {
      "job_id": job_id,
      "cluster": cluster_path,
      "display_name": display_name,
      "submit_time": _format_slurm_start_time(
          os.getenv("SLURM_JOB_START_TIME")
      ),
  }


def _slurm_workload_targets() -> list[dict[str, Any]] | None:
  """Returns workload targets if available, otherwise None."""
  hostname = get_hostname()
  details = [{
      "display_name": hostname,
      "instance_id": get_instance_id(),
      "hostname": hostname,
      "zone": gcp.get_instance_zone(),
      "state": "RUNNING",
  }]
  return details


def _get_sha256_hash(input_string: str) -> str:
  """Calculates the SHA-256 hash of a given string."""
  encoded_string = input_string.encode("utf-8")
  sha256_hash = hashlib.sha256()
  sha256_hash.update(encoded_string)
  hex_digest = sha256_hash.hexdigest()
  logger.debug(
      "Input string: %s ML Run ID (SHA-256 hash): %s", input_string, hex_digest
  )
  return hex_digest


def _format_iso_timestamp_for_id(raw_timestamp: str) -> str:
  """Formats an ISO-8601 timestamp string into UTC YYYYMMDD-HHMMSS."""
  iso_str = (
      f"{raw_timestamp[:-1]}+00:00"
      if raw_timestamp.endswith("Z")
      else raw_timestamp
  )
  return (
      datetime.datetime.fromisoformat(iso_str)
      .astimezone(datetime.timezone.utc)
      .strftime("%Y%m%d-%H%M%S")
  )


def _gke_run_identifier(workload_details: dict[str, Any]) -> str:
  """Returns the unique identifier for the gke workload.

  Args:
    workload_details: A dictionary containing workload details.

  Example output (SHA-256 hash of the raw string identifier):
  4d1c1bd2a83e01fcb88a8d05e326071ab8ca9ec58f4a187a27ebf9dcd87b3225

  Raw string identifier format used for hashing:
  clustername_namespace_kind_workloadid_YYYYMMDD-HHmmss
  """

  if not workload_details:
    raise ValueError(
        "Could not generate GKE workload identifier due to missing workload"
        " details. This might be because environment variables"
        " 'GKE_DIAGON_IDENTIFIER' or 'GKE_DIAGON_METADATA' are not set or are"
        " incomplete. Please ensure you are running SDK in a GKE environment"
        " with the GKE diagon operator webhook enabled."
    )

  user_injected = bool(workload_details.get(_USER_INJECTED_GKE_DETAILS_KEY))
  identifier_keys = ["namespace", "cluster", "kind", "id"]
  if not user_injected:
    identifier_keys.append("creation-timestamp")
  missed_identifier_keys = [
      key for key in identifier_keys if not workload_details.get(key)
  ]

  if missed_identifier_keys:
    missing_keys_str = ", ".join(missed_identifier_keys)
    if user_injected:
      error_message = (
          "Could not generate GKE workload identifier due to missing"
          f" properties: {missing_keys_str}."
          " Please check if 'workload_details' or 'GKE_DIAGON_IDENTIFIER'"
          " environment variable is set correctly."
      )
    else:
      error_message = (
          "Could not generate GKE workload identifier due to missing"
          f" properties: {missing_keys_str}."
          " Please check if 'GKE_DIAGON_IDENTIFIER' environment variable is"
          " set correctly."
          " Ensure you are running SDK in a GKE environment with the GKE diagon"
          " operator webhook enabled."
      )
    raise ValueError(error_message)

  # Preprocess cluster name and timestamp.
  cluster = workload_details["cluster"].split("/")[-1]
  raw_timestamp = workload_details.get("creation-timestamp")
  if raw_timestamp:
    transformed_timestamp = _format_iso_timestamp_for_id(raw_timestamp)
  else:
    transformed_timestamp = datetime.datetime.now(
        datetime.timezone.utc
    ).strftime("%Y%m%d-%H%M%S-%f")
  identifier = (
      f"{cluster}"
      f"_{workload_details['namespace']}"
      f"_{workload_details['kind']}_{workload_details['id']}"
      f"_{transformed_timestamp}"
  )
  return _get_sha256_hash(identifier)


def _custom_run_identifier(workload_details: dict[str, Any]) -> str:
  """Returns the unique identifier for the custom workload."""
  if not workload_details:
    raise ValueError(
        "Could not generate CUSTOM workload identifier due to missing workload"
        " details."
    )
  if workload_details.get("_is_workload_id_set"):
    return _get_sha256_hash(str(workload_details["id"]))

  required_keys = ["id", "create_time"]
  missing_keys = [k for k in required_keys if not workload_details.get(k)]
  if missing_keys:
    raise ValueError(
        "Could not generate CUSTOM workload identifier due to missing"
        f" properties: {', '.join(missing_keys)}."
    )
  identifier = f"{workload_details['id']}_{workload_details['create_time']}"
  return _get_sha256_hash(identifier)


def _slurm_run_identifier(workload_details: dict[str, Any]) -> str:
  """Returns the unique identifier for the slurm workload."""
  if not workload_details:
    raise ValueError(
        "Could not generate Slurm workload identifier due to missing workload"
        " details."
    )
  required_keys = ["job_id", "cluster", "submit_time"]
  missing_keys = [k for k in required_keys if not workload_details.get(k)]
  if missing_keys:
    raise ValueError(
        "Could not generate Slurm workload identifier due to missing"
        f" properties: {', '.join(missing_keys)}."
    )

  cluster = workload_details["cluster"].split("/")[-1]
  transformed_timestamp = _format_iso_timestamp_for_id(
      workload_details["submit_time"]
  )
  identifier = f"{cluster}_{workload_details['job_id']}_{transformed_timestamp}"
  return _get_sha256_hash(identifier)


# Public functions
def get_hostname() -> str:
  """Returns hostname or pod name of the current machine."""
  # Under Slurm (sbatch + srun), HOSTNAME may be inherited from the BatchHost
  # across remote task environments, whereas slurmstepd sets SLURMD_NODENAME
  # to each node's actual hostname. HOSTNAME is set in CUSTOM and GKE.
  # Fallback to socket.gethostname() for non-containerized environments.
  return (
      os.environ.get("SLURMD_NODENAME")
      or os.environ.get("HOSTNAME")
      or socket.gethostname()
  )


def get_instance_id() -> str:
  """Returns the VM instance ID if available, otherwise raises RuntimeError."""
  headers = {"Metadata-Flavor": "Google"}
  with requests.get(
      "http://metadata.google.internal/computeMetadata/v1/instance/id",
      headers=headers,
      timeout=2.0,
  ) as response:
    if response.status_code != 200:
      raise RuntimeError(
          f"Failed to fetch instance ID. Status code: {response.status_code}"
      )
    instance_id = response.text.strip()
    if not instance_id:
      raise RuntimeError("Metadata server returned an empty instance ID")
    return instance_id


_jax_host_module_cache = None
_torch_host_module_cache = None


def _import_jax_host_module():
  """Lazy load jax_host module and cache result to avoid loading jax."""
  global _jax_host_module_cache
  if _jax_host_module_cache is not None:
    return _jax_host_module_cache

  from google_cloud_mldiagnostics.utils.jax_utils import (  # pylint: disable=g-import-not-at-top
      jax_host,
  )

  _jax_host_module_cache = jax_host
  return _jax_host_module_cache


def _import_torch_host_module():
  """Lazy load torch_host module and cache result to avoid loading torch."""
  global _torch_host_module_cache
  if _torch_host_module_cache is not None:
    return _torch_host_module_cache

  from google_cloud_mldiagnostics.utils.torch_utils import (  # pylint: disable=g-import-not-at-top
      torch_host,
  )

  _torch_host_module_cache = torch_host
  return _torch_host_module_cache


# TODO: [INTERNAL] - Refactor process index detection using OOP design concepts.
def get_process_index(
    framework: mlrun_types.Framework = mlrun_types.Framework.JAX,
    serving_engine: mlrun_types.ServingEngine = mlrun_types.ServingEngine.NONE,
) -> int:
  """Returns host index."""
  if (
      framework == mlrun_types.Framework.JAX
      and serving_engine == mlrun_types.ServingEngine.NONE
  ):
    if os.environ.get("MLRUN_SKIP_LIBTPU", "False").lower() != "true":
      # TODO: [INTERNAL] - Add support for non-jax workloads.
      return _import_jax_host_module().get_jax_process_index()
  elif (
      framework == mlrun_types.Framework.PYTORCH
      and serving_engine == mlrun_types.ServingEngine.NONE
  ):
    torch_rank = _import_torch_host_module().get_torch_process_index()
    if torch_rank is not None and torch_rank >= 0:
      return torch_rank

  # For non-JAX distributed frameworks (like vLLM/PyTorch), check standard env
  # vars.
  for env_var in (
      "NODE_RANK",
      "GROUP_RANK",
      "RANK",
      "JOB_COMPLETION_INDEX",
      "SLURM_PROCID",
  ):
    parsed = _parse_non_negative_env_int(env_var)
    if parsed is not None:
      return parsed

  return 0


# TODO: [INTERNAL] - Refactor accelerator type detection using OOP design concepts.
def get_accelerator_type(
    framework: mlrun_types.Framework | None = mlrun_types.Framework.JAX,
    serving_engine: mlrun_types.ServingEngine = mlrun_types.ServingEngine.NONE,
) -> metric_types.AcceleratorType:
  """Returns the accelerator type of the current host."""
  # 1. Inspect JAX devices first if framework is JAX and engine is NONE.
  if (
      framework == mlrun_types.Framework.JAX
      and serving_engine == mlrun_types.ServingEngine.NONE
  ):
    if os.environ.get("MLRUN_SKIP_LIBTPU", "False").lower() != "true":
      try:
        jax_acc = _import_jax_host_module().get_accelerator_type()
        if jax_acc != metric_types.AcceleratorType.UNKNOWN:
          return jax_acc
      except Exception:  # pylint: disable=broad-exception-caught
        pass
  elif (
      framework == mlrun_types.Framework.PYTORCH
      and serving_engine == mlrun_types.ServingEngine.NONE
  ):
    try:
      torch_acc = _import_torch_host_module().get_accelerator_type()
      if torch_acc == metric_types.AcceleratorType.TPU:
        return torch_acc
    except Exception:  # pylint: disable=broad-exception-caught
      pass

  # 2. Check environment variables
  if (
      any(
          var in os.environ
          for var in [
              "TPU_NAME",
              "TPU_ACCELERATOR_TYPE",
              "TPU_TYPE",
              "TPU_LIBRARY_PATH",
              "JAX_FORCE_TPU_INIT",
          ]
      )
      or os.environ.get("PJRT_DEVICE", "").upper() == "TPU"
  ):
    return metric_types.AcceleratorType.TPU
  if any(
      var in os.environ
      for var in [
          "CUDA_VISIBLE_DEVICES",
          "NVIDIA_VISIBLE_DEVICES",
          "CUDA_VERSION",
      ]
  ) or os.environ.get("PJRT_DEVICE", "").upper() in ("GPU", "CUDA"):
    return metric_types.AcceleratorType.GPU

  # 3. Check device nodes & libraries
  import glob  # pylint: disable=g-import-not-at-top

  if (
      glob.glob("/dev/accel*")
      or os.path.exists("/usr/lib/libtpu.so")
      or os.path.exists("/lib/libtpu.so")
  ):
    return metric_types.AcceleratorType.TPU
  if glob.glob("/dev/nvidia*") or os.path.exists("/dev/dri/renderD128"):
    return metric_types.AcceleratorType.GPU

  # 4. Check CUSTOM metadata
  if gcp.get_tpu_accelerator_type() is not None:
    return metric_types.AcceleratorType.TPU

  return metric_types.AcceleratorType.UNKNOWN


def is_master_host(
    framework: mlrun_types.Framework = mlrun_types.Framework.JAX,
    serving_engine: mlrun_types.ServingEngine = mlrun_types.ServingEngine.NONE,
) -> bool:
  """Checks if the current host is the master host."""
  process_index = get_process_index(framework, serving_engine)
  logger.info(
      "framework: %s, serving_engine: %s, process_index: %s",
      framework,
      serving_engine,
      process_index,
  )
  return process_index == 0


def get_local_process_index(
    framework: mlrun_types.Framework = mlrun_types.Framework.JAX,
) -> int:
  """Host-local process index; 0 for exactly one process per host."""
  env_vars = (
      ("LOCAL_RANK", "SLURM_LOCALID")
      if framework == mlrun_types.Framework.PYTORCH
      else ("SLURM_LOCALID",)
  )
  for env_var in env_vars:
    parsed = _parse_non_negative_env_int(env_var)
    if parsed is not None:
      return parsed
  return 0


def get_local_world_size(
    framework: mlrun_types.Framework = mlrun_types.Framework.JAX,
) -> int:
  """Returns the number of processes sharing the current host."""
  if framework == mlrun_types.Framework.PYTORCH:
    parsed = _parse_positive_env_int("LOCAL_WORLD_SIZE")
    if parsed is not None:
      return parsed

  for is_spec, env_var in (
      (True, "SLURM_STEP_TASKS_PER_NODE"),
      (False, "SLURM_NTASKS_PER_NODE"),
      (True, "SLURM_TASKS_PER_NODE"),
  ):
    parsed = (
        _parse_slurm_tasks_per_node_env(env_var)
        if is_spec
        else _parse_positive_env_int(env_var)
    )
    if parsed is not None:
      return parsed
  return 1


def is_local_master_process(
    framework: mlrun_types.Framework = mlrun_types.Framework.JAX,
) -> bool:
  """Checks if the current process is the local master (local rank 0) on this host."""
  return get_local_process_index(framework) == 0


def get_workload_details(
    orchestrator: str = "GKE",
    run_workload_id: str | None = None,
    workload_details: Mapping[str, Any] | None = None,
    project: str | None = None,
    region: str | None = None,
) -> dict[str, Any] | None:
  """Returns workload details if available, otherwise None."""
  if orchestrator == mlrun_types.Orchestrator.SLURM:
    return _get_slurm_workload_details()

  if orchestrator == mlrun_types.Orchestrator.CUSTOM:
    return _get_custom_workload_details(run_workload_id)

  return _get_gke_workload_details(
      workload_details=workload_details,
      project=project,
      region=region,
  )


def get_identifier(
    orchestrator: str = "GKE", workload_details: dict[str, Any] | None = None
) -> str:
  """Returns a unique SHA-256 identifier for the workload."""
  if orchestrator == mlrun_types.Orchestrator.SLURM:
    return _slurm_run_identifier(workload_details)  # pyrefly: ignore[bad-argument-type]

  if orchestrator == mlrun_types.Orchestrator.CUSTOM:
    return _custom_run_identifier(workload_details)  # pyrefly: ignore[bad-argument-type]

  return _gke_run_identifier(workload_details)  # pyrefly: ignore[bad-argument-type]


def get_workload_targets(
    orchestrator: str = "GKE", workload_details: dict[str, Any] | None = None
) -> list[dict[str, Any]] | None:
  if orchestrator == mlrun_types.Orchestrator.SLURM:
    return _slurm_workload_targets()

  if orchestrator == mlrun_types.Orchestrator.CUSTOM:
    return _custom_workload_targets(workload_details)

  return None


def sanitize_identifier(identifier: str) -> str:
  """Sanitize the identifier for the MLRun."""
  sanitized_id = re.sub(r"[^a-z0-9]+", "-", identifier.lower())
  # Remove leading/trailing hyphens
  sanitized_id = sanitized_id.strip("-")
  return sanitized_id


def effective_session_id(session_id: str | None = None) -> str:
  """Returns the effective session ID."""
  if not session_id:
    session_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    logger.debug(
        "Profiling session_id not provided, generated"
        " session_id using current timestamp: %s",
        session_id,
    )

  return session_id
