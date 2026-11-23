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

"""Collects profiling information from remove hosts running Xprof.

This script connects to a profiler Xprof server started within a program and
collects a trace for a specified duration. The output trace files are saved to a
specified Google Storage path.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import functools
import time
from typing import Dict, List
import urllib.parse

from google_cloud_mldiagnostics.clients import control_plane_client
from google_cloud_mldiagnostics.utils import gcp
import requests


_DESCRIPTION = """
To profile running, you first need to start the profiler server in the program
of interest. You can do this via `jax.profiler.start_server(<port>)`. Once the
program is running and the profiler server has started, you can run
`collect_profile` to trace the execution for a provided duration. The trace 
file will be dumped into a directory (determined by `--log_dir`).

When `--session_name` is set and `--log_dir` is a GCS path (which is how the
GKE connection operator invokes this command for on-demand captures), the
outcome of the capture is reported back to the Hypercompute Cluster control
plane via UpdateProfilerSession so that the session transitions to
SUCCEEDED/FAILED without waiting for a bucket scan (and, on success, XProf
proactive cache generation is triggered). Reporting is best-effort and never
changes the exit status of the capture itself.
"""

DEFAULT_NUM_TRACING_ATTEMPTS = 3
_GCS_PREFIX = "gs://"
_ON_DEMAND_KIND = "KIND_ON_DEMAND"
parser = argparse.ArgumentParser(description=_DESCRIPTION)
parser.add_argument(
    "--hosts",
    required=True,
    help="Comma separated list of hosts where to collect trace.",
    type=str,
)
parser.add_argument(
    "--port", required=True, help="Port to collect trace", type=int
)
parser.add_argument(
    "--duration_in_ms",
    required=True,
    help="Duration to collect trace in milliseconds",
    type=int,
)
parser.add_argument(
    "--log_dir",
    required=True,
    help="Google Storage path to store log files.",
    type=str,
)
parser.add_argument(
    "--session_name",
    default="",
    help=(
        "Session name to use for the xprof session (sub-directory under"
        " <log_dir>/plugins/profile/) for multi host profiling. For on-demand"
        " captures this is the ProfilerSession ID; together with a GCS"
        " --log_dir it enables reporting the capture outcome to the control"
        " plane."
    ),
    type=str,
)
parser.add_argument(
    "--host_tracer_level",
    default=2,
    help="Profiler host tracer level",
    type=int,
)
parser.add_argument(
    "--device_tracer_level",
    default=1,
    help="Profiler device tracer level",
    type=int,
)
parser.add_argument(
    "--python_tracer_level",
    default=1,
    help="Profiler Python tracer level",
    type=int,
)
parser.add_argument(
    "--override_hostnames",
    default="",
    help="Comma separated list of hostnames to use for trace filenames.",
    type=str,
)
parser.add_argument(
    "--use_system_hostname",
    action="store_true",
    default=False,
    help=(
        "Use system hostname for trace filenames instead of IP address."
        " Mutually exclusive with --override_hostnames."
    ),
)


def _import_xprof():
  """Import Xprof and raise error if dependency is not present.

  Dedicated method to allow testing.

  Returns:
    The `_pywrap_profiler_plugin` module from `xprof.convert`.
  """
  try:
    from xprof.convert import _pywrap_profiler_plugin  # pyrefly: ignore[missing-import]
  except ImportError as exc:
    raise ImportError("This script requires `xprof` to be installed.") from exc
  return _pywrap_profiler_plugin


def _validate(hostname: str) -> str:
  """Validates and sanitizes a single hostname.

  Checks that the hostname is valid (non-empty, no spaces, no colons).
  Strips leading/trailing whitespace from hostname.

  Args:
    hostname: The hostname to validate.

  Returns:
    A validated and sanitized hostname.

  Raises:
    ValueError: If validation fails.
  """
  stripped_hostname = hostname.strip()
  if not stripped_hostname:
    raise ValueError(
        "Each hostname in override_hostnames must not be empty or contain"
        " only whitespace."
    )
  if " " in stripped_hostname:
    raise ValueError(
        f"Hostname '{stripped_hostname}' in override_hostnames cannot"
        " contain spaces."
    )
  if ":" in stripped_hostname:
    raise ValueError(
        f"Hostname '{stripped_hostname}' in override_hostnames cannot"
        " contain colons (:)."
    )
  return stripped_hostname


def _validate_hostnames(
    hosts: str, override_hostnames: str
) -> str:
  """Validates and sanitizes override_hostnames.

  Checks that number of hostnames matches number of hosts, and that each
  hostname is valid (non-empty, no spaces, no colons). Strips leading/trailing
  whitespace from each hostname.

  Args:
    hosts: Comma-separated list of hostnames or IPs.
    override_hostnames: Comma-separated list of hostnames to use for trace
      filenames.

  Returns:
    A comma-separated string of validated and sanitized hostnames.

  Raises:
    ValueError: If validation fails.
  """
  hostnames = override_hostnames.split(",")
  if len(hosts.split(",")) != len(hostnames):
    raise ValueError(
        "Number of hosts and override_hostnames must be equal if"
        " override_hostnames is provided."
    )

  return ",".join(_validate(hostname) for hostname in hostnames)


def _collect_profile_http(
    host_str: str, port: int, duration_in_ms: int, log_dir: str
) -> bool:
  """Sends an HTTP profile collection request to the specified host.

  Args:
    host_str: The hostname or IP address.
    port: The port number of the profiler server on the host.
    duration_in_ms: The duration of the trace collection in milliseconds.
    log_dir: The directory where the profiling logs will be saved.

  Returns:
    True if the host accepted the profile collection request, False otherwise.
  """
  host = host_str.strip()
  if not host:
    print(
        "Skipping HTTP profile collection: host is null or empty.", flush=True
    )
    return False
  try:
    url = urllib.parse.urljoin(f"http://{host}:{port}", "profiling")
    print(
        f"Sending HTTP profile collection request to {host}:{port} ({url})...",
        flush=True,
    )
    # Add a 10s buffer over the trace duration to account for start/stop
    # trace overhead
    timeout_secs = (duration_in_ms / 1000.0) + 10
    response = requests.post(
        url,
        json={"duration_ms": duration_in_ms, "repository_path": log_dir},
        timeout=timeout_secs,
    )
    response.raise_for_status()
    print(
        "Successfully triggered HTTP profile collection on"
        f" {host}:{port}.",
        flush=True,
    )
    return True
  except requests.exceptions.RequestException as http_e:
    print(
        f"HTTP fallback profile collection failed for {host}:{port}:"
        f" {http_e}.",
        flush=True,
    )
    return False


def _collect_profile_xprof(
    *,
    hosts: str,
    port: int,
    duration_in_ms: int,
    log_dir: str,
    session_name: str,
    host_tracer_level: int,
    device_tracer_level: int,
    python_tracer_level: int,
    override_hostnames: str,
    use_system_hostname: bool,
):
  """Collects a profile from the specified hosts and ports using xprof.

  Args:
    hosts: Comma-separated list of hostnames or IPs.
    port: The port number of the profiler server on each host.
    duration_in_ms: The duration of the trace collection in milliseconds.
    log_dir: The directory where the profiling logs will be saved.
    session_name: The session name for xprof session. Not effect for now. Will
      be implemented later.
    host_tracer_level: The level of host tracing.
    device_tracer_level: The level of device tracing.
    python_tracer_level: The level of Python tracing.
    override_hostnames: Comma-separated list of hostnames to use for trace
      filenames.
    use_system_hostname: If True, use the system hostname for trace filenames
      instead of the IP address.
  """
  options = {
      "host_tracer_level": host_tracer_level,
      "device_tracer_level": device_tracer_level,
      "python_tracer_level": python_tracer_level,
  }

  if use_system_hostname and override_hostnames:
    raise ValueError(
        "--use_system_hostname and --override_hostnames are mutually"
        " exclusive. Specify only one."
    )

  if session_name:
    options["session_id"] = session_name  # pyrefly: ignore[bad-assignment]
  else:
    print("Session name not provided, xprof will use auto generated")

  if use_system_hostname:
    options["use_system_hostname"] = True
  elif override_hostnames:
    options["override_hostnames"] = _validate_hostnames(  # pyrefly: ignore[bad-assignment]
        hosts, override_hostnames
    )

  xprof = _import_xprof()
  xprof.trace(
      _to_hosts_port(hosts, port),
      log_dir,
      "",
      True,
      duration_in_ms,
      DEFAULT_NUM_TRACING_ATTEMPTS,
      options,
  )


def _collect_profile(
    *,
    hosts: str,
    port: int,
    duration_in_ms: int,
    log_dir: str,
    session_name: str,
    host_tracer_level: int,
    device_tracer_level: int,
    python_tracer_level: int,
    override_hostnames: str,
    use_system_hostname: bool,
) -> Dict[str, bool]:
  """Collects a profile from the specified hosts and ports.

  Args:
    hosts: Comma-separated list of hostnames or IPs.
    port: The port number of the profiler server on each host.
    duration_in_ms: The duration of the trace collection in milliseconds.
    log_dir: The directory where the profiling logs will be saved.
    session_name: The session name for xprof session. Not effect for now. Will
      be implemented later.
    host_tracer_level: The level of host tracing.
    device_tracer_level: The level of device tracing.
    python_tracer_level: The level of Python tracing.
    override_hostnames: Comma-separated list of hostnames to use for trace
      filenames.
    use_system_hostname: If True, use the system hostname for trace filenames
      instead of the IP address.

  Returns:
    A mapping from each host in `hosts` (in order) to whether the capture
    succeeded for that host. The xprof gRPC path is all-or-nothing; the HTTP
    fallback reports per-host results.

  Raises:
    RuntimeError: If the xprof capture fails for a reason other than the
      gRPC/HTTP mismatch handled by the HTTP fallback.
  """
  # This script will be used from GKE so we print to guarntee that output
  # will have this messages without additional configuration.
  print(f"Starting remote profile for {hosts} on {port}...")
  host_list = hosts.split(",")

  try:
    _collect_profile_xprof(
        hosts=hosts,
        port=port,
        duration_in_ms=duration_in_ms,
        log_dir=log_dir,
        session_name=session_name,
        host_tracer_level=host_tracer_level,
        device_tracer_level=device_tracer_level,
        python_tracer_level=python_tracer_level,
        override_hostnames=override_hostnames,
        use_system_hostname=use_system_hostname,
    )
    print(f"Dumped profiling information in: {log_dir}")
    return {host: True for host in host_list}
  except RuntimeError as e:
    error_msg = str(e)
    # The actual unavailable details might be natively logged to stderr, but we
    # check for both just in case a compatible profiler includes them.
    if (
        "No trace event is collected" in error_msg
        or "UNAVAILABLE" in error_msg
    ):
      print(
          "Detected suspected gRPC to HTTP mismatch or connection refusal."
          " Falling back to HTTP profile collection...",
          flush=True,
      )

      with concurrent.futures.ThreadPoolExecutor(
          max_workers=min(len(host_list), 10)
      ) as executor:
        # Use executor.map to run them in parallel and wait for all to complete
        fallback_fn = functools.partial(
            _collect_profile_http,
            port=port,
            duration_in_ms=duration_in_ms,
            log_dir=log_dir,
        )
        results = list(executor.map(fallback_fn, host_list))

      print(f"Dumped profiling information in: {log_dir}")
      return dict(zip(host_list, results))
    else:
      raise


def _to_hosts_port(hosts: str, port: int):
  hosts_port = []
  for host in hosts.split(","):
    hosts_port.append(f"{host}:{port}")
  return ",".join(hosts_port)


def _run_id_from_log_dir(log_dir: str) -> str:
  """Returns the ML run ID encoded in an on-demand capture `--log_dir`.

  The control plane triggers on-demand captures with
  `--log_dir=<run gcs_path>/<run_id>`; the run ID is the last path segment.

  Args:
    log_dir: The `--log_dir` value.

  Returns:
    The run ID, or "" if `log_dir` is not a GCS path with at least one path
    segment after the bucket.
  """
  if not log_dir.startswith(_GCS_PREFIX):
    return ""
  parts = [p for p in log_dir[len(_GCS_PREFIX) :].split("/") if p]
  if len(parts) < 2:
    return ""
  return parts[-1]


def _resolve_project_and_location() -> tuple[str, str]:
  """Resolves the project and location of the ML run from GCE metadata.

  This mirrors how the SDK picks defaults when the run is created
  (`create_mlrun`), so a capture job running in the same project/region as the
  workload resolves to the same resource parent. Dedicated method to allow
  testing.

  Returns:
    A (project, location) tuple; either may be "" if metadata is unavailable.
  """
  return gcp.get_project_id() or "", gcp.get_instance_region() or ""


def _build_control_plane_client(
    project: str, location: str
) -> control_plane_client.ControlPlaneClient:
  """Creates the ControlPlaneClient used to report the capture outcome.

  Dedicated method to allow testing.

  Args:
    project: Project ID or number of the ML run.
    location: Location of the ML run.

  Returns:
    A configured ControlPlaneClient.
  """
  return control_plane_client.ControlPlaneClient(
      project_id=project,
      environment="prod",
      location=location,
  )


def _report_profiler_session(
    *,
    hosts: str,
    log_dir: str,
    session_name: str,
    start_time: float,
    end_time: float,
    host_results: Dict[str, bool],
) -> bool:
  """Reports the on-demand capture outcome to the control plane.

  Resolves the ProfilerSession from the inputs the GKE connection operator
  already passes (`--log_dir=<gcs_path>/<run_id>`, `--session_name=<session
  id>`, project/location from GCE metadata), reads the session to obtain its
  registered profiler targets (which are in the same order as `hosts`), and
  issues a single UpdateProfilerSession (update_mask=target_sessions) carrying
  one target session per host, mirroring what the programmatic SDK does on
  `stop()`. The control plane aggregates the target phases into the
  ProfilerSession state and, on SUCCEEDED, triggers XProf proactive cache
  generation. This is best-effort: any failure is logged and swallowed so that
  the capture exit status is never affected.

  Args:
    hosts: Comma separated hosts that were profiled.
    log_dir: The base log directory passed to the profiler.
    session_name: The xprof session name / ProfilerSession ID.
    start_time: Capture start time (POSIX seconds).
    end_time: Capture end time (POSIX seconds).
    host_results: Per-host capture outcome from `_collect_profile`.

  Returns:
    True if the report was accepted by the control plane, False otherwise.
  """
  run_id = _run_id_from_log_dir(log_dir)
  if not run_id or not session_name:
    print(
        "Skipping profiler session report: --log_dir must be a GCS path"
        " ending in the ML run ID and --session_name must be set.",
        flush=True,
    )
    return False

  try:
    project, location = _resolve_project_and_location()
    if not project or not location:
      print(
          "Skipping profiler session report: could not resolve project/location"
          " from GCE metadata.",
          flush=True,
      )
      return False

    client = _build_control_plane_client(project, location)
    session = client.get_profiler_session(run_id, session_name)
    session_resource = session.get("name", f"{run_id}/{session_name}")

    if session.get("kind") != _ON_DEMAND_KIND:
      print(
          f"Skipping profiler session report for {session_resource}: kind"
          f" {session.get('kind')!r} is not {_ON_DEMAND_KIND}.",
          flush=True,
      )
      return False

    host_list = [h.strip() for h in hosts.split(",") if h.strip()]
    target_list = list(session.get("profilerTargets") or [])
    if not target_list or len(target_list) != len(host_list):
      print(
          f"Skipping profiler session report for {session_resource}: session"
          f" has {len(target_list)} profiler targets for {len(host_list)}"
          " hosts.",
          flush=True,
      )
      return False

    target_sessions = {}
    for host, target in zip(host_list, target_list):
      phase = "SUCCEEDED" if host_results.get(host, False) else "FAILED"
      target_sessions[target] = (
          control_plane_client.ControlPlaneClient.build_target_session(
              start_time, end_time, phase
          )
      )
    storage_folder_uri = (
        f"{log_dir.rstrip('/')}/plugins/profile/{session_name}"
    )

    print(
        f"Reporting profiler session {session_resource} target phases"
        f" {dict((t, s['sessionPhase']) for t, s in target_sessions.items())}"
        " to the control plane...",
        flush=True,
    )
    client.update_profiler_session(
        ml_run_id=run_id,
        profiler_session_id=session_name,
        gsc_file_path=storage_folder_uri,
        target_sessions=target_sessions,
        kind=_ON_DEMAND_KIND,
    )
    print(
        f"Successfully reported profiler session {session_resource} to the"
        " control plane.",
        flush=True,
    )
    return True
  except Exception as e:  # pylint: disable=broad-exception-caught
    # Reporting must never fail the capture; the control plane will still
    # reconcile the session via the GCS bucket scan.
    print(
        f"Failed to report profiler session {session_name} of run {run_id} to"
        f" the control plane (capture result is unaffected): {e}",
        flush=True,
    )
    return False


def main(args: List[str] | None):
  parsed_args = parser.parse_args(args)
  start_time = time.time()
  host_results: Dict[str, bool] = {}
  try:
    host_results = _collect_profile(
        hosts=parsed_args.hosts,
        port=parsed_args.port,
        duration_in_ms=parsed_args.duration_in_ms,
        log_dir=parsed_args.log_dir,
        session_name=parsed_args.session_name,
        host_tracer_level=parsed_args.host_tracer_level,
        device_tracer_level=parsed_args.device_tracer_level,
        python_tracer_level=parsed_args.python_tracer_level,
        override_hostnames=parsed_args.override_hostnames,
        use_system_hostname=parsed_args.use_system_hostname,
    )
  finally:
    if parsed_args.session_name and parsed_args.log_dir.startswith(
        _GCS_PREFIX
    ):
      _report_profiler_session(
          hosts=parsed_args.hosts,
          log_dir=parsed_args.log_dir,
          session_name=parsed_args.session_name,
          start_time=start_time,
          end_time=time.time(),
          host_results=host_results,
      )


if __name__ == "__main__":
  main(None)
