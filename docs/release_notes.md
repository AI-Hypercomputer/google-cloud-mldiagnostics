<!--
 Copyright 2025 Google LLC
 
 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at
 
      https://www.apache.org/licenses/LICENSE-2.0
 
 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->
<!--
 Copyright 2023-2025 Google LLC

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

      https://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

# google-cloud-mldiagnostics release notes

## PyPI Package

google-cloud-mldiagnostics is [available in PyPI](https://pypi.org/project/google-cloud-mldiagnostics/) and can be installed through pip. Please see our [Installation Guide](https://pypi.org/project/google-cloud-mldiagnostics/#user-content-install-ml-diagnostics-sdk) for setup instructions.

## Releases

### v1.0.14

#### Changes

- **Programmatic Continuous Profiling (`start_continuous_profiling`)**:
  - Added `start_continuous_profiling()` so workloads can start continuous
    profiling directly from code, recording device activity in a TPU circular
    buffer so snapshots of the most recent activity can be taken at any time
    from the Cluster Director UI (for example, right after a slowdown or hang).
  - Added continuous profiling support (`StartContinuousProfiling`,
    `GetSnapshot`, and `StopContinuousProfiling`) to the multi-process PyTorch
    on TPU profiler proxy across all local ranks, and fixed
    `ProfileOptions.session_id` field mapping in the proxy.

  **Example Usage:**

  ```python
  from google_cloud_mldiagnostics import machinelearning_run
  from google_cloud_mldiagnostics import start_continuous_profiling

  machinelearning_run(
      name="<run_name>",
      gcs_path="gs://<bucket>",
      # Required: starts the profiler server that continuous profiling runs on.
      on_demand_xprof=True,
  )

  # Call once on every host (like xprof().start()). Profiling starts locally and
  # is reported to ML Diagnostics (retried in the background if busy).
  start_continuous_profiling()
  ```

  To customize the sweep, pass optional arguments to
  `start_continuous_profiling()` instead:

  ```python
  from google_cloud_mldiagnostics import mlrun_types
  from google_cloud_mldiagnostics import start_continuous_profiling

  start_continuous_profiling(
      port=9999,
      device_tracer_level=mlrun_types.DeviceTracerLevel.DEVICE_TRACER_LEVEL_ENABLED,
      session_id="my-sweep-1",
      process_index_list=[0, 2],
  )
  ```

  - `port` *(optional, default `9999`)*: Port of the on-demand profiler server
    (`9999` when enabled via `on_demand_xprof=True`).
  - `device_tracer_level` *(optional, default `DEVICE_TRACER_LEVEL_ENABLED`)*:
    Device tracer level (`mlrun_types.DeviceTracerLevel` enum or string name).
  - `session_id` *(optional)*: Sweep ID shared across all hosts (1–128
    characters from `[A-Za-z0-9._-]`, starting with a letter or digit). Defaults
    to an ID derived from the machine learning run.
  - `process_index_list` *(optional)*: List of process indices for hosts to
    profile. Defaults to all hosts. For JAX (1 process per host), pass host
    indices (`0, 1, 2, ...`). For multi-process PyTorch on TPU (1 process per
    chip), pass each target host's local primary global rank
    (`host_index * chips_per_host`, e.g., `[0, 8]` for hosts 0 and 2 on 4-chip
    hosts); non-local-primary ranks are skipped.

  On each selected host, the SDK starts continuous profiling on the local
  profiler server (with the same settings used when starting from the UI) and
  reports it to ML Diagnostics, which groups hosts into a single continuous
  profiling sweep of the run. Snapshots are written to the run's `gcs_path`, and
  you can take snapshots or stop the sweep from the **Profiles** tab of the run.
  As with programmatic profile capture, the host name in trace files is the
  local hostname.

  **Prerequisites:**

  - The machine learning run is created with `on_demand_xprof=True` and a
    `gcs_path`, and is not a `metric_only_run`.
  - The ML Diagnostics agent is installed on the cluster so snapshot and stop
    requests reach the hosts (on GKE, install the connection operator; see
    [Configure GKE Cluster](https://pypi.org/project/google-cloud-mldiagnostics/#user-content-configure-gke-cluster)).
  - A JAX or PyTorch TPU version whose profiler server supports continuous
    profiling (`jax>=0.10.2` and `libtpu>=0.0.43`).

  **Limitations:**

  - There is no SDK API to stop continuous profiling; stop it from the Cluster
    Director UI.
  - Host and Python tracing are not available for continuous profiling; only
    `device_tracer_level` can be set.
  - A sweep that was stopped cannot be started again with the same `session_id`;
    pass a new `session_id` to start continuous profiling again in the same run.
  - If the local start fails (for example, because the host's profiler server is
    already running continuous profiling), the host is reported as failed.
  - ML Diagnostics processes one report per run at a time, so hosts retry with a
    random delay while it is busy; on large jobs, recording all hosts can take a
    few minutes. If a host's report cannot be recorded within 10 minutes or is
    rejected, the SDK stops the continuous profiling it started on that host.
  - Only the local primary process (local rank 0) of each host starts and
    reports continuous profiling, and `process_index_list` selects hosts by the
    global process index (`torch.distributed.get_rank()` in PyTorch) of that
    process (for example, `0, 4, 8, 12` on 4-chip PyTorch TPU hosts).
  - Multi-process PyTorch on TPU (several processes per host) requires SDK
    `v1.0.14+` (whose profiler proxy supports continuous profiling). Call
    `dist.barrier()` after `machinelearning_run(..., on_demand_xprof=True)` and
    before `start_continuous_profiling()` so all local worker profiler servers
    are ready before local rank 0 starts continuous profiling through the proxy.
  - Continuous profiling is not available with a self-hosted control plane.
  - Look for `continuous_profiling_status` in the logs for status and
    diagnostics.

- **Automatic Profile Capture Configuration (`AutoCaptureSettings`)**:
  - Added support for configuring automatic profile capture via the
    `auto_capture_settings` parameter in `machinelearning_run()` and updating
    settings on an active run via `update_auto_capture_settings()`.
  - Added `AutoCaptureSettings`, `CaptureType`, `HostTracerLevel`,
    `DeviceTracerLevel`, and `PythonTracerLevel` types to `mlrun_types` (also
    exported at package top level). See
    [Configure Automatic Profile Capture (`AutoCaptureSettings`)](https://pypi.org/project/google-cloud-mldiagnostics/#user-content-configure-automatic-profile-capture-autocapturesettings)
    for details.

- **Self-Hosted Workload Lifecycle & Profiling**:
  - **Long-Lived Controllers (`Deployment`)**: In self-contained mode, final run
    completion and failure states for `Deployment` workloads are now owned by
    the cluster agent rather than Python process exit, preventing individual
    process exits from closing long-lived serving runs.
  - **`DIAGON_PROFILES_DIR` Fallback**: In self-hosted mode,
    `machinelearning_run()` now falls back to the `DIAGON_PROFILES_DIR`
    environment variable when `gcs_path` is omitted, enabling programmatic XProf
    profiling to shared POSIX directories (ignored on managed Google Cloud
    runs).

### v1.0.13

#### Changes

- **Batch Workload Run Lifecycle in Self-Contained Mode (`DIAGON_WORKLOAD_KIND`)**:
  - For self-contained Slurm jobs and Kubernetes batch workloads (`Job`, `JobSet`, `LeaderWorkerSet`, `RayJob`), final run completion and failure states are now reported by the cluster agent instead of on Python process exit, preventing pod retries from prematurely ending active runs.

### v1.0.12

#### Changes

- **Automatic GCP Region Detection (`region`)**:
  - `machinelearning_run()` and the `run_vllm` command wrapper (`--region`) now default `region` to `None` instead of `"us-central1"`, automatically detecting the region from the Google Cloud environment when omitted (via GKE cluster metadata, or GCE instance zone metadata).

### v1.0.11

#### Changes

- **Webhook-less GKE Workload Registration (`workload_details`)**:
  - Added an optional `workload_details` parameter to `machinelearning_run()` so GKE workloads can register and track MLRuns without requiring `mldiagnostics-injection-webhook` (or the `managed-mldiagnostics-gke=true` label).

  **Example Usage:**

  ```python
  run = machinelearning_run(
      name="<run_name>",
      run_group="<run_group>",
      project="<some_project>",
      region="<some_region>",
      gcs_path="gs://<some_bucket>",
      on_demand_xprof=True,
      workload_details={
          "id": "<jobset_name>",
          "kind": "JobSet",
          "namespace": "<k8s_namespace>",
          "cluster": "<gke_cluster_name>",
      },
  )
  ```

- **Documentation Guides**:
  - Added end-to-end guides in `README.md` for:
    - [Using ML Diagnostics for RL (MaxText + Tunix + Pathways)](https://pypi.org/project/google-cloud-mldiagnostics/#user-content-using-ml-diagnostics-for-rl-maxtext--tunix--pathways)
    - [Using ML Diagnostics with PyTorch on TPU](https://pypi.org/project/google-cloud-mldiagnostics/#user-content-using-ml-diagnostics-with-pytorch-on-tpu)
    - [Using ML Diagnostics with Cluster Toolkit (CTK)](https://pypi.org/project/google-cloud-mldiagnostics/#user-content-using-ml-diagnostics-with-cluster-toolkit-ctk)

### v1.0.10

#### Changes

- **Robust Framework Preemption & SIGTERM Handling**:
  - In JAX distributed workloads (`jax.distributed.initialize()`), JAX
    coordinates preemption handling across slices. The SDK now deploys an
    out-of-band coordination watcher using a bounded blocking wait
    (`client.blocking_key_value_get`) that catches preemption notices instantly
    upon arrival and reports the run as `FAILED` without interrupting JAX/Orbax
    step checkpoint flushing to Cloud Storage.

- **vLLM Phased Profiling Improvements**:
  - **Phased Profiling Directory Flag**: Added the `--phased_profiling_dir`
    argument to the `run_vllm` command wrapper to specify the base GCS
    destination directory for JAX phased profiling traces. The wrapper appends
    `<run_name>/plugins/profile/` and exports it as `PHASED_PROFILING_DIR` to
    the `vllm serve` process, resolving Ray multi-host worker environment
    variable shadowing in distributed deployments (e.g. GKE LeaderWorkerSet).

### v1.0.9

#### Changes

- **Application Framework & RL Orchestrator Labels**:
  - Added optional `application_framework` and `rl_orchestrator` parameters to `machinelearning_run` to attach workload metadata directly to your ML run.
  - When specified, non-default values are automatically recorded as labels on the ML run for tracking and filtering.

- **Parameters & Supported Values:**
  - `application_framework`: Supported values are `NONE` (default), `MAXTEXT`, `AXLEARN`, and `MAXDIFFUSION`.
  - `rl_orchestrator`: Supported values are `NONE` (default) and `TUNIX`.

**Example Usage:**

```bash
from google_cloud_mldiagnostics import machinelearning_run
from google_cloud_mldiagnostics.custom_types import mlrun_types


run = machinelearning_run(
    name="<run_name>",
    run_group="<run_group>",
    configs={ "epochs": 100, "batch_size": 32 },
    project="<some_project>",
    region="<some_region>",
    gcs_path="gs://<some_bucket>",
    on_demand_xprof=True,
    application_framework="MAXTEXT",
    rl_orchestrator="TUNIX",
)
```

### v1.0.8

#### Changes

- **OpenTelemetry Integration**:

  - Added support for configurable Otel exporters in machinelearning_run, allowing users to export SDK metrics and logs to OpenTelemetry Collector and Google Cloud Logging. see the [otel integration](https://pypi.org/project/google-cloud-mldiagnostics/#user-content-configure-telemetry-exporters-for-otel-integration) for details.

- **vLLM Diagnostics Wrapper**:

  - Introduced a wrapper command to run vLLM with ML Diagnostics support, enabling seamless profiling and automatic MLRun lifecycle management. see the [ml-diagnostics-with-vllm](https://pypi.org/project/google-cloud-mldiagnostics/#user-content-using-ml-diagnostics-with-vllm) for details.