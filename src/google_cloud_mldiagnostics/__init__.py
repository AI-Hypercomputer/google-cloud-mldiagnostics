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

"""Init module for ml diagnostics."""

# Import the upfront API for users


from . import api
from . import core
from . import custom_types


machinelearning_run = api.machinelearning_run
update_auto_capture_settings = api.update_auto_capture_settings
metrics = api.metrics
xprof = core.xprof.Xprof
start_continuous_profiling = core.xprof.start_continuous_profiling
metric_types = custom_types.metric_types
mlrun_types = custom_types.mlrun_types
AutoCaptureSettings = custom_types.mlrun_types.AutoCaptureSettings
CaptureType = custom_types.mlrun_types.CaptureType
DeviceTracerLevel = custom_types.mlrun_types.DeviceTracerLevel
HostTracerLevel = custom_types.mlrun_types.HostTracerLevel
PythonTracerLevel = custom_types.mlrun_types.PythonTracerLevel
