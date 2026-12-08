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

"""Deadlines for the calls that the profiler proxy makes for a caller."""

from __future__ import annotations

import threading

import grpc

# Share of the caller's deadline kept back so that the proxy can answer with
# the per-rank statuses before the caller gives up.
_DEADLINE_MARGIN_FRACTION = 0.2
_MAX_DEADLINE_MARGIN_S = 5.0
_MIN_RANK_TIMEOUT_S = 1.0


def caller_time_remaining(context: grpc.ServicerContext) -> float | None:
  """Returns the seconds left until the caller's deadline, if it set one.

  A synchronous gRPC server does not return None for a call without a
  deadline. It reports a deadline in the far future, and the time left until
  then is too large to be used as a timeout.

  Args:
    context: Context of the RPC.

  Returns:
    The remaining time in seconds, or None if the caller set no deadline.
  """
  remaining = context.time_remaining()
  if remaining is None or remaining >= threading.TIMEOUT_MAX:
    return None
  return max(0.0, remaining)


def rank_timeout(context: grpc.ServicerContext, default_s: float) -> float:
  """Returns a per-rank deadline that fits inside the caller's deadline.

  Args:
    context: Context of the RPC.
    default_s: Deadline in seconds to use if the caller set no deadline.

  Returns:
    The seconds that the calls to the ranks may take.
  """
  remaining = caller_time_remaining(context)
  if remaining is None:
    return default_s
  margin = min(_MAX_DEADLINE_MARGIN_S, _DEADLINE_MARGIN_FRACTION * remaining)
  return max(_MIN_RANK_TIMEOUT_S, remaining - margin)
