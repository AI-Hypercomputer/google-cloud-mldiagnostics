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

"""Utility functions for working with libtpu metrics."""

import ctypes
from importlib import metadata
import logging
import os
import sys

logger = logging.getLogger(__name__)

libtpu_sdk = None
_monitoring_module = None
_initialized = False


def _is_malloc_interposed() -> bool:
  """Returns whether a library loaded with LD_PRELOAD replaces `malloc`.

  A preloaded allocator such as tcmalloc or jemalloc owns the heap of the whole
  process. A library loaded with RTLD_DEEPBIND still binds to the C library's
  `free`, so it corrupts the heap when it frees memory that the preloaded
  allocator handed out.
  """
  preloaded_libraries = (
      os.environ.get("LD_PRELOAD", "").replace(":", " ").split()
  )
  if not preloaded_libraries:
    return False
  try:
    libc_malloc = ctypes.cast(ctypes.CDLL("libc.so.6").malloc, ctypes.c_void_p)
  except (OSError, AttributeError):
    # No glibc to compare against, so keep the default flags.
    return False
  # Look `malloc` up in each preloaded library rather than process-wide: a
  # non-PIE interpreter answers the process-wide lookup with its own PLT entry,
  # which never equals the C library's address.
  for library in preloaded_libraries:
    try:
      # RTLD_NOLOAD only returns a library that is already loaded, so an entry
      # that the dynamic linker skipped is not loaded here either.
      handle = ctypes.CDLL(library, mode=os.RTLD_NOLOAD | os.RTLD_NOW)
      library_malloc = ctypes.cast(handle.malloc, ctypes.c_void_p)
    except (OSError, AttributeError):
      continue
    # A library without its own `malloc` resolves to the C library's.
    if library_malloc.value != libc_malloc.value:
      return True
  return False


def _initialize():
  """Initializes libtpu sdk and monitoring module."""
  global libtpu_sdk, _monitoring_module, _initialized
  if _initialized:
    return

  if os.environ.get("MLRUN_SKIP_LIBTPU", "False").lower() == "true":
    _initialized = True
    libtpu_sdk = None
    _monitoring_module = None
    logger.info("Skipping libtpu initialization due to MLRUN_SKIP_LIBTPU.")
    return

  _initialized = True

  old_flags = sys.getdlopenflags()
  try:
    # RTLD_DEEPBIND keeps libtpu.sdk on its own copy of protobuf. Without it,
    # libtpu.sdk registers its descriptors with the copy that an already
    # imported TensorFlow exports, and the process aborts. With it, libtpu.sdk
    # calls the C library's free() even when a preloaded allocator owns the
    # heap, and the process aborts at exit. So drop it only when an allocator
    # is preloaded and TensorFlow is not imported; a process with both still
    # aborts at exit.
    deepbind = getattr(os, "RTLD_DEEPBIND", 0)
    if (
        deepbind
        and "tensorflow" not in sys.modules
        and _is_malloc_interposed()
    ):
      logger.info(
          "LD_PRELOAD replaces malloc; importing libtpu.sdk without"
          " RTLD_DEEPBIND."
      )
      deepbind = 0
    sys.setdlopenflags(old_flags | os.RTLD_LOCAL | deepbind)
    # pylint: disable=g-import-not-at-top
    from libtpu import sdk as libtpu_sdk_imported  # pyrefly: ignore[missing-import]

    libtpu_sdk = libtpu_sdk_imported
    if hasattr(libtpu_sdk, "tpumonitoring"):
      _monitoring_module = libtpu_sdk.tpumonitoring
    elif hasattr(libtpu_sdk, "monitoring"):
      _monitoring_module = libtpu_sdk.monitoring
    else:
      _monitoring_module = None
  except Exception as e:  # pylint: disable=broad-exception-caught
    libtpu_sdk = None
    _monitoring_module = None
    logger.warning(
        "LibTPU metrics are not available or failed to initialize: %s", e
    )
  finally:
    sys.setdlopenflags(old_flags)


def get_libtpu_version() -> str:
  """Returns libtpu version if available, otherwise 'n/a'."""
  try:
    return metadata.version("libtpu")
  except metadata.PackageNotFoundError:
    try:
      return metadata.version("libtpu-nightly")
    except metadata.PackageNotFoundError:
      pass

  if not _initialized:
    _initialize()
  if not libtpu_sdk:
    return "n/a"
  return "n/a"



def get_tpu_duty_cycle() -> list[float] | None:
  """Returns the TPU duty cycle from libtpu sdk."""
  if not _initialized:
    _initialize()
  if not _monitoring_module:
    return None
  try:
    tpu_duty_cycle_str = _monitoring_module.get_metric("duty_cycle_pct").data()
    tpu_duty_cycle = [float(value) for value in tpu_duty_cycle_str]
    return tpu_duty_cycle
  except Exception as e:  # pylint: disable=broad-exception-caught
    logger.warning("Failed to get TPU duty cycle: %s", e)
    return None


def get_tpu_tensorcore_utilization() -> list[float] | None:
  """Returns the TPU tensorcore utilization from libtpu sdk."""
  if not _initialized:
    _initialize()
  if not _monitoring_module:
    return None
  try:
    tensorcore_util_str = _monitoring_module.get_metric(
        "tensorcore_util"
    ).data()
    tensorcore_util = [float(value) for value in tensorcore_util_str]
    return tensorcore_util
  except Exception as e:  # pylint: disable=broad-exception-caught
    logger.warning("Failed to get TPU tensorcore utilization: %s", e)
    return None


def get_hbm_utilization() -> list[float] | None:
  """Returns the HBM utilization from libtpu sdk."""
  if not _initialized:
    _initialize()
  if not _monitoring_module:
    return None
  try:
    hbm_capacity_usage = _monitoring_module.get_metric(
        "hbm_capacity_usage"
    ).data()
    hbm_capacity_total = _monitoring_module.get_metric(
        "hbm_capacity_total"
    ).data()
    hbm_utilization = [
        int(usage) / int(total) * 100.0 if int(total) > 0 else 0.0
        for usage, total in zip(hbm_capacity_usage, hbm_capacity_total)
    ]
    return hbm_utilization
  except Exception as e:  # pylint: disable=broad-exception-caught
    logger.warning("Failed to get HBM utilization: %s", e)
    return None
