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

"""Protobuf classes for the ProfilerService RPCs that the profiler proxy routes.

The proxy forwards profiler requests to the profiler server of every local
rank. It declares only the fields that it reads or rewrites. Every other field
of a request travels through the proxy as an unknown field, so the field
numbers below must match profiler_service.proto and profiler_options.proto
exactly.
"""

from __future__ import annotations

import dataclasses
import threading
import types
from typing import Any

PROFILE_METHOD = "/tensorflow.ProfilerService/Profile"
START_CONTINUOUS_PROFILING_METHOD = (
    "/tensorflow.ProfilerService/StartContinuousProfiling"
)
GET_SNAPSHOT_METHOD = "/tensorflow.ProfilerService/GetSnapshot"
STOP_CONTINUOUS_PROFILING_METHOD = (
    "/tensorflow.ProfilerService/StopContinuousProfiling"
)

_PACKAGE = "tensorflow"


@dataclasses.dataclass(frozen=True)
class _Field:
  """One declared field of a profiler message.

  Attributes:
    name: Field name.
    number: Field number in the profiler proto.
    type_name: Scalar type ("string", "uint64", "bytes" or "bool"), or the name
      of a declared message.
    repeated: Whether the field is repeated.
  """

  name: str
  number: int
  type_name: str
  repeated: bool = False


# The declared messages and their fields, in declaration order.
_MESSAGES = (
    (
        "ProfileOptions",
        (
            _Field("session_id", 14, "string"),
            _Field("override_hostname", 15, "string"),
        ),
    ),
    (
        "ProfileRequest",
        (
            _Field("duration_ms", 1, "uint64"),
            _Field("max_events", 2, "uint64"),
            _Field("tools", 3, "string", repeated=True),
            _Field("opts", 4, "ProfileOptions"),
            _Field("repository_root", 5, "string"),
            _Field("session_id", 6, "string"),
            _Field("host_name", 7, "string"),
        ),
    ),
    (
        "ProfileToolData",
        (
            _Field("name", 1, "string"),
            _Field("data", 2, "bytes"),
        ),
    ),
    (
        "ProfileResponse",
        (
            _Field("tool_data", 6, "ProfileToolData", repeated=True),
            _Field("empty_trace", 7, "bool"),
        ),
    ),
    (
        "GetSnapshotRequest",
        (_Field("snapshot_session_id", 1, "string"),),
    ),
)

_cached_pb2 = None
_cached_pb2_lock = threading.Lock()


def _build_profiler_service_pb2() -> Any:
  """Builds the protobuf classes of the declared messages.

  Returns:
    A namespace with one message class per message that the proxy parses or
    creates.
  """
  from google.protobuf import descriptor_pb2  # pylint: disable=g-import-not-at-top
  from google.protobuf import descriptor_pool  # pylint: disable=g-import-not-at-top
  from google.protobuf import message_factory  # pylint: disable=g-import-not-at-top

  file_descriptor_proto_cls = getattr(descriptor_pb2, "FileDescriptorProto")
  field_descriptor_proto_cls = getattr(descriptor_pb2, "FieldDescriptorProto")
  scalar_types = {
      "string": field_descriptor_proto_cls.TYPE_STRING,
      "uint64": field_descriptor_proto_cls.TYPE_UINT64,
      "bytes": field_descriptor_proto_cls.TYPE_BYTES,
      "bool": field_descriptor_proto_cls.TYPE_BOOL,
  }

  file_proto = file_descriptor_proto_cls()
  file_proto.name = "profiler_service.proto"
  file_proto.package = _PACKAGE
  for message_name, fields in _MESSAGES:
    message = file_proto.message_type.add()
    message.name = message_name
    for declared in fields:
      field = message.field.add()
      field.name = declared.name
      field.number = declared.number
      scalar_type = scalar_types.get(declared.type_name)
      if scalar_type is None:
        field.type = field_descriptor_proto_cls.TYPE_MESSAGE
        field.type_name = f"{_PACKAGE}.{declared.type_name}"
      else:
        field.type = scalar_type
      if declared.repeated:
        field.label = field_descriptor_proto_cls.LABEL_REPEATED

  pool = descriptor_pool.DescriptorPool()
  pool.Add(file_proto)

  def get_message_class(name: str) -> Any:
    return message_factory.GetMessageClass(
        pool.FindMessageTypeByName(f"{_PACKAGE}.{name}")
    )

  return types.SimpleNamespace(
      ProfileRequest=get_message_class("ProfileRequest"),
      ProfileResponse=get_message_class("ProfileResponse"),
      GetSnapshotRequest=get_message_class("GetSnapshotRequest"),
  )


def get_profiler_service_pb2() -> Any:
  """Returns the protobuf classes for the ProfilerService RPCs.

  The classes are built on first use. Messages of two separate builds cannot
  be mixed, so the lock makes every thread get the same build.

  Returns:
    A namespace with one message class per message that the proxy parses or
    creates.
  """
  global _cached_pb2
  if _cached_pb2 is None:
    with _cached_pb2_lock:
      if _cached_pb2 is None:
        _cached_pb2 = _build_profiler_service_pb2()
  return _cached_pb2
