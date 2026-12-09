"""ONNX IR serialization using the modified ONNX FlatBuffers schema."""

from __future__ import annotations

import io
import math
import mmap
import os
import struct
import tempfile
from pathlib import Path

import flatbuffers
import numpy as np
import onnx
import onnx_ir as ir
from google.protobuf.descriptor import FieldDescriptor as Field

from . import fbs

_IDENTIFIER = b"OFB2"
_RAW64_SLOT = 6
_U64 = struct.Struct("<Q")
_CHUNK_SIZE = 8 * 1024 * 1024
_SIDECAR = "onnx_flatbuffers.proto_fields"
_EXTERNAL_DATA = "onnx_flatbuffers.external_data"
_TABLES = {
    "onnx.TypeProto": "TypeInfo",
    "onnx.TensorShapeProto": "Shape",
    "onnx.TypeProto.Tensor": "TensorType",
    "onnx.TypeProto.SparseTensor": "SparseTensorType",
    "onnx.TypeProto.Sequence": "SequenceType",
    "onnx.TypeProto.Optional": "OptionalType",
    "onnx.TypeProto.Map": "MapType",
    "onnx.TypeProto.Opaque": "OpaqueType",
    "onnx.TensorProto.Segment": "TensorSegment",
}
_VECTOR_SCALARS = {
    Field.TYPE_FLOAT: "Float32", Field.TYPE_DOUBLE: "Float64",
    Field.TYPE_INT32: "Int32", Field.TYPE_INT64: "Int64", Field.TYPE_UINT64: "Uint64",
}
# Generated scalar getters return defaults even when a field is absent.
_SCALAR_SLOTS = {
    "Attribute": {"Type": 3, "F": 4, "I": 5},
    "DeviceConfiguration": {"NumDevices": 1},
    "IntIntListEntry": {"Key": 0},
    "Model": {"IrVersion": 0, "ModelVersion": 5},
    "NodeDeviceConfiguration": {"PipelineStage": 2},
    "OperatorSetId": {"Version": 1},
    "ShardedDim": {"Axis": 0},
    "SimpleShardedDim": {"NumShards": 1},
    "SparseTensorType": {"ElemType": 0},
    "Tensor": {"DataType": 3, "DataLocation": 8},
    "TensorSegment": {"Begin": 0, "End": 1},
    "TensorType": {"ElemType": 0},
    "MapType": {"KeyType": 0},
}
_ATTRIBUTE_PROTO = "onnx.FunctionProto.attribute_proto"
_ATTRIBUTE_NAMES = "onnx.FunctionProto.attribute"
_TYPE_TAGS = {
    name: getattr(fbs.ValueType, name)
    for name in ("tensor_type", "sparse_tensor_type", "sequence_type", "optional_type", "map_type", "opaque_type")
}
_TYPE_FIELDS = {tag: name for name, tag in _TYPE_TAGS.items()}


def _table(descriptor):
    return _TABLES.get(descriptor.full_name, descriptor.name.removesuffix("Proto"))


def _accessor(field):
    name = field.name
    if field.full_name == _ATTRIBUTE_PROTO:
        name = "attribute"
    elif field.full_name == _ATTRIBUTE_NAMES:
        name = "attribute_names"
    elif name == "type_protos":
        name = "types"
    return "".join(part.capitalize() for part in name.split("_"))


def _build_table(builder, table, fields):
    raw64 = fields.pop("RawData64", None)
    if raw64 is None:
        getattr(fbs, table + "Start")(builder)
    else:
        fbs.TensorStart(builder)
        # Reserve the native uoffset64 field, then fix it up after streaming the vector.
        builder.PrependUint64Slot(_RAW64_SLOT, 1, 0)
        builder.fixups.append((builder.Offset(), raw64))
    for name, value in fields.items():
        getattr(fbs, table + "Add" + name)(builder, value)
    return getattr(fbs, table + "End")(builder)


def _build_vector(builder, table, name, values, scalar=None):
    getattr(fbs, table + "Start" + name + "Vector")(builder, len(values))
    prepend = (
        builder.PrependUOffsetTRelative if scalar is None else getattr(builder, "Prepend" + scalar)
    )
    for value in reversed(values):
        prepend(value)
    return builder.EndVector()


def _build_type(builder, proto):
    name = proto.WhichOneof("value")
    if name is None:
        return 0, 0
    if name not in _TYPE_TAGS:
        raise ValueError(f"ONNX type {name!r} is not supported by the FlatBuffers schema.")
    return _TYPE_TAGS[name], _encode(builder, getattr(proto, name))


def _encode(builder, proto):
    table = _table(proto.DESCRIPTOR)
    fields = {}
    skip = set()
    if table == "TypeInfo":
        tag, value = _build_type(builder, proto)
        if tag:
            fields.update(ValueType=tag, Value=value)
        skip.update(field.name for field in proto.DESCRIPTOR.oneofs_by_name["value"].fields)
    elif table in ("Dimension", "SimpleShardedDim"):
        field = "Value" if table == "Dimension" else "Dim"
        if proto.HasField("dim_value"):
            fields[field] = _build_table(
                builder, "DimensionValue", {"DimType": 1, "DimValue": proto.dim_value}
            )
        elif proto.HasField("dim_param"):
            fields[field] = _build_table(
                builder, "DimensionValue", {"DimType": 2, "DimParam": builder.CreateString(proto.dim_param)}
            )
        skip.update(("dim_value", "dim_param"))
    elif table == "Tensor":
        if (
            builder.ir_tokens and len(proto.external_data) == 1
            and proto.external_data[0].key == "_ofb_payload"
        ):
            fields["RawData64"] = int(proto.external_data[0].value)
            skip.update(("external_data", "data_location"))
        elif proto.HasField("raw_data"):
            fields["RawData64"] = len(builder.payloads)
            builder.payloads.append(proto.raw_data)
            skip.add("raw_data")

    for field, value in proto.ListFields():
        if field.name in skip:
            continue
        name = _accessor(field)
        if not hasattr(fbs, table + "Add" + name):
            raise ValueError(f"ONNX field {field.full_name} is not supported by the FlatBuffers schema.")
        if field.is_repeated:
            if field.type == Field.TYPE_MESSAGE:
                values = [_encode(builder, item) for item in value]
            elif field.type in (Field.TYPE_STRING, Field.TYPE_BYTES):
                values = [builder.CreateString(item) for item in value]
            else:
                values = value
            fields[name] = _build_vector(builder, table, name, values, _VECTOR_SCALARS.get(field.type))
        elif field.type == Field.TYPE_MESSAGE:
            fields[name] = _encode(builder, value)
        elif field.type in (Field.TYPE_STRING, Field.TYPE_BYTES):
            fields[name] = builder.CreateString(value)
        else:
            fields[name] = value
    return _build_table(builder, table, fields)


def _decode_type(table, name, proto, tensors, base_dir):
    tag = getattr(table, name + "Type")()
    if not tag:
        return
    field = _TYPE_FIELDS.get(tag)
    if field is None:
        raise ValueError(f"Unknown FlatBuffers ONNX type tag {tag}.")
    value = getattr(proto, field)
    union = getattr(table, name)()
    if union is None:
        raise ValueError(f"Missing FlatBuffers ONNX type payload for {field}.")
    nested = getattr(fbs, _table(value.DESCRIPTOR))()
    nested.Init(union.Bytes, union.Pos)
    _decode(nested, value, tensors, base_dir)


def _decode(table, proto, tensors, base_dir):
    kind = type(table).__name__
    proto.SetInParent()
    if kind == "Model" and table.TrainingInfoLength() and tensors is not None:
        raise ValueError("onnx-ir does not represent ONNX training graphs; use load_proto instead.")
    if kind == "TypeInfo":
        _decode_type(table, "Value", proto, tensors, base_dir)
    elif kind in ("Dimension", "SimpleShardedDim"):
        value = table.Value() if kind == "Dimension" else table.Dim()
        if value is not None:
            tag = value.DimType()
            if tag == 1:
                proto.dim_value = value.DimValue()
            elif tag == 2:
                proto.dim_param = value.DimParam().decode("utf-8")
            elif tag:
                raise ValueError(f"Unknown FlatBuffers ONNX dimension tag {tag}.")

    for field in proto.DESCRIPTOR.fields:
        name = _accessor(field)
        read = getattr(table, name, None)
        if kind in ("Dimension", "SimpleShardedDim") and field.name in ("dim_value", "dim_param"):
            continue
        if kind == "TypeInfo" and field.containing_oneof:
            continue
        if read is None:
            continue
        if field.is_repeated:
            values = getattr(proto, field.name)
            for index in range(getattr(table, name + "Length")()):
                item = read(index)
                if (
                    field.full_name == _ATTRIBUTE_PROTO
                    and not item.Type() and not table.AttributeNamesLength()
                    and not item._tab.Offset(10)
                ):
                    proto.attribute.append(item.Name().decode("utf-8"))
                elif field.type == Field.TYPE_MESSAGE:
                    _decode(item, values.add(), tensors, base_dir)
                else:
                    values.append(item.decode("utf-8") if field.type == Field.TYPE_STRING else item)
        elif field.type == Field.TYPE_MESSAGE:
            if (item := read()) is not None:
                _decode(item, getattr(proto, field.name), tensors, base_dir)
        else:
            slot = _SCALAR_SLOTS.get(kind, {}).get(name)
            if slot is not None and not table._tab.Offset(4 + 2 * slot):
                continue
            value = read()
            if value is not None:
                setattr(proto, field.name, value.decode("utf-8") if field.type == Field.TYPE_STRING else value)

    if kind != "Tensor":
        return
    has_raw = bool(table._tab.Offset(4 + 2 * _RAW64_SLOT))
    if tensors is None:
        if has_raw:
            proto.raw_data = tensor_data(table).tobytes()
        return
    if has_raw and proto.HasField("segment"):
        proto.raw_data = tensor_data(table).tobytes()
        return
    if proto.data_location == onnx.TensorProto.EXTERNAL:
        if table._tab.Offset(4 + 2 * _RAW64_SLOT) or proto.string_data:
            raise ValueError(f"External tensor {proto.name!r} also contains embedded data.")
        if not any(entry.key == "location" and entry.value for entry in proto.external_data):
            raise ValueError(f"External tensor {proto.name!r} is missing its sidecar location.")
        tensor = ir.serde.deserialize_tensor(proto, base_path=base_dir)
        tensor.meta[_EXTERNAL_DATA] = tuple(
            (entry.key, entry.value) for entry in proto.external_data
            if entry.key not in {"location", "offset", "length"}
        )
        tensors.append(tensor)
    elif proto.external_data:
        raise ValueError(f"Tensor {proto.name!r} has external data without EXTERNAL data location.")
    elif proto.data_type != onnx.TensorProto.STRING and has_raw and not proto.HasField("segment"):
        raw = tensor_data(table)
        dtype = ir.DataType(proto.data_type)
        dims = tuple(proto.dims)
        if any(dim < 0 for dim in dims) or raw.size != (math.prod(dims) * dtype.bitwidth + 7) // 8:
            raise ValueError(f"Tensor {proto.name!r} has invalid dimensions or embedded byte length.")
        if dtype.bitwidth < 8:
            # ONNX stores sub-byte values packed; NumPy uses one byte per element.
            proto.raw_data = raw.tobytes()
            return
        array = raw.view(np.dtype(dtype.numpy()).newbyteorder("<")).reshape(dims)
        array.setflags(write=False)
        tensors.append(
            ir.Tensor(
                array, dtype, name=proto.name if proto.HasField("name") else None,
                doc_string=proto.doc_string if proto.HasField("doc_string") else None,
                metadata_props={entry.key: entry.value for entry in proto.metadata_props},
            )
        )
    else:
        return
    # Use a temporary reference for every out-of-protobuf tensor.
    proto.ClearField("external_data")
    proto.data_location = onnx.TensorProto.EXTERNAL
    proto.external_data.add(key="location", value=str(len(tensors) - 1))


def _transform_tensors(model, transform):
    def attributes(attrs):
        for name, attr in attrs.items():
            if attr.is_ref():
                continue
            if attr.type == ir.AttributeType.TENSOR:
                value = transform(attr.value)
            elif attr.type == ir.AttributeType.TENSORS:
                value = tuple(transform(tensor) for tensor in attr.value)
            elif attr.type == ir.AttributeType.GRAPH:
                graph(attr.value)
                continue
            elif attr.type == ir.AttributeType.GRAPHS:
                for subgraph in attr.value:
                    graph(subgraph)
                continue
            else:
                continue
            attrs[name] = ir.Attr(name, attr.type, value, doc_string=attr.doc_string)

    def graph(g):
        for value in g.initializers.values():
            value.const_value = transform(value.const_value)
        for node in g:
            attributes(node.attributes)

    graph(model.graph)
    for function in model.functions.values():
        graph(function.graph)
        attributes(function.attributes)


def _prepare_ir_sidecar(proto, tensors):
    """Keep unsupported ONNX fields out of ir-py without losing them on save."""
    patches = []

    def unsupported_type(type_proto):
        kind = type_proto.WhichOneof("value")
        if kind in ("map_type", "opaque_type"):
            return True
        if kind in ("sequence_type", "optional_type"):
            return unsupported_type(getattr(type_proto, kind).elem_type)
        return False

    def snapshot(message):
        result = type(message)()
        result.CopyFrom(message)

        def restore(current):
            if isinstance(current, onnx.TensorProto) and current.data_location == onnx.TensorProto.EXTERNAL:
                location = next(entry.value for entry in current.external_data if entry.key == "location")
                current.CopyFrom(_tensor_proto(tensors[int(location)]))
                return
            for field, value in current.ListFields():
                if field.type == Field.TYPE_MESSAGE:
                    for child in value if field.is_repeated else (value,):
                        restore(child)

        restore(result)
        return result

    def visit(message, path):
        if isinstance(message, onnx.GraphProto):
            declared = {value.name for value in message.input}
            unsupported = [
                (sparse.values.name, sparse.values.data_type, sparse.dims, "sparse_tensor_type")
                for sparse in message.sparse_initializer
            ]
            unsupported.extend(
                (tensor.name, tensor.data_type, tensor.dims, "tensor_type")
                for tensor in message.initializer if tensor.HasField("segment")
            )
            for name, dtype, dims, kind in unsupported:
                if name not in declared:
                    placeholder = message.input.add(name=name)
                    type_ = getattr(placeholder.type, kind)
                    type_.elem_type = dtype
                    type_.shape.SetInParent()
                    for dim in dims:
                        type_.shape.dim.add(dim_value=dim)
                    patches.append((path, "input", 0, snapshot(placeholder), None))
                    declared.add(name)
        for field, value in message.ListFields():
            if field.type != Field.TYPE_MESSAGE:
                continue
            if not field.is_repeated:
                visit(value, (*path, (field.name, None, None)))
                continue
            removed = []
            for index, item in enumerate(value):
                if field.name == "sparse_initializer" or (
                    isinstance(item, onnx.TensorProto) and item.HasField("segment")
                ) or (
                    isinstance(item, onnx.AttributeProto)
                    and (
                        item.type in (onnx.AttributeProto.SPARSE_TENSOR, onnx.AttributeProto.SPARSE_TENSORS)
                        or (item.HasField("t") and item.t.HasField("segment"))
                        or any(tensor.HasField("segment") for tensor in item.tensors)
                        or (item.HasField("tp") and unsupported_type(item.tp))
                        or any(unsupported_type(type_) for type_ in item.type_protos)
                    )
                ) or (
                    isinstance(item, onnx.ValueInfoProto)
                    and item.HasField("type") and unsupported_type(item.type)
                    and field.name == "value_info"
                ):
                    removed.append((index, snapshot(item)))
                    continue
                if isinstance(item, onnx.ValueInfoProto) and item.HasField("type") and unsupported_type(item.type):
                    patches.append((path, field.name, index, snapshot(item), True))
                    item.ClearField("type")
                else:
                    visit(item, (*path, (field.name, index - len(removed), _proto_identity(item))))
            for index, item in reversed(removed):
                del value[index]
            patches.extend((path, field.name, index, item, False) for index, item in removed)

    visit(proto, ())
    return patches


def _proto_identity(message):
    identity = tuple(
        (name, getattr(message, name))
        for name in ("name", "domain", "overload", "op_type")
        if name in message.DESCRIPTOR.fields_by_name
    )
    if isinstance(message, onnx.NodeProto):
        identity += (("output", tuple(message.output)),)
    return identity


def _apply_ir_sidecar(proto, patches):
    for path, field, index, item, replace_type in sorted(patches, key=lambda patch: -len(patch[0])):
        parent = proto
        for child_field, child_index, identity in path:
            child = getattr(parent, child_field)
            if child_index is None:
                parent = child
                continue
            if child_index < len(child) and _proto_identity(child[child_index]) == identity:
                parent = child[child_index]
                continue
            matches = [entry for entry in child if _proto_identity(entry) == identity]
            if len(matches) != 1:
                raise ValueError(f"Cannot restore preserved ONNX field {field!r}: its original owner changed.")
            parent = matches[0]
        target = getattr(parent, field)
        if replace_type is None:
            for index, value in enumerate(target):
                if value.name == item.name:
                    del target[index]
                    break
        elif replace_type:
            matching = next((entry for entry in target if entry.name == item.name), None)
            if matching is None:
                raise ValueError(f"Cannot restore preserved ONNX type for removed value {item.name!r}.")
            if not matching.HasField("type"):
                matching.type.CopyFrom(item.type)
        else:
            name = getattr(item, "name", None)
            if name and any(getattr(entry, "name", None) == name for entry in target):
                raise ValueError(f"Cannot restore preserved ONNX field {field!r}: duplicate name {name!r}.")
            target.insert(min(index, len(target)), item)


def serialize(model: ir.Model) -> bytes:
    """Serialize an ONNX IR model with native 64-bit tensor vectors to bytes."""
    stream = io.BytesIO()
    _write_model(model, stream)
    return stream.getvalue()


def _materialize(table: fbs.Model, base_dir: str | Path) -> ir.Model:
    proto = onnx.ModelProto()
    tensors = []
    _decode(table, proto, tensors, base_dir)
    patches = _prepare_ir_sidecar(proto, tensors)
    model = ir.serde.deserialize_model(proto)
    # Upstream serde applies function value_info to node outputs, but not to inputs.
    for function_proto in proto.functions:
        key = (function_proto.domain, function_proto.name, function_proto.overload)
        inputs = {value.name: value for value in model.functions[key].inputs}
        for info in function_proto.value_info:
            if info.name in inputs:
                ir.serde.deserialize_value_info_proto(info, inputs[info.name])
    _transform_tensors(
        model, lambda tensor: tensors[int(tensor.location)] if isinstance(tensor, ir.ExternalTensor) else tensor
    )
    if patches:
        model.meta[_SIDECAR] = patches
    return model


def deserialize(buffer: bytes | mmap.mmap | memoryview, *, base_dir: str | Path = "") -> ir.Model:
    """Materialize the IR graph, retaining views of embedded fixed-width numeric tensors."""
    return _materialize(_root(buffer), base_dir)


def deserialize_proto(buffer: bytes | mmap.mmap | memoryview) -> onnx.ModelProto:
    """Read a complete ONNX proto, copying embedded bytes into protobuf."""
    proto = onnx.ModelProto()
    _decode(_root(buffer), proto, None, "")
    return proto


def _root(buffer):
    if len(buffer) < 8 or buffer[4:8] != _IDENTIFIER:
        raise ValueError("Not a native ONNX FlatBuffers model (missing OFB2 identifier).")
    offset = struct.unpack_from("<I", buffer)[0]
    if not 8 <= offset <= len(buffer) - 4:
        raise ValueError("Invalid OFB2 root table offset.")
    return fbs.Model.GetRootAs(buffer)


def tensor_data(tensor: fbs.Tensor) -> np.ndarray:
    """Return a zero-copy byte view of an embedded numeric tensor."""
    table = tensor._tab
    slot = table.Offset(4 + 2 * _RAW64_SLOT)
    if not slot:
        raise ValueError(f"Tensor {tensor.Name()!r} is missing its embedded raw data.")
    field = table.Pos + slot
    relative = _U64.unpack_from(table.Bytes, field)[0]
    vector = field + relative
    if relative < 8 or vector % 8 or vector + 8 > len(table.Bytes):
        raise ValueError("Invalid FlatBuffers raw_data64 vector offset.")
    length = _U64.unpack_from(table.Bytes, vector)[0]
    if length > len(table.Bytes) - vector - 8:
        raise ValueError("FlatBuffers raw_data64 vector extends beyond the file.")
    return np.frombuffer(table.Bytes, dtype=np.uint8, count=length, offset=vector + 8)


class _PayloadBuilder(flatbuffers.Builder):
    def __init__(self, *, ir_tokens=False):
        super().__init__(1024)
        self.fixups = []
        self.payloads = []
        self.ir_tokens = ir_tokens


def _tensor_proto(tensor):
    proto = ir.serde.serialize_tensor(tensor)
    if isinstance(tensor, ir.ExternalTensor):
        for key, value in tensor.meta.get(_EXTERNAL_DATA, ()):
            proto.external_data.add(key=key, value=value)
    return proto


def _payload_view(tensor):
    if isinstance(tensor, ir.Tensor) and isinstance(tensor.raw, np.ndarray):
        array = tensor.raw
        if array.flags.c_contiguous and tensor.dtype.bitwidth >= 8 and array.dtype == array.dtype.newbyteorder("<"):
            return memoryview(array.reshape(-1).view(np.uint8))
    return memoryview(tensor.tobytes())


def _write_model(model, file):
    builder = _PayloadBuilder(ir_tokens=True)
    builder.ForceDefaults(True)

    def store(tensor):
        if isinstance(tensor, ir.ExternalTensor):
            return ir.TensorProtoTensor(_tensor_proto(tensor))
        if tensor.dtype == ir.DataType.STRING:
            return tensor
        if isinstance(tensor, ir.TensorProtoTensor) and tensor.raw.HasField("segment"):
            raise ValueError(f"Tensor {tensor.name!r} is segmented; convert it to a dense tensor before saving.")
        proto = onnx.TensorProto(
            dims=tensor.shape.numpy(), data_type=tensor.dtype.value, data_location=onnx.TensorProto.EXTERNAL
        )
        if tensor.name is not None:
            proto.name = tensor.name
        if tensor.doc_string is not None:
            proto.doc_string = tensor.doc_string
        # The protobuf bridge carries only a token, never a tensor payload.
        proto.external_data.add(key="_ofb_payload", value=str(len(builder.payloads)))
        builder.payloads.append(tensor)
        for key, value in tensor.metadata_props.items():
            proto.metadata_props.add(key=key, value=value)
        return ir.TensorProtoTensor(proto)

    metadata = model.clone()
    for function in metadata.functions.values():
        if function.graph.initializers:
            raise ValueError(f"Function {function.name!r} has initializers; use Constant nodes instead.")
    _transform_tensors(metadata, store)
    proto = ir.serde.serialize_model(metadata)
    if metadata.model_version is not None:
        proto.model_version = metadata.model_version
    _apply_ir_sidecar(proto, model.meta.get(_SIDECAR, ()))
    _write_proto(proto, file, builder)


def _write_proto(proto, file, builder):
    root = _encode(builder, proto)
    builder.Finish(root, file_identifier=_IDENTIFIER)
    header = builder.Output()
    file.write(header)
    for distance, index in builder.fixups:
        field = len(header) - distance
        file.write(b"\0" * (-(file.tell() + 8) % 16))
        vector = file.tell()
        payload = builder.payloads[index]
        data = memoryview(payload) if isinstance(payload, bytes) else _payload_view(payload)
        file.write(_U64.pack(len(data)))
        for start in range(0, len(data), _CHUNK_SIZE):
            file.write(data[start:start + _CHUNK_SIZE])
        end = file.tell()
        file.seek(field)
        file.write(_U64.pack(vector - field))
        file.seek(end)


def _write_model_proto(proto, file):
    builder = _PayloadBuilder()
    builder.ForceDefaults(True)
    _write_proto(proto, file, builder)


def serialize_proto(proto: onnx.ModelProto) -> bytes:
    """Serialize ONNX protobuf fields without passing through ONNX IR."""
    stream = io.BytesIO()
    _write_model_proto(proto, stream)
    return stream.getvalue()


def save(model: ir.Model, path: str | Path) -> None:
    """Stream native FlatBuffers vector64 payloads to a file."""
    _save(path, lambda file: _write_model(model, file))


def save_proto(proto: onnx.ModelProto, path: str | Path) -> None:
    """Write an ONNX protobuf model without passing through ONNX IR."""
    _save(path, lambda file: _write_model_proto(proto, file))


def _save(path, write):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            write(file)
            file.close()
            os.replace(temporary, path)
        finally:
            file.close()
            temporary.unlink(missing_ok=True)


def open_model(path: str | Path) -> fbs.Model:
    """Open a read-only mapped FlatBuffers table without constructing an IR graph."""
    with Path(path).open("rb") as file:
        if not file.read(1):
            raise ValueError("Cannot map an empty ONNX FlatBuffers file.")
        mapping = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        return _root(mapping)
    except ValueError:
        mapping.close()
        raise


def load(path: str | Path) -> ir.Model:
    """Load an IR model whose fixed-width numeric tensors retain the read-only mapping."""
    return _materialize(open_model(path), Path(path).absolute().parent)


def load_proto(path: str | Path) -> onnx.ModelProto:
    """Read the model as protobuf; embedded contents are copied."""
    return deserialize_proto(open_model(path)._tab.Bytes)
