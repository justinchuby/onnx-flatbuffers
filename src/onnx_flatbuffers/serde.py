"""ONNX IR serialization using the modified ONNX FlatBuffers schema."""

from __future__ import annotations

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

_IDENTIFIER = b"OFBS"
_RAW64_SLOT = 9
_U64 = struct.Struct("<Q")
_CHUNK_SIZE = 8 * 1024 * 1024
_TABLES = {
    "onnx.TypeProto": "TypeInfo",
    "onnx.TensorShapeProto": "Shape",
    "onnx.TypeProto.Tensor": "TensorType",
    "onnx.TypeProto.SparseTensor": "SparseTensorType",
    "onnx.TypeProto.Sequence": "SequenceType",
    "onnx.TypeProto.Optional": "OptionalType",
    "onnx.TypeProto.Map": "MapType",
}
_VECTOR_SCALARS = {Field.TYPE_FLOAT: "Float32", Field.TYPE_INT64: "Int64"}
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
    "Tensor": {"DataType": 3, "DataLocation": 7},
    "TensorType": {"ElemType": 0},
    "MapType": {"KeyType": 0},
}
_ATTRIBUTE_PROTO = "onnx.FunctionProto.attribute_proto"
_ATTRIBUTE_NAMES = "onnx.FunctionProto.attribute"
_NESTED_TYPES = {
    "onnx.TypeProto.Sequence.elem_type",
    "onnx.TypeProto.Optional.elem_type",
    "onnx.TypeProto.Map.value_type",
}
_TYPE_TAGS = {
    name: getattr(fbs.ValueType, name)
    for name in ("tensor_type", "sparse_tensor_type", "sequence_type", "optional_type", "map_type")
}
_TYPE_FIELDS = {tag: name for name, tag in _TYPE_TAGS.items()}


def _table(descriptor):
    return _TABLES.get(descriptor.full_name, descriptor.name.removesuffix("Proto"))


def _accessor(field):
    name = field.name
    if field.full_name == _ATTRIBUTE_PROTO:
        name = "attribute"
    elif name == "type_protos":
        name = "types"
    return "".join(part.capitalize() for part in name.split("_"))


def _build_table(builder, table, fields):
    raw64 = fields.pop("RawData64", None)
    if raw64 is None:
        getattr(fbs, table + "Start")(builder)
    else:
        builder.StartObject(_RAW64_SLOT + 1)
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
        external = proto.data_location == onnx.TensorProto.EXTERNAL or proto.external_data
        if external and not isinstance(builder, _PayloadBuilder):
            raise ValueError(f"Tensor {proto.name!r} is external; embed it in the IR model before saving.")
        if proto.HasField("segment"):
            raise ValueError(f"Tensor {proto.name!r} is segmented; convert it to a dense tensor before saving.")
        if external:
            fields["RawData64"] = int(proto.external_data[0].value)
            skip.update(("external_data", "data_location"))
        elif proto.data_type != onnx.TensorProto.STRING:
            raw = (
                proto.raw_data if proto.HasField("raw_data")
                else ir.serde.deserialize_tensor(proto).tobytes()
            )
            builder.Prep(16, len(raw))
            fields["RawData"] = builder.CreateByteVector(raw)
        skip.update(("raw_data", "float_data", "int32_data", "int64_data", "double_data", "uint64_data"))
    elif table == "Function":
        defaults = {attribute.name: attribute for attribute in proto.attribute_proto}
        attributes = [
            _encode(builder, defaults.pop(name, onnx.AttributeProto(name=name)))
            for name in proto.attribute
        ]
        attributes.extend(_encode(builder, attr) for attr in defaults.values())
        if attributes:
            fields["Attribute"] = _build_vector(builder, table, "Attribute", attributes)
        skip.update(("attribute", "attribute_proto"))

    for field, value in proto.ListFields():
        if field.name in skip:
            continue
        name = _accessor(field)
        if not hasattr(fbs, table + "Add" + name):
            raise ValueError(f"ONNX field {field.full_name} is not supported by the FlatBuffers schema.")
        if field.full_name in _NESTED_TYPES:
            if value.HasField("denotation"):
                raise ValueError(f"Nested type denotation in {field.full_name} cannot be represented.")
            tag, offset = _build_type(builder, value)
            if not tag:
                raise ValueError(f"Nested type in {field.full_name} has no value.")
            fields[name + "Type"], fields[name] = tag, offset
        elif field.is_repeated:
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


def _decode_type(table, name, proto, tensors):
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
    _decode(nested, value, tensors)


def _decode(table, proto, tensors):
    kind = type(table).__name__
    proto.SetInParent()
    if kind == "Model" and table.TrainingInfoLength():
        raise ValueError("onnx-ir does not represent ONNX training graphs; use open_model to inspect them.")
    if kind == "Graph" and table.SparseInitializerLength():
        raise ValueError("onnx-ir does not represent sparse initializers; convert them to dense tensors.")
    if kind == "TypeInfo":
        _decode_type(table, "Value", proto, tensors)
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
    elif kind == "Tensor" and (table.DataLocation() or table.ExternalDataLength()):
        raise ValueError("External tensor references are not supported; embed the weights in the file.")

    for field in proto.DESCRIPTOR.fields:
        if field.full_name == _ATTRIBUTE_NAMES or (kind == "Tensor" and field.name == "raw_data"):
            continue
        name = _accessor(field)
        read = getattr(table, name, None)
        if kind in ("Dimension", "SimpleShardedDim") and field.name in ("dim_value", "dim_param"):
            continue
        if kind == "TypeInfo" and field.containing_oneof:
            continue
        if read is None:
            continue
        if field.full_name in _NESTED_TYPES:
            _decode_type(table, name, getattr(proto, field.name), tensors)
        elif field.is_repeated:
            values = getattr(proto, field.name)
            for index in range(getattr(table, name + "Length")()):
                item = read(index)
                if field.full_name == _ATTRIBUTE_PROTO and not item.Type():
                    proto.attribute.append(item.Name().decode("utf-8"))
                elif field.type == Field.TYPE_MESSAGE:
                    _decode(item, values.add(), tensors)
                else:
                    values.append(item.decode("utf-8") if field.type == Field.TYPE_STRING else item)
        elif field.type == Field.TYPE_MESSAGE:
            if (item := read()) is not None:
                _decode(item, getattr(proto, field.name), tensors)
        else:
            slot = _SCALAR_SLOTS.get(kind, {}).get(name)
            if slot is not None and not table._tab.Offset(4 + 2 * slot):
                continue
            value = read()
            if value is not None:
                setattr(proto, field.name, value.decode("utf-8") if field.type == Field.TYPE_STRING else value)

    if kind == "Tensor" and proto.data_type != onnx.TensorProto.STRING:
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
        # The protobuf bridge carries only a token; its external tensor is never read.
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


def serialize(model: ir.Model) -> bytes:
    """Serialize an ONNX IR model using legacy inline vectors (under 2 GiB)."""
    builder = flatbuffers.Builder(1024)
    builder.ForceDefaults(True)
    root = _encode(builder, ir.serde.serialize_model(model))
    builder.Finish(root, file_identifier=_IDENTIFIER)
    return bytes(builder.Output())


def _materialize(table: fbs.Model) -> ir.Model:
    proto = onnx.ModelProto()
    tensors = []
    _decode(table, proto, tensors)
    model = ir.serde.deserialize_model(proto)
    _transform_tensors(
        model, lambda tensor: tensors[int(tensor.location)] if isinstance(tensor, ir.ExternalTensor) else tensor
    )
    return model


def deserialize(buffer: bytes | mmap.mmap | memoryview) -> ir.Model:
    """Materialize the IR graph, retaining views of embedded fixed-width numeric tensors."""
    return _materialize(_root(buffer))


def _root(buffer):
    if len(buffer) < 8 or buffer[4:8] != _IDENTIFIER:
        raise ValueError("Not an OFBS ONNX FlatBuffers model (missing OFBS identifier).")
    offset = struct.unpack_from("<I", buffer)[0]
    if not 8 <= offset <= len(buffer) - 4:
        raise ValueError("Invalid OFBS root table offset.")
    return fbs.Model.GetRootAs(buffer)


def tensor_data(tensor: fbs.Tensor) -> np.ndarray:
    """Return a zero-copy byte view of an embedded numeric tensor."""
    table = tensor._tab
    slot = table.Offset(4 + 2 * _RAW64_SLOT)
    if slot:
        if not tensor.RawDataIsNone():
            raise ValueError("Tensor has both raw_data and raw_data64 vectors.")
        field = table.Pos + slot
        relative = _U64.unpack_from(table.Bytes, field)[0]
        vector = field + relative
        if relative < 8 or vector % 8 or vector + 8 > len(table.Bytes):
            raise ValueError("Invalid FlatBuffers raw_data64 vector offset.")
        length = _U64.unpack_from(table.Bytes, vector)[0]
        if length > len(table.Bytes) - vector - 8:
            raise ValueError("FlatBuffers raw_data64 vector extends beyond the file.")
        return np.frombuffer(table.Bytes, dtype=np.uint8, count=length, offset=vector + 8)
    if tensor.RawDataIsNone():
        raise ValueError(f"Tensor {tensor.Name()!r} is missing its embedded raw data.")
    return tensor.RawDataAsNumpy()


class _PayloadBuilder(flatbuffers.Builder):
    def __init__(self):
        super().__init__(1024)
        self.fixups = []


def _payload_view(tensor):
    if isinstance(tensor, ir.Tensor) and isinstance(tensor.raw, np.ndarray):
        array = tensor.raw
        if array.flags.c_contiguous and tensor.dtype.bitwidth >= 8 and array.dtype == array.dtype.newbyteorder("<"):
            return memoryview(array.reshape(-1).view(np.uint8))
    return memoryview(tensor.tobytes())


def _write_model(model, file):
    builder = _PayloadBuilder()
    builder.ForceDefaults(True)
    payloads = []

    def store(tensor):
        if isinstance(tensor, ir.ExternalTensor):
            raise ValueError(f"Tensor {tensor.name!r} is external; embed it in the IR model before saving.")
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
        proto.external_data.add(key="location", value=str(len(payloads)))
        payloads.append(tensor)
        for key, value in tensor.metadata_props.items():
            proto.metadata_props.add(key=key, value=value)
        return ir.TensorProtoTensor(proto)

    metadata = model.clone()
    _transform_tensors(metadata, store)
    root = _encode(builder, ir.serde.serialize_model(metadata))
    builder.Finish(root, file_identifier=_IDENTIFIER)
    header = builder.Output()
    file.write(header)
    for distance, index in builder.fixups:
        field = len(header) - distance
        file.write(b"\0" * (-(file.tell() + 8) % 16))
        vector = file.tell()
        data = _payload_view(payloads[index])
        file.write(_U64.pack(len(data)))
        for start in range(0, len(data), _CHUNK_SIZE):
            file.write(data[start:start + _CHUNK_SIZE])
        end = file.tell()
        file.seek(field)
        file.write(_U64.pack(vector - field))
        file.seek(end)


def save(model: ir.Model, path: str | Path) -> None:
    """Stream native FlatBuffers vector64 payloads to a file."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            _write_model(model, file)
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
    return _materialize(open_model(path))
