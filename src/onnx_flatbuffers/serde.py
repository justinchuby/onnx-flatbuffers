"""Direct ONNX IR serialization with native FlatBuffers vector64 payloads."""

from __future__ import annotations

import io
import math
import mmap
import os
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

import flatbuffers
import numpy as np
import onnx_ir as ir

from . import fbs

_IDENTIFIER = b"OFB3"
_RAW64_SLOT = 6
_U64 = struct.Struct("<Q")
_CHUNK_SIZE = 8 * 1024 * 1024
_QUANTIZATION = "quant_parameter_tensor_names"
_OPAQUE_TYPE = getattr(ir, "OpaqueType", None)
_MAP_KEY_TYPES = frozenset(
    (
        ir.DataType.STRING,
        ir.DataType.INT8,
        ir.DataType.INT16,
        ir.DataType.INT32,
        ir.DataType.INT64,
        ir.DataType.UINT8,
        ir.DataType.UINT16,
        ir.DataType.UINT32,
        ir.DataType.UINT64,
    )
)
_ATTRIBUTE_FIELDS = {
    ir.AttributeType.FLOAT: "F",
    ir.AttributeType.INT: "I",
    ir.AttributeType.STRING: "S",
    ir.AttributeType.TENSOR: "T",
    ir.AttributeType.GRAPH: "G",
    ir.AttributeType.FLOATS: "Floats",
    ir.AttributeType.INTS: "Ints",
    ir.AttributeType.STRINGS: "Strings",
    ir.AttributeType.TENSORS: "Tensors",
    ir.AttributeType.GRAPHS: "Graphs",
    ir.AttributeType.SPARSE_TENSOR: "SparseTensor",
    ir.AttributeType.SPARSE_TENSORS: "SparseTensors",
    ir.AttributeType.TYPE_PROTO: "Tp",
    ir.AttributeType.TYPE_PROTOS: "Types",
}


@dataclass
class _SparseTensor:
    values: ir.TensorProtocol
    indices: ir.TensorProtocol
    dims: tuple[int, ...]


@dataclass
class MapType:
    """ONNX map type for direct FlatBuffers serde; upstream IR has no concrete map type."""

    key_type: ir.DataType
    value_type: ir.TypeProtocol
    denotation: str | None = None

    @property
    def elem_type(self) -> ir.TypeProtocol:
        return self.value_type

    @property
    def dtype(self) -> None:
        return None


def _map_key_type(key_type):
    key_type = ir.DataType(key_type)
    if key_type not in _MAP_KEY_TYPES:
        raise ValueError(
            f"Invalid ONNX map key type {key_type!r}; use a string or integer dtype."
        )
    return key_type


class RuntimeTensor(ir.LazyTensor):
    """Named external tensor to be supplied by the consuming runtime."""

    def __init__(
        self,
        name: str,
        dtype: ir.DataType,
        shape: ir.Shape,
        *,
        doc_string: str | None = None,
        metadata_props: dict[str, str] | None = None,
    ):
        if not name:
            raise ValueError("Runtime external tensors require a nonempty name.")
        super().__init__(
            self._unresolved,
            dtype,
            shape,
            name=name,
            doc_string=doc_string,
            metadata_props=metadata_props,
        )

    def _unresolved(self):
        raise ValueError(
            f"Runtime tensor {self.name!r} has no data; supply its value in the consuming runtime."
        )


def _text(value):
    return None if value is None else value.decode("utf-8")


def _sidecar_location(location, name, *, base_dir=None):
    portable = location.replace("\\", "/")
    if (
        not portable
        or PureWindowsPath(location).anchor
        or ".." in portable.split("/")
        or ":" in portable
        or "\x00" in portable
    ):
        raise ValueError(
            f"External tensor {name!r} has invalid sidecar location {location!r}; "
            "use a relative path below the model directory without parent traversal."
        )
    if base_dir is not None:
        base = Path(base_dir).resolve()
        if not (base / portable).resolve().is_relative_to(base):
            raise ValueError(
                f"External tensor {name!r} sidecar {location!r} resolves outside "
                f"{str(base)!r}; move the sidecar under that directory."
            )
    return portable


def _string(value):
    try:
        return value.decode("utf-8")
    except UnicodeDecodeError:
        return value


def _vector(table, field):
    get = getattr(table, field)
    return tuple(get(index) for index in range(getattr(table, field + "Length")()))


def _entries(table, field="MetadataProps"):
    return {_text(entry.Key()): _text(entry.Value()) for entry in _vector(table, field)}


def _optional_scalar(table, field, slot):
    return getattr(table, field)() if table._tab.Offset(4 + 2 * slot) else None


def _payload_view(tensor):
    if isinstance(tensor, ir.PackedTensor):
        array = tensor.numpy_packed()
        if array.flags.c_contiguous:
            return memoryview(array.reshape(-1))
    if isinstance(tensor, ir.Tensor) and isinstance(tensor.raw, np.ndarray):
        array = tensor.raw
        if (
            array.flags.c_contiguous
            and tensor.dtype.bitwidth >= 8
            and array.dtype == array.dtype.newbyteorder("<")
        ):
            return memoryview(array.reshape(-1).view(np.uint8))
    return memoryview(tensor.tobytes())


class _Encoder:
    def __init__(self):
        self.builder = flatbuffers.Builder(1024)
        self.builder.ForceDefaults(True)
        self.payloads = []

    def table(self, kind, *, payload=None, **fields):
        builder = self.builder
        getattr(fbs, kind + "Start")(builder)
        if payload is not None:
            # Reserve a native uoffset64 field, then fix it up after streaming the vector.
            builder.PrependUint64Slot(_RAW64_SLOT, 1, 0)
            self.payloads.append((builder.Offset(), payload))
        for name, value in fields.items():
            if value is not None:
                getattr(fbs, kind + "Add" + name)(builder, value)
        return getattr(fbs, kind + "End")(builder)

    def string(self, value):
        return None if value is None else self.builder.CreateString(value)

    def vector(self, kind, field, values, scalar=None):
        values = tuple(values)
        if not values:
            return None
        builder = self.builder
        getattr(fbs, kind + "Start" + field + "Vector")(builder, len(values))
        prepend = (
            builder.PrependUOffsetTRelative
            if scalar is None
            else getattr(builder, "Prepend" + scalar)
        )
        for value in reversed(values):
            prepend(value)
        return builder.EndVector()

    def strings(self, kind, field, values):
        return self.vector(kind, field, (self.string(value) for value in values))

    def entries(self, kind, field, entries):
        return self.vector(
            kind,
            field,
            (
                self.table(
                    "StringStringEntry", Key=self.string(key), Value=self.string(value)
                )
                for key, value in entries.items()
            ),
        )

    def metadata(self, kind, value):
        return self.entries(kind, "MetadataProps", value.metadata_props)

    def opsets(self, kind, value):
        return self.vector(
            kind,
            "OpsetImport",
            (
                self.table("OperatorSetId", Domain=self.string(domain), Version=version)
                for domain, version in value.items()
            ),
        )

    def dimension(self, dim, denotation=None):
        size = dim if isinstance(dim, int) else None
        symbol = None if size is not None or dim.value is None else str(dim.value)
        return self.table(
            "Dimension",
            Size=size,
            Symbol=self.string(symbol),
            Denotation=self.string(denotation),
        )

    def shape(self, shape):
        if shape is None:
            return None
        return self.table(
            "Shape",
            Dim=self.vector(
                "Shape",
                "Dim",
                (
                    self.dimension(dim, shape.get_denotation(index))
                    for index, dim in enumerate(shape)
                ),
            ),
        )

    def type_info(self, type_, shape=None):
        if type_ is None:
            return None
        if isinstance(type_, (ir.TensorType, ir.SparseTensorType)):
            if isinstance(type_, ir.SparseTensorType):
                kind, tag = "SparseTensorType", fbs.ValueType.sparse_tensor_type
            else:
                kind, tag = "TensorType", fbs.ValueType.tensor_type
            payload = self.table(
                kind, ElemType=type_.dtype.value, Shape=self.shape(shape)
            )
        elif isinstance(type_, (ir.SequenceType, ir.OptionalType)):
            if isinstance(type_, ir.SequenceType):
                kind, tag = "SequenceType", fbs.ValueType.sequence_type
            else:
                kind, tag = "OptionalType", fbs.ValueType.optional_type
            payload = self.table(kind, ElemType=self.type_info(type_.elem_type, shape))
        elif isinstance(type_, MapType):
            tag = fbs.ValueType.map_type
            value = self.type_info(type_.value_type, shape)
            if value is None:
                raise ValueError("ONNX map types require a value type.")
            payload = self.table(
                "MapType", KeyType=_map_key_type(type_.key_type).value, ValueType=value
            )
        elif _OPAQUE_TYPE is not None and isinstance(type_, _OPAQUE_TYPE):
            if shape is not None:
                raise ValueError("Opaque ONNX types cannot carry a tensor shape.")
            tag = fbs.ValueType.opaque_type
            payload = self.table(
                "OpaqueType",
                Domain=self.string(type_.domain),
                Name=self.string(type_.name),
            )
        else:
            raise TypeError(
                f"ONNX IR type {type(type_).__name__} has no FlatBuffers encoding."
            )
        return self.table(
            "TypeInfo",
            ValueType=tag,
            Value=payload,
            Denotation=self.string(type_.denotation),
        )

    def tensor(self, tensor, *, name=None):
        fields = {
            "Name": self.string(tensor.name if name is None else name),
            "DocString": self.string(tensor.doc_string),
            "Dims": self.vector("Tensor", "Dims", tensor.shape.numpy(), "Int64"),
            "DataType": tensor.dtype.value,
            "MetadataProps": self.metadata("Tensor", tensor),
        }
        payload = None
        if isinstance(tensor, RuntimeTensor):
            if not tensor.name:
                raise ValueError("Runtime external tensors require a nonempty name.")
            fields["ExternalData"] = self.table("ExternalData")
        elif isinstance(tensor, ir.ExternalTensor):
            location = _sidecar_location(os.fspath(tensor.location), tensor.name)
            if not location or any(
                value is not None and not 0 <= value < 2**64
                for value in (tensor.offset, tensor.length)
            ):
                raise ValueError(
                    f"External tensor {tensor.name!r} requires a location and unsigned 64-bit offset/length."
                )
            fields["ExternalData"] = self.table(
                "ExternalData",
                Location=self.string(location),
                Offset=tensor.offset,
                Length=tensor.length,
            )
        elif tensor.dtype == ir.DataType.STRING:
            if not isinstance(tensor, ir.StringTensor):
                raise TypeError(
                    f"String tensor {tensor.name!r} must be an onnx_ir.StringTensor."
                )
            fields["StringData"] = self.strings(
                "Tensor", "StringData", tensor.string_data()
            )
        else:
            payload = tensor
        return self.table("Tensor", payload=payload, **fields)

    def sparse_tensor(self, tensor):
        return self.table(
            "SparseTensor",
            Values=self.tensor(tensor.values),
            Indices=self.tensor(tensor.indices),
            Dims=self.vector("SparseTensor", "Dims", tensor.dims, "Int64"),
        )

    def attribute(self, attr):
        fields = {
            "Name": self.string(attr.name),
            "DocString": self.string(attr.doc_string),
            "RefAttrName": self.string(attr.ref_attr_name),
            "Type": attr.type.value,
        }
        value = attr.value
        tag = attr.type
        if value is None:
            fields["ValueIsNone"] = True
        elif tag == ir.AttributeType.STRING:
            fields["S"] = self.string(value)
        elif tag == ir.AttributeType.STRINGS:
            fields["Strings"] = self.strings("Attribute", "Strings", value)
        elif tag in (ir.AttributeType.FLOAT, ir.AttributeType.INT):
            fields[_ATTRIBUTE_FIELDS[tag]] = value
        elif tag in (ir.AttributeType.FLOATS, ir.AttributeType.INTS):
            field = _ATTRIBUTE_FIELDS[tag]
            fields[field] = self.vector(
                "Attribute", field, value, "Float32" if field == "Floats" else "Int64"
            )
        elif tag in (ir.AttributeType.TYPE_PROTO, ir.AttributeType.TYPE_PROTOS):

            def encode(item):
                result = self.type_info(item.type, item.shape)
                return self.table("TypeInfo") if result is None else result

            if tag == ir.AttributeType.TYPE_PROTO:
                fields["Tp"] = encode(value)
            else:
                fields["Types"] = self.vector(
                    "Attribute", "Types", (encode(item) for item in value)
                )
        else:
            encoders = {
                ir.AttributeType.TENSOR: (self.tensor, False),
                ir.AttributeType.TENSORS: (self.tensor, True),
                ir.AttributeType.GRAPH: (self.graph, False),
                ir.AttributeType.GRAPHS: (self.graph, True),
                ir.AttributeType.SPARSE_TENSOR: (self.sparse_tensor, False),
                ir.AttributeType.SPARSE_TENSORS: (self.sparse_tensor, True),
            }
            if tag not in encoders:
                raise ValueError(
                    f"Cannot encode ONNX attribute {attr.name!r} of type {tag}."
                )
            encode, repeated = encoders[tag]
            field = _ATTRIBUTE_FIELDS[tag]
            fields[field] = (
                self.vector("Attribute", field, (encode(item) for item in value))
                if repeated
                else encode(value)
            )
        return self.table("Attribute", **fields)

    def value_info(self, value):
        return self.table(
            "ValueInfo",
            Name=self.string(_value_name(value)),
            Type=self.type_info(value.type, value.shape),
            DocString=self.string(value.doc_string),
            MetadataProps=self.metadata("ValueInfo", value),
        )

    def annotation(self, value, entries):
        return self.table(
            "TensorAnnotation",
            TensorName=self.string(_value_name(value)),
            QuantParameterTensorNames=self.entries(
                "TensorAnnotation", "QuantParameterTensorNames", entries
            ),
        )

    def model_configuration(self, config):
        return self.table(
            "DeviceConfiguration",
            Name=self.string(config.name),
            NumDevices=config.num_devices,
            Device=self.strings("DeviceConfiguration", "Device", config.device_names),
        )

    def node_configuration(self, config):
        def group(entry):
            return self.table(
                "IntIntListEntry",
                Key=entry.key,
                Value=self.vector("IntIntListEntry", "Value", entry.value, "Int64"),
            )

        def shard(dim):
            return self.table(
                "ShardedDim",
                Axis=dim.axis,
                SimpleSharding=self.vector(
                    "ShardedDim",
                    "SimpleSharding",
                    (
                        self.table(
                            "SimpleShardedDim",
                            Dim=self.dimension(entry.dim),
                            NumShards=entry.num_shards,
                        )
                        for entry in dim.simple_shardings
                    ),
                ),
            )

        return self.table(
            "NodeDeviceConfiguration",
            ConfigurationId=self.string(
                config.configuration.name if config.configuration else None
            ),
            PipelineStage=config.pipeline_stage,
            ShardingSpec=self.vector(
                "NodeDeviceConfiguration",
                "ShardingSpec",
                (
                    self.table(
                        "ShardingSpec",
                        TensorName=self.string(
                            _value_name(spec.value) if spec.value is not None else None
                        ),
                        Device=self.vector(
                            "ShardingSpec", "Device", spec.device, "Int64"
                        ),
                        IndexToDeviceGroupMap=self.vector(
                            "ShardingSpec",
                            "IndexToDeviceGroupMap",
                            map(group, spec.index_to_device_group_map),
                        ),
                        ShardedDim=self.vector(
                            "ShardingSpec", "ShardedDim", map(shard, spec.sharded_dims)
                        ),
                    )
                    for spec in config.sharding_specs
                ),
            ),
        )

    def node(self, node):
        return self.table(
            "Node",
            Name=self.string(node.name),
            Domain=self.string(node.domain),
            OpType=self.string(node.op_type),
            Overload=self.string(node.overload),
            DocString=self.string(node.doc_string),
            Version=node.version,
            Input=self.strings(
                "Node",
                "Input",
                ("" if value is None else _value_name(value) for value in node.inputs),
            ),
            Output=self.strings(
                "Node", "Output", (_value_name(value) for value in node.outputs)
            ),
            Attribute=self.vector(
                "Node", "Attribute", map(self.attribute, node.attributes.values())
            ),
            MetadataProps=self.metadata("Node", node),
            DeviceConfigurations=self.vector(
                "Node",
                "DeviceConfigurations",
                map(self.node_configuration, node.device_configurations),
            ),
        )

    def graph_fields(self, kind, graph, values):
        return {
            "Node": self.vector(kind, "Node", map(self.node, graph)),
            "ValueInfo": self.vector(
                kind,
                "ValueInfo",
                (
                    self.value_info(value)
                    for value in values
                    if value.name
                    and (
                        value.type is not None
                        or value.shape is not None
                        or value.doc_string is not None
                        or value.metadata_props
                    )
                ),
            ),
            "DocString": self.string(graph.doc_string),
            "MetadataProps": self.metadata(kind, graph),
        }

    def graph(self, graph):
        boundary = set(graph.inputs) | set(graph.outputs)
        values = (value for value in _graph_values(graph) if value not in boundary)
        fields = self.graph_fields("Graph", graph, values)
        return self.table(
            "Graph",
            Name=self.string(graph.name),
            **fields,
            Input=self.vector("Graph", "Input", map(self.value_info, graph.inputs)),
            Output=self.vector("Graph", "Output", map(self.value_info, graph.outputs)),
            QuantizationAnnotation=self.vector(
                "Graph",
                "QuantizationAnnotation",
                (
                    self.annotation(value, entries)
                    for value in _graph_values(graph)
                    if (entries := value.meta.get(_QUANTIZATION)) is not None
                ),
            ),
            Initializer=self.initializers("Graph", graph),
        )

    def initializers(self, kind, graph):
        def encode(value):
            if value.const_value is None:
                raise ValueError(f"Initializer {value.name!r} has no tensor value.")
            return self.tensor(value.const_value, name=_value_name(value))

        return self.vector(
            kind, "Initializer", map(encode, graph.initializers.values())
        )

    def function(self, function):
        graph = function.graph
        return self.table(
            "Function",
            Name=self.string(function.name),
            Domain=self.string(function.domain),
            Overload=self.string(function.overload),
            OpsetImport=self.opsets("Function", graph.opset_imports),
            Input=self.strings("Function", "Input", map(_value_name, graph.inputs)),
            Output=self.strings("Function", "Output", map(_value_name, graph.outputs)),
            Attribute=self.vector(
                "Function",
                "Attribute",
                map(self.attribute, function.attributes.values()),
            ),
            Initializer=self.initializers("Function", graph),
            **self.graph_fields("Function", graph, _graph_values(graph)),
        )

    def write(self, model, file):
        root = self.table(
            "Model",
            IrVersion=model.ir_version,
            ModelVersion=model.model_version,
            ProducerName=self.string(model.producer_name),
            ProducerVersion=self.string(model.producer_version),
            Domain=self.string(model.domain),
            DocString=self.string(model.doc_string),
            Graph=self.graph(model.graph),
            OpsetImport=self.opsets("Model", model.opset_imports),
            Functions=self.vector(
                "Model", "Functions", map(self.function, model.functions.values())
            ),
            Configuration=self.vector(
                "Model",
                "Configuration",
                map(self.model_configuration, model.device_configurations),
            ),
            MetadataProps=self.metadata("Model", model),
        )
        self.builder.Finish(root, file_identifier=_IDENTIFIER)
        header = self.builder.Output()
        file.write(header)
        for distance, tensor in self.payloads:
            field = len(header) - distance
            file.write(b"\0" * (-(file.tell() + 8) % 16))
            vector = file.tell()
            data = _payload_view(tensor)
            file.write(_U64.pack(len(data)))
            for start in range(0, len(data), _CHUNK_SIZE):
                file.write(data[start : start + _CHUNK_SIZE])
            end = file.tell()
            file.seek(field)
            file.write(_U64.pack(vector - field))
            file.seek(end)


def _value_name(value):
    if value.name is None:
        raise ValueError(
            "Cannot serialize an unnamed IR value; assign it a name before saving."
        )
    return value.name


def _graph_values(graph):
    return tuple(
        dict.fromkeys(
            (
                *graph.inputs,
                *graph.initializers.values(),
                *(value for node in graph for value in node.outputs),
                *graph.outputs,
            )
        )
    )


def _dimension(table):
    if table is None:
        return ir.SymbolicDim(None)
    size, symbol = table.Size(), table.Symbol()
    if size is not None and symbol is not None:
        raise ValueError("An OFB2 dimension cannot have both a size and a symbol.")
    return size if size is not None else ir.SymbolicDim(_text(symbol))


def _shape(table):
    if table is None:
        return None
    dimensions = _vector(table, "Dim")
    return ir.Shape(
        (_dimension(dim) for dim in dimensions),
        denotations=(_text(dim.Denotation()) for dim in dimensions),
        frozen=True,
    )


def _type_info(table):
    if table is None:
        return ir.TypeAndShape(None, None)
    tag = table.ValueType()
    if tag == fbs.ValueType.NONE:
        return ir.TypeAndShape(None, None)
    kinds = {
        fbs.ValueType.tensor_type: (fbs.TensorType, ir.TensorType),
        fbs.ValueType.sparse_tensor_type: (fbs.SparseTensorType, ir.SparseTensorType),
        fbs.ValueType.sequence_type: (fbs.SequenceType, ir.SequenceType),
        fbs.ValueType.optional_type: (fbs.OptionalType, ir.OptionalType),
        fbs.ValueType.map_type: (fbs.MapType, MapType),
        fbs.ValueType.opaque_type: (fbs.OpaqueType, _OPAQUE_TYPE),
    }
    if tag not in kinds:
        raise ValueError(f"OFB3 type tag {tag} is not representable in ONNX IR.")
    table_type, ir_type = kinds[tag]
    union = table.Value()
    if union is None:
        raise ValueError(f"Missing payload for OFB3 type tag {tag}.")
    value = table_type()
    value.Init(union.Bytes, union.Pos)
    denotation = _text(table.Denotation())
    if ir_type in (ir.TensorType, ir.SparseTensorType):
        return ir.TypeAndShape(
            ir_type(ir.DataType(value.ElemType()), denotation=denotation),
            _shape(value.Shape()),
        )
    if tag == fbs.ValueType.opaque_type:
        if ir_type is None:
            raise ValueError("Decoding opaque types requires onnx-ir 1.2 or newer.")
        return ir.TypeAndShape(
            ir_type(_text(value.Domain()), _text(value.Name()), denotation=denotation),
            None,
        )
    if tag == fbs.ValueType.map_type:
        nested = _type_info(value.ValueType())
        if nested.type is None:
            raise ValueError("OFB3 map type is missing its value type.")
        return ir.TypeAndShape(
            MapType(_map_key_type(value.KeyType()), nested.type, denotation),
            nested.shape,
        )
    nested = _type_info(value.ElemType())
    if nested.type is None:
        raise ValueError("OFB3 sequence/optional type is missing its element type.")
    return ir.TypeAndShape(ir_type(nested.type, denotation=denotation), nested.shape)


def _opsets(table):
    return {
        _text(item.Domain()) or "": item.Version()
        for item in _vector(table, "OpsetImport")
    }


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


def _resolve(scopes, name):
    for scope in scopes:
        if name in scope:
            return scope[name]
    raise ValueError(f"OFB2 references undeclared value {name!r}.")


class _Decoder:
    def __init__(self, base_dir):
        self.base_dir = base_dir
        self.configurations = {}

    def tensor(self, table):
        name = _text(table.Name())
        dims = _vector(table, "Dims")
        if any(dim < 0 for dim in dims):
            raise ValueError(f"Tensor {name!r} has negative dimensions.")
        shape = ir.Shape(dims)
        dtype = ir.DataType(table.DataType())
        metadata = {
            "name": name,
            "doc_string": _text(table.DocString()),
            "metadata_props": _entries(table),
        }
        if (external := table.ExternalData()) is not None:
            location = _text(external.Location())
            if table.StringDataLength() or table._tab.Offset(4 + 2 * _RAW64_SLOT):
                raise ValueError(
                    f"External tensor {name!r} also contains embedded data."
                )
            if location is None:
                if (
                    not name
                    or external.Offset() is not None
                    or external.Length() is not None
                ):
                    raise ValueError(
                        "Pathless external tensors require a name and cannot have a byte range."
                    )
                return RuntimeTensor(dtype=dtype, shape=shape, **metadata)
            if not location:
                raise ValueError(
                    f"External tensor {name!r} has an empty sidecar location; omit it for runtime resolution."
                )
            return ir.ExternalTensor(
                _sidecar_location(location, name, base_dir=self.base_dir),
                external.Offset(),
                external.Length(),
                dtype,
                shape=shape,
                base_dir=self.base_dir,
                **metadata,
            )
        if dtype == ir.DataType.STRING:
            return ir.StringTensor(
                _vector(table, "StringData"), shape=shape, **metadata
            )
        raw = tensor_data(table)
        if raw.size != (math.prod(dims) * dtype.bitwidth + 7) // 8:
            raise ValueError(
                f"Tensor {name!r} has invalid dimensions or embedded byte length."
            )
        raw.setflags(write=False)
        if dtype.bitwidth < 8:
            return ir.PackedTensor(raw, dtype, shape=shape, **metadata)
        array = raw.view(np.dtype(dtype.numpy()).newbyteorder("<")).reshape(dims)
        return ir.Tensor(array, dtype, **metadata)

    def sparse_tensor(self, table):
        return _SparseTensor(
            self.tensor(table.Values()),
            self.tensor(table.Indices()),
            _vector(table, "Dims"),
        )

    def apply_value_info(self, value, info):
        type_ = _type_info(info.Type())
        if type_.type is not None:
            value.type = type_.type
        if type_.shape is not None:
            value.shape = type_.shape
        if (doc := _text(info.DocString())) is not None:
            value.doc_string = doc
        value.metadata_props.update(_entries(info))

    def attribute(self, table, scopes, opsets):
        name = _text(table.Name())
        tag = ir.AttributeType(table.Type())
        ref = _text(table.RefAttrName())
        doc = _text(table.DocString())
        if ref is not None or table.ValueIsNone() or tag == ir.AttributeType.UNDEFINED:
            return ir.Attr(name, tag, None, ref_attr_name=ref, doc_string=doc)
        field = _ATTRIBUTE_FIELDS[tag]
        get = getattr(table, field)
        if tag in (ir.AttributeType.FLOAT, ir.AttributeType.INT):
            value = get()
        elif tag == ir.AttributeType.STRING:
            value = _string(get())
        elif tag in (ir.AttributeType.FLOATS, ir.AttributeType.INTS):
            value = _vector(table, field)
        elif tag == ir.AttributeType.STRINGS:
            value = tuple(map(_string, _vector(table, field)))
        else:
            decoders = {
                ir.AttributeType.TENSOR: (self.tensor, False),
                ir.AttributeType.TENSORS: (self.tensor, True),
                ir.AttributeType.GRAPH: (
                    lambda graph: self.graph_like(graph, scopes, opsets),
                    False,
                ),
                ir.AttributeType.GRAPHS: (
                    lambda graph: self.graph_like(graph, scopes, opsets),
                    True,
                ),
                ir.AttributeType.SPARSE_TENSOR: (self.sparse_tensor, False),
                ir.AttributeType.SPARSE_TENSORS: (self.sparse_tensor, True),
                ir.AttributeType.TYPE_PROTO: (_type_info, False),
                ir.AttributeType.TYPE_PROTOS: (_type_info, True),
            }
            decode, repeated = decoders[tag]
            value = (
                tuple(map(decode, _vector(table, field))) if repeated else decode(get())
            )
        return ir.Attr(name, tag, value, doc_string=doc)

    def node_configuration(self, table, scopes):
        specs = []
        for spec in _vector(table, "ShardingSpec"):
            name = _text(spec.TensorName())
            specs.append(
                ir.ShardingSpec(
                    value=None if name is None else _resolve(scopes, name),
                    device=_vector(spec, "Device"),
                    index_to_device_group_map=tuple(
                        ir.IndexToDeviceGroupMapEntry(
                            entry.Key(), _vector(entry, "Value")
                        )
                        for entry in _vector(spec, "IndexToDeviceGroupMap")
                    ),
                    sharded_dims=tuple(
                        ir.ShardedDim(
                            dim.Axis(),
                            tuple(
                                ir.SimpleShardedDim(
                                    _dimension(item.Dim()), item.NumShards()
                                )
                                for item in _vector(dim, "SimpleSharding")
                            ),
                        )
                        for dim in _vector(spec, "ShardedDim")
                    ),
                )
            )
        name = _text(table.ConfigurationId())
        configuration = (
            None
            if name is None
            else self.configurations.setdefault(name, ir.ModelConfiguration(name, 0))
        )
        return ir.NodeDeviceConfiguration(
            configuration, tuple(specs), _optional_scalar(table, "PipelineStage", 2)
        )

    def graph_like(self, table, parents, opsets, *, function=False):
        if not function and table.SparseInitializerLength():
            raise ValueError(
                "Sparse initializers are not representable in an ONNX IR graph."
            )
        scope = {}
        scopes = (scope, *parents)

        def declare(name):
            if not name:
                return ir.Value(name=name)
            if name not in scope:
                scope[name] = ir.Value(name=name)
            return scope[name]

        inputs = [
            declare(_text(entry if function else entry.Name()))
            for entry in _vector(table, "Input")
        ]
        initializers = []
        for entry in _vector(table, "Initializer"):
            tensor = self.tensor(entry)
            value = declare(_text(entry.Name()))
            value.const_value = tensor
            initializers.append(value)
        node_tables = _vector(table, "Node")
        node_outputs = [
            [declare(_text(name)) for name in _vector(node, "Output")]
            for node in node_tables
        ]
        for info in _vector(table, "ValueInfo"):
            self.apply_value_info(_resolve(scopes, _text(info.Name())), info)
        outputs = [
            _resolve(scopes, _text(entry if function else entry.Name()))
            for entry in _vector(table, "Output")
        ]
        if not function:
            for value, info in zip(inputs, _vector(table, "Input")):
                self.apply_value_info(value, info)
            for value, info in zip(outputs, _vector(table, "Output")):
                self.apply_value_info(value, info)
            for entry in _vector(table, "QuantizationAnnotation"):
                value = _resolve(scopes, _text(entry.TensorName()))
                value.meta[_QUANTIZATION] = _entries(entry, "QuantParameterTensorNames")
        nodes = [
            ir.Node(
                _text(node.Domain()) or "",
                _text(node.OpType()),
                [
                    None if not name else _resolve(scopes, _text(name))
                    for name in _vector(node, "Input")
                ],
                [
                    self.attribute(attr, scopes, opsets)
                    for attr in _vector(node, "Attribute")
                ],
                outputs=values,
                overload=_text(node.Overload()) or "",
                name=_text(node.Name()),
                doc_string=_text(node.DocString()),
                metadata_props=_entries(node),
                version=_optional_scalar(node, "Version", 10),
                device_configurations=tuple(
                    self.node_configuration(config, scopes)
                    for config in _vector(node, "DeviceConfigurations")
                ),
            )
            for node, values in zip(node_tables, node_outputs)
        ]
        return ir.Graph(
            inputs,
            outputs,
            nodes=nodes,
            initializers=initializers,
            name=_text(table.Name()),
            doc_string=_text(table.DocString()),
            metadata_props=_entries(table),
            opset_imports=opsets,
        )

    def function(self, table):
        opsets = _opsets(table)
        attributes = {
            attr.name: attr
            for attr in (
                self.attribute(entry, (), opsets)
                for entry in _vector(table, "Attribute")
            )
        }
        for entry in _vector(table, "AttributeNames"):
            name = _text(entry)
            attributes.setdefault(name, ir.Attr(name, ir.AttributeType.UNDEFINED, None))
        return ir.Function(
            _text(table.Domain()) or "",
            _text(table.Name()),
            _text(table.Overload()) or "",
            graph=self.graph_like(table, (), opsets, function=True),
            attributes=attributes,
        )

    def model(self, table):
        if table.TrainingInfoLength():
            raise ValueError("Training graphs are not representable in ONNX IR.")
        configurations = tuple(
            ir.ModelConfiguration(
                _text(item.Name()),
                item.NumDevices(),
                tuple(map(_text, _vector(item, "Device"))),
            )
            for item in _vector(table, "Configuration")
        )
        self.configurations = {config.name: config for config in configurations}
        graph = self.graph_like(table.Graph(), (), _opsets(table))
        return ir.Model(
            graph,
            ir_version=table.IrVersion(),
            model_version=_optional_scalar(table, "ModelVersion", 5),
            producer_name=_text(table.ProducerName()),
            producer_version=_text(table.ProducerVersion()),
            domain=_text(table.Domain()),
            doc_string=_text(table.DocString()),
            metadata_props=_entries(table),
            functions=[self.function(item) for item in _vector(table, "Functions")],
            device_configurations=configurations,
        )


def _root(buffer):
    if len(buffer) < 8 or buffer[4:8] != _IDENTIFIER:
        raise ValueError(
            "Not a native ONNX FlatBuffers model (expected OFB3 identifier)."
        )
    offset = struct.unpack_from("<I", buffer)[0]
    if not 8 <= offset <= len(buffer) - 4:
        raise ValueError("Invalid OFB3 root table offset.")
    return fbs.Model.GetRootAs(buffer)


def serialize(model: ir.Model) -> bytes:
    """Encode an ONNX IR model directly as FlatBuffers bytes."""
    stream = io.BytesIO()
    _Encoder().write(model, stream)
    return stream.getvalue()


def deserialize(
    buffer: bytes | mmap.mmap | memoryview, *, base_dir: str | Path = ""
) -> ir.Model:
    """Decode an ONNX IR model directly, without copying numeric tensor payloads."""
    return _Decoder(base_dir).model(_root(buffer))


def save(model: ir.Model, path: str | Path) -> None:
    """Stream native FlatBuffers vector64 payloads to a file."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            _Encoder().write(model, file)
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
    """Load an IR model whose numeric tensors retain the read-only mapping."""
    return _Decoder(Path(path).absolute().parent).model(open_model(path))
