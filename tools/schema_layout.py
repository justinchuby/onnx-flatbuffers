"""Append-only OFB2 field order. A union occupies two slots."""

TABLES = {
    "Attribute": ("AttributeProto", "name ref_attr_name doc_string type f i s t g sparse_tensor tp floats ints strings tensors graphs sparse_tensors types"),
    "IntIntListEntry": ("IntIntListEntryProto", "key value"),
    "NodeDeviceConfiguration": ("NodeDeviceConfigurationProto", "configuration_id sharding_spec pipeline_stage"),
    "ShardingSpec": ("ShardingSpecProto", "tensor_name device index_to_device_group_map sharded_dim"),
    "ShardedDim": ("ShardedDimProto", "axis simple_sharding"),
    "SimpleShardedDim": ("SimpleShardedDimProto", "dim num_shards"),
    "TrainingInfo": ("TrainingInfoProto", "initialization algorithm initialization_binding update_binding"),
    "DeviceConfiguration": ("DeviceConfigurationProto", "name num_devices device"),
    "StringStringEntry": ("StringStringEntryProto", "key value"),
    "TensorAnnotation": ("TensorAnnotation", "tensor_name quant_parameter_tensor_names"),
    "Tensor": ("TensorProto", "name doc_string dims data_type string_data metadata_props raw_data64 external_data data_location segment float_data int32_data int64_data double_data uint64_data"),
    "TensorSegment": ("TensorProto.Segment", "begin end"),
    "SparseTensor": ("SparseTensorProto", "values indices dims"),
    "Shape": ("TensorShapeProto", "dim"),
    "Dimension": ("TensorShapeProto.Dimension", "value denotation"),
    "DimensionValue": (None, "dim_type dim_value dim_param"),
    "TypeInfo": ("TypeProto", "value denotation"),
    "TensorType": ("TypeProto.Tensor", "elem_type shape"),
    "SequenceType": ("TypeProto.Sequence", "elem_type"),
    "MapType": ("TypeProto.Map", "key_type value_type"),
    "OptionalType": ("TypeProto.Optional", "elem_type"),
    "SparseTensorType": ("TypeProto.SparseTensor", "elem_type shape"),
    "OperatorSetId": ("OperatorSetIdProto", "domain version"),
    "ValueInfo": ("ValueInfoProto", "name type doc_string metadata_props"),
    "Node": ("NodeProto", "name op_type domain overload input output attribute device_configurations doc_string metadata_props"),
    "Graph": ("GraphProto", "name node initializer sparse_initializer input output value_info quantization_annotation doc_string metadata_props"),
    "Function": ("FunctionProto", "name domain overload opset_import input output attribute node value_info doc_string metadata_props attribute_names"),
    "Model": ("ModelProto", "ir_version opset_import producer_name producer_version domain model_version graph functions training_info configuration doc_string metadata_props"),
    "OpaqueType": ("TypeProto.Opaque", "domain name"),
}

# Protobuf oneofs are grouped explicitly; keep the existing FlatBuffers union tags.
TYPE_UNION = {
    "tensor_type": "TensorType",
    "sequence_type": "SequenceType",
    "map_type": "MapType",
    "optional_type": "OptionalType",
    "sparse_tensor_type": "SparseTensorType",
    "opaque_type": "OpaqueType",
}

# Each override declares exactly which protobuf fields it represents.
# The optional third entry is a FlatBuffers field attribute.
OVERRIDES = {
    ("Attribute", "types"): ("[TypeInfo]", ("type_protos",)),
    ("Function", "attribute"): ("[Attribute]", ("attribute_proto",)),
    ("Function", "attribute_names"): ("[string]", ("attribute",)),
    ("Tensor", "raw_data64"): ("[ubyte]", ("raw_data",), "vector64"),
    ("Tensor", "data_type"): ("DataType", ("data_type",)),
    ("TensorType", "elem_type"): ("DataType", ("elem_type",)),
    ("SparseTensorType", "elem_type"): ("DataType", ("elem_type",)),
    ("MapType", "key_type"): ("DataType", ("key_type",)),
    ("Attribute", "f"): ("float", ("f",)),
    ("Dimension", "value"): ("DimensionValue", ("dim_value", "dim_param")),
    ("SimpleShardedDim", "dim"): ("DimensionValue", ("dim_value", "dim_param")),
    ("DimensionValue", "dim_type"): ("DimensionValueType", ()),
    ("DimensionValue", "dim_value"): ("int64", ()),
    ("DimensionValue", "dim_param"): ("string", ()),
    ("TypeInfo", "value"): ("ValueType", tuple(TYPE_UNION)),
}
