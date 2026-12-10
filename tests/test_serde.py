import gc
import mmap
import os
import struct
import weakref

import numpy as np
import onnx
import onnx_ir as ir
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from onnx import TensorProto, ValueInfoProto, checker, helper, numpy_helper

import onnx_flatbuffers as fb


def _model():
    weight = np.arange(6, dtype=np.float32).reshape(2, 3)
    initializer = helper.make_tensor(
        "weight", TensorProto.FLOAT, [2, 3], weight.ravel()
    )
    constant = helper.make_node(
        "Constant", [], ["output"], value=numpy_helper.from_array(weight + 1)
    )
    branch = helper.make_graph(
        [constant],
        "branch",
        [],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 3])],
    )
    cond = helper.make_tensor_value_info("cond", TensorProto.BOOL, [])
    output = helper.make_tensor_value_info("result", TensorProto.FLOAT, ["batch", 3])
    graph = helper.make_graph(
        [
            helper.make_node(
                "If", ["cond"], ["result"], then_branch=branch, else_branch=branch
            )
        ],
        "graph",
        [cond],
        [output],
        [initializer],
    )
    opset = helper.make_opsetid("", 23)
    function = helper.make_function(
        "test",
        "ConstantFunction",
        [],
        ["output"],
        [constant],
        [opset],
        attributes=["required"],
        attribute_protos=[
            helper.make_attribute(
                "default", numpy_helper.from_array(np.array(42, dtype=np.int64))
            )
        ],
    )
    proto = helper.make_model(
        graph, opset_imports=[opset], functions=[function], producer_name="test"
    )
    proto.metadata_props.add(key="origin", value="fixture")
    return ir.serde.deserialize_model(proto), weight


def _mapping(array):
    backing = array
    while isinstance(backing, np.ndarray):
        backing = backing.base
    return backing.obj


def test_mapped_graph_and_tensor_views(tmp_path):
    model, expected = _model()
    path = tmp_path / "model.onnx2"
    fb.save(model, path)
    assert path.read_bytes() == fb.serialize(model)

    table = fb.open_model(path)
    raw = fb.tensor_data(table.Graph().Initializer(0))
    mapping = _mapping(raw)
    assert isinstance(mapping, mmap.mmap)
    assert not raw.flags.writeable
    assert raw.ctypes.data % 16 == 0
    loaded = fb.deserialize(mapping)
    tensor = loaded.graph.initializers["weight"].const_value
    array = tensor.numpy()
    assert np.shares_memory(array, raw)
    np.testing.assert_array_equal(array, expected)
    assert not array.flags.writeable

    node = loaded.graph.node(0)
    for branch in ("then_branch", "else_branch"):
        array_attr = (
            node.attributes[branch].value.node(0).attributes["value"].value.numpy()
        )
        assert _mapping(array_attr) is mapping
        np.testing.assert_array_equal(array_attr, expected + 1)
    function = loaded.functions[("test", "ConstantFunction", "")]
    assert _mapping(function.graph.node(0).attributes["value"].value.numpy()) is mapping
    assert _mapping(function.attributes["default"].value.numpy()) is mapping
    assert function.attributes["default"].value.numpy() == 42
    assert function.attributes["required"].type == ir.AttributeType.UNDEFINED
    assert loaded.metadata_props == {"origin": "fixture"}
    assert loaded.graph.opset_imports == {"": 23}
    assert str(loaded.graph.outputs[0].shape[0]) == "batch"
    assert loaded.graph.outputs[0].shape[1] == 3

    mapped = fb.load(path)
    survivor = mapped.graph.initializers["weight"].const_value.numpy()
    owner = weakref.ref(_mapping(survivor))
    del mapped
    gc.collect()
    assert owner() is not None
    np.testing.assert_array_equal(survivor, expected)
    del survivor
    gc.collect()
    assert owner() is None


def test_binary_strings_and_packed_weights(tmp_path):
    payload = [b"\xff\x00", b"hello"]
    strings = TensorProto(
        name="strings", data_type=TensorProto.STRING, dims=[2], string_data=payload
    )
    packed = helper.make_tensor("packed", TensorProto.UINT4, [3], [1, 2, 15])
    empty = numpy_helper.from_array(np.empty((0, 2), dtype=np.float64), "empty")
    model = helper.make_model(
        helper.make_graph([], "g", [], [], [strings, packed, empty])
    )
    path = tmp_path / "packed.onnx2"
    fb.save(ir.serde.deserialize_model(model), path)
    loaded = fb.load(path)
    initializers = loaded.graph.initializers
    assert list(initializers["strings"].const_value.string_data()) == payload
    packed_tensor = initializers["packed"].const_value
    np.testing.assert_array_equal(packed_tensor.numpy(), [1, 2, 15])
    assert isinstance(_mapping(packed_tensor.numpy_packed()), mmap.mmap)
    assert initializers["empty"].const_value.numpy().shape == (0, 2)


def test_nested_types_and_zero_valued_attributes():
    value = ValueInfoProto(name="x")
    value.type.optional_type.elem_type.denotation = "SEQUENCE"
    tensor = value.type.optional_type.elem_type.sequence_type.elem_type.tensor_type
    value.type.optional_type.elem_type.sequence_type.elem_type.denotation = "TENSOR"
    tensor.elem_type = TensorProto.FLOAT
    tensor.shape.dim.add(dim_value=0, denotation="DATA_BATCH")
    tensor.shape.dim.add(dim_param="width")
    tensor.shape.dim.add(denotation="UNKNOWN")
    node = helper.make_node(
        "Custom", ["x", ""], ["y"], domain="test", axis=0, alpha=-0.0
    )
    output = ValueInfoProto(name="y", type=value.type)
    proto = helper.make_model(
        helper.make_graph([node], "g", [value], [output]),
        opset_imports=[helper.make_opsetid("test", 1)],
    )
    model = ir.serde.deserialize_model(proto)
    loaded = fb.deserialize(fb.serialize(model))
    assert ir.serde.serialize_model(loaded) == ir.serde.serialize_model(model)
    assert np.signbit(loaded.graph.node(0).attributes["alpha"].value)


def test_map_type_round_trip():
    inner = ir.TensorType(ir.DataType.FLOAT, denotation="tensor")
    nested = fb.MapType(
        ir.DataType.STRING,
        ir.SequenceType(
            fb.MapType(ir.DataType.INT64, inner, denotation="inner"),
            denotation="sequence",
        ),
        denotation="outer",
    )
    value = ir.Value(name="x", type=nested, shape=ir.Shape([0, "width"]))
    model = ir.Model(ir.Graph([value], [value], nodes=[]), ir_version=12)

    decoded = fb.deserialize(fb.serialize(model)).graph.inputs[0]
    assert decoded.type.key_type == ir.DataType.STRING
    assert decoded.type.denotation == "outer"
    sequence = decoded.type.value_type
    assert isinstance(sequence, ir.SequenceType)
    assert sequence.denotation == "sequence"
    assert sequence.elem_type.key_type == ir.DataType.INT64
    assert sequence.elem_type.denotation == "inner"
    assert sequence.elem_type.value_type.dtype == ir.DataType.FLOAT
    assert sequence.elem_type.value_type.denotation == "tensor"
    assert decoded.shape[0] == 0
    assert str(decoded.shape[1]) == "width"


@pytest.mark.skipif(not hasattr(ir, "OpaqueType"), reason="requires onnx-ir 1.2")
def test_opaque_type_round_trip():
    opaque = ir.OpaqueType("", "handle", denotation="resource")
    value = ir.Value(
        name="x",
        type=fb.MapType(
            ir.DataType.STRING, ir.OptionalType(opaque, denotation="optional")
        ),
    )
    model = ir.Model(ir.Graph([value], [value], nodes=[]), ir_version=12)

    decoded = fb.deserialize(fb.serialize(model)).graph.inputs[0]
    optional = decoded.type.value_type
    assert optional.denotation == "optional"
    assert isinstance(optional.elem_type, ir.OpaqueType)
    assert (optional.elem_type.domain, optional.elem_type.name) == ("", "handle")
    assert optional.elem_type.denotation == "resource"
    assert decoded.shape is None


def test_function_input_value_info_and_zero_model_version():
    value = ir.Value(
        name="x",
        type=ir.TensorType(ir.DataType.FLOAT),
        shape=ir.Shape(["batch"]),
        doc_string="function input",
        metadata_props={"key": "value"},
    )
    node = ir.Node(
        "",
        "Identity",
        [value],
        [ir.RefAttr("ref", "required", ir.AttributeType.INT)],
        outputs=[ir.Value(name="y")],
    )
    initializer = ir.Value(
        name="local", const_value=ir.Tensor(np.array(3, dtype=np.int64))
    )
    initializer.meta["quant_parameter_tensor_names"] = {"SCALE_TENSOR": "scale"}
    branch = ir.Graph([], [], nodes=[], opset_imports={"ignored": 1})
    function = ir.Function(
        domain="test",
        name="Identity",
        overload="",
        attributes=[
            ir.Attr(
                "required", ir.AttributeType.INT, None, doc_string="required attribute"
            ),
            ir.AttrGraph("branch", branch),
        ],
        graph=ir.Graph(
            [value],
            node.outputs,
            nodes=[node],
            initializers=[initializer],
            opset_imports={"": 22},
            name="function body",
        ),
    )
    model = ir.Model(
        ir.Graph([], [], nodes=[], opset_imports={"": 23}),
        ir_version=11,
        model_version=0,
        functions=[function],
    )
    loaded = fb.deserialize(fb.serialize(model))
    decoded = loaded.functions[("test", "Identity", "")]
    result = decoded.inputs[0]
    assert loaded.model_version == 0
    assert result.dtype == ir.DataType.FLOAT
    assert str(result.shape[0]) == "batch"
    assert result.doc_string == "function input"
    assert result.metadata_props == {"key": "value"}
    assert decoded.graph.node(0).inputs[0] is result
    assert decoded.graph.node(0).attributes["ref"].ref_attr_name == "required"
    assert decoded.attributes["required"].type == ir.AttributeType.INT
    assert decoded.attributes["required"].value is None
    assert decoded.attributes["required"].doc_string == "required attribute"
    assert decoded.graph.name == decoded.name == "Identity"
    local = decoded.graph.initializers["local"]
    assert local.const_value.numpy() == 3
    assert "quant_parameter_tensor_names" not in local.meta
    assert (
        decoded.attributes["branch"].value.opset_imports is decoded.graph.opset_imports
    )
    assert decoded.graph.opset_imports == {"": 22}


def test_reject_non_model(tmp_path):
    path = tmp_path / "invalid.onnx2"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        fb.open_model(path)
    with pytest.raises(ValueError, match="identifier"):
        fb.deserialize(b"not a model")
    with pytest.raises(ValueError, match="OFB3"):
        fb.deserialize(b"\x08\x00\x00\x00OFB2" + b"\x00" * 8)


def test_runtime_tensor_round_trip(tmp_path):
    tensor = fb.RuntimeTensor(
        "runtime-weight",
        ir.DataType.FLOAT,
        ir.Shape([2]),
        metadata_props={"source": "runtime"},
    )
    value = ir.Value(name="weight", const_value=tensor)
    model = ir.Model(
        ir.Graph([], [value], nodes=[], initializers=[value]), ir_version=12
    )
    path = tmp_path / "runtime.onnx2"
    fb.save(model, path)
    assert list(tmp_path.iterdir()) == [path]
    reference = fb.open_model(path).Graph().Initializer(0).ExternalData()
    assert reference.Location() is None
    assert reference.Offset() is None
    assert reference.Length() is None
    for loaded in (fb.load(path), fb.deserialize(fb.serialize(model))):
        decoded = loaded.graph.initializers["weight"].const_value
        assert isinstance(decoded, fb.RuntimeTensor)
        assert decoded.name == "weight"
        assert decoded.dtype == ir.DataType.FLOAT
        assert tuple(decoded.shape) == (2,)
        assert decoded.metadata_props == {"source": "runtime"}
        with pytest.raises(ValueError, match="consuming runtime"):
            decoded.numpy()
        assert fb.serialize(loaded) == fb.serialize(model)


@pytest.mark.parametrize(
    "location", ["../weights.bin", r"..\weights.bin", r"C:\weights.bin"]
)
def test_external_tensor_rejects_unconfined_path(location):
    model, _ = _model()
    value = model.graph.initializers["weight"]
    value.const_value = ir.ExternalTensor(
        location, 0, 24, dtype=value.dtype, shape=value.shape, name=value.name
    )
    with pytest.raises(ValueError, match="relative path below the model directory"):
        fb.serialize(model)


def test_external_tensor_rejects_escaping_symlink(tmp_path):
    model, _ = _model()
    value = model.graph.initializers["weight"]
    value.const_value = ir.ExternalTensor(
        "weights.bin", 0, 24, dtype=value.dtype, shape=value.shape, name=value.name
    )
    base = tmp_path / "model"
    base.mkdir()
    try:
        (base / "weights.bin").symlink_to(tmp_path / "outside.bin")
    except OSError as exc:
        pytest.skip(f"Cannot create symlinks: {exc}")
    with pytest.raises(ValueError, match="resolves outside"):
        fb.deserialize(fb.serialize(model), base_dir=base)


def test_external_tensor_round_trip(tmp_path):
    model, weight = _model()
    value = model.graph.initializers["weight"]
    sidecar = tmp_path / "weights.bin"
    attributes = model.functions[("test", "ConstantFunction", "")].attributes
    attributes["default"] = ir.AttrTensor(
        "default",
        ir.ExternalTensor(
            "weights.bin", 32, 8, ir.DataType.INT64, shape=ir.Shape([]), name="default"
        ),
    )
    value.const_value = ir.ExternalTensor(
        "weights.bin",
        8,
        24,
        name=value.name,
        dtype=value.dtype,
        shape=value.shape,
        doc_string="external weights",
        metadata_props={"origin": "sidecar"},
    )
    path = tmp_path / "model.onnx2"
    fb.save(model, path)
    # Saving and loading references does not require the sidecar to exist yet.
    loaded = fb.load(path)
    table = fb.open_model(path).Graph().Initializer(0)
    assert table.ExternalData().Location() == b"weights.bin"
    assert table.ExternalData().Offset() == 8
    assert table.ExternalData().Length() == 24
    with pytest.raises(ValueError, match="embedded"):
        fb.tensor_data(table)
    sidecar.write_bytes(b"padding!" + weight.tobytes() + struct.pack("<q", 42))
    for result in (loaded, fb.deserialize(fb.serialize(model), base_dir=tmp_path)):
        tensor = result.graph.initializers["weight"].const_value
        assert isinstance(tensor, ir.ExternalTensor)
        assert (tensor.location, tensor.offset, tensor.length) == ("weights.bin", 8, 24)
        assert tensor.doc_string == "external weights"
        assert tensor.metadata_props == {"origin": "sidecar"}
        np.testing.assert_array_equal(tensor.numpy(), weight)
        default = (
            result.functions[("test", "ConstantFunction", "")]
            .attributes["default"]
            .value
        )
        assert isinstance(default, ir.ExternalTensor)
        assert default.name == "default"
        assert default.numpy() == 42


def test_ir_multi_device_configuration_round_trip():
    value = numpy_helper.from_array(np.array([7, 9], dtype=np.float32), "weight")
    node = helper.make_node("Identity", ["weight"], ["result"])
    out = helper.make_tensor_value_info("result", TensorProto.FLOAT, [2])
    graph = helper.make_graph([node], "g", [], [out], [value])
    proto = helper.make_model(
        graph, ir_version=12, opset_imports=[helper.make_opsetid("", 23)]
    )
    proto.configuration.add(name="cluster", num_devices=2, device=["cpu0", "cpu1"])
    node_config = proto.graph.node[0].device_configurations.add(
        configuration_id="cluster", pipeline_stage=0
    )
    spec = node_config.sharding_spec.add(tensor_name="weight", device=[0, 1])
    spec.index_to_device_group_map.add(key=0, value=[0, 1])
    spec.sharded_dim.add(axis=0).simple_sharding.add(dim_value=2, num_shards=2)
    model = fb.deserialize(fb.serialize(ir.serde.deserialize_model(proto)))
    assert (
        model.graph.node(0).device_configurations[0].configuration
        is model.device_configurations[0]
    )
    assert (
        model.graph.node(0).device_configurations[0].sharding_specs[0].value
        is model.graph.initializers["weight"]
    )
    rebuilt = ir.serde.serialize_model(model)
    assert rebuilt.configuration == proto.configuration
    assert rebuilt.graph.node[0].device_configurations == [node_config]


def test_direct_codec_without_proto(monkeypatch, tmp_path):
    from types import SimpleNamespace

    def fail(*args, **kwargs):
        pytest.fail("Direct codec touched protobuf or ONNX IR proto serde.")

    for name in (
        "serialize_model",
        "deserialize_model",
        "serialize_tensor",
        "deserialize_tensor",
    ):
        monkeypatch.setattr(ir.serde, name, fail)
    monkeypatch.setattr(onnx, "ModelProto", fail)

    weight = ir.Value(
        name="weight",
        shape=ir.Shape([2]),
        const_value=ir.Tensor(np.arange(2, dtype=np.float32)),
    )
    weight.meta["quant_parameter_tensor_names"] = {"SCALE_TENSOR": "scale"}
    branch_node = ir.Node(
        "", "Identity", [weight], outputs=[ir.Value(name="branch_out")]
    )
    branch = ir.Graph(
        [],
        branch_node.outputs,
        nodes=[branch_node],
        opset_imports={"nested": 2},
        name="branch",
    )
    sparse = SimpleNamespace(
        values=ir.Tensor(np.array([7], dtype=np.int8)),
        indices=ir.Tensor(np.array([0])),
        dims=(2,),
    )
    node = ir.Node(
        "test",
        "Custom",
        [weight, None],
        [ir.AttrGraph("branch", branch), ir.AttrSparseTensor("sparse", sparse)],
        outputs=[ir.Value(name="out", shape=ir.Shape([]))],
        version=7,
    )
    node.outputs[0].const_value = ir.Tensor(
        np.array(4, dtype=np.int64), name="constant"
    )
    model = ir.Model(
        ir.Graph(
            [],
            node.outputs,
            nodes=[node],
            initializers=[weight],
            opset_imports={"test": 7},
        ),
        ir_version=12,
    )
    path = tmp_path / "direct.onnx2"
    fb.save(model, path)
    for result in (fb.load(path), fb.deserialize(fb.serialize(model))):
        initial = result.graph.initializers["weight"]
        decoded = result.graph.node(0)
        assert decoded.inputs == (initial, None)
        assert decoded.attributes["branch"].value.node(0).inputs[0] is initial
        assert decoded.attributes["branch"].value.opset_imports is result.opset_imports
        assert result.opset_imports == {"test": 7}
        assert decoded.version == 7
        assert decoded.outputs[0].const_value is None
        assert decoded.outputs[0].shape is None
        assert initial.type is None
        assert initial.const_value.name == "weight"
        assert initial.meta["quant_parameter_tensor_names"] == {"SCALE_TENSOR": "scale"}
        np.testing.assert_array_equal(
            decoded.attributes["sparse"].value.values.numpy(), [7]
        )
        assert weight.const_value.name is None


@st.composite
def valid_models(draw):
    shape = draw(st.lists(st.integers(0, 4), max_size=3))
    dtype = draw(st.sampled_from([np.float32, np.float64, np.int8, np.int64, np.bool_]))
    count = int(np.prod(shape))
    items = draw(st.lists(st.integers(-128, 127), min_size=count, max_size=count))
    data = np.asarray(items, dtype=dtype).reshape(shape)
    weight = numpy_helper.from_array(data, "weight")
    if draw(st.booleans()) and dtype != np.bool_:
        weight = helper.make_tensor("weight", weight.data_type, shape, data.ravel())
    output = helper.make_tensor_value_info("out", weight.data_type, shape)
    origin = draw(st.text(max_size=20))
    if draw(st.booleans()):
        nodes = [helper.make_node("Identity", ["weight"], ["out"], doc_string=origin)]
        initializers = [weight]
    else:
        nodes = [
            helper.make_node("Constant", [], ["out"], value=weight, doc_string=origin)
        ]
        initializers = []
    for index in range(draw(st.integers(0, 5))):
        previous = output.name
        output = helper.make_tensor_value_info(f"out{index}", weight.data_type, shape)
        nodes.append(helper.make_node("Identity", [previous], [output.name]))
    proto = helper.make_model(
        helper.make_graph(nodes, "graph", [], [output], initializers),
        opset_imports=[helper.make_opsetid("", 23)],
    )
    proto.metadata_props.add(key="origin", value=origin)
    return proto, data, bool(initializers)


@settings(max_examples=100, deadline=None)
@given(valid_models())
def test_property_valid_model_round_trip(example):
    proto, expected, initializer = example
    checker.check_model(proto)
    model = ir.serde.deserialize_model(proto)
    loaded = fb.deserialize(fb.serialize(model))
    rebuilt = ir.serde.serialize_model(loaded)
    checker.check_model(rebuilt)
    original = ir.serde.serialize_model(model)
    tensor = (
        loaded.graph.initializers["weight"].const_value
        if initializer
        else loaded.graph.node(0).attributes["value"].value
    )
    np.testing.assert_array_equal(tensor.numpy(), expected)
    # Normalize only the representational difference between typed and raw tensor data.
    for candidate in (original, rebuilt):
        t = (
            candidate.graph.initializer[0]
            if initializer
            else candidate.graph.node[0].attribute[0].t
        )
        for field in (
            "raw_data",
            "float_data",
            "double_data",
            "int32_data",
            "int64_data",
        ):
            t.ClearField(field)
    assert rebuilt == original


@pytest.mark.skipif(
    not os.environ.get("ONNX_FB_LARGE_TEST"), reason="opt-in 2 GiB integration test"
)
def test_native_vector64_beyond_two_gib(tmp_path):
    size = (1 << 31) + 32
    head = np.zeros(size, dtype=np.uint8)
    head[0], head[-1] = 13, 19
    values = [
        ir.Value(name="head", const_value=ir.Tensor(head, name="head")),
        ir.Value(
            name="tail",
            const_value=ir.Tensor(np.array([23, 29], dtype=np.uint8), name="tail"),
        ),
    ]
    model = ir.Model(
        ir.Graph([], values, nodes=[], initializers=values, opset_imports={"": 23}),
        ir_version=10,
    )
    path = tmp_path / "large.onnx2"
    try:
        fb.save(model, path)
        assert path.stat().st_size > 1 << 31
        table = fb.open_model(path)
        loaded = fb.load(path)
        positions = []
        for index, value in enumerate(values):
            tensor = table.Graph().Initializer(index)
            array = fb.tensor_data(tensor)
            mapping = _mapping(array)
            field = tensor._tab.Pos + tensor._tab.Offset(16)
            relative = struct.unpack_from("<Q", mapping, field)[0]
            vector = field + relative
            positions.append((relative, struct.unpack_from("<Q", mapping, vector)[0]))
            mapped = loaded.graph.initializers[value.name].const_value.numpy()
            assert isinstance(_mapping(mapped), mmap.mmap)
            assert not mapped.flags.writeable
            assert mapped.size == array.size == value.const_value.numpy().size
            assert mapped[0] == array[0] == value.const_value.numpy()[0]
            assert mapped[-1] == array[-1] == value.const_value.numpy()[-1]
        assert positions[0][1] == size
        assert positions[1][0] > 1 << 31
        del tensor, array, mapping, table, mapped, loaded
    finally:
        gc.collect()
        path.unlink(missing_ok=True)
