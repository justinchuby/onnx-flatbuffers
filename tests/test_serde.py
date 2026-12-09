import gc
import mmap
import weakref

import numpy as np
import onnx_ir as ir
import pytest
from onnx import TensorProto, ValueInfoProto, helper, numpy_helper

import onnx_flatbuffers as fb


def _model():
    weight = np.arange(6, dtype=np.float32).reshape(2, 3)
    initializer = helper.make_tensor("weight", TensorProto.FLOAT, [2, 3], weight.ravel())
    constant = helper.make_node(
        "Constant", [], ["output"], value=numpy_helper.from_array(weight + 1)
    )
    branch = helper.make_graph(
        [constant], "branch", [], [helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 3])]
    )
    cond = helper.make_tensor_value_info("cond", TensorProto.BOOL, [])
    output = helper.make_tensor_value_info("result", TensorProto.FLOAT, ["batch", 3])
    graph = helper.make_graph(
        [helper.make_node("If", ["cond"], ["result"], then_branch=branch, else_branch=branch)],
        "graph", [cond], [output], [initializer],
    )
    opset = helper.make_opsetid("", 23)
    function = helper.make_function(
        "test", "ConstantFunction", [], ["output"], [constant], [opset],
        attributes=["required"],
        attribute_protos=[
            helper.make_attribute("default", numpy_helper.from_array(np.array(42, dtype=np.int64)))
        ],
    )
    proto = helper.make_model(graph, opset_imports=[opset], functions=[function], producer_name="test")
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

    table = fb.open_model(path)
    raw = table.Graph().Initializer(0).RawDataAsNumpy()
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
        array_attr = node.attributes[branch].value.node(0).attributes["value"].value.numpy()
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


def test_binary_strings_and_packed_weights():
    payload = [b"\xff\x00", b"hello"]
    strings = TensorProto(name="strings", data_type=TensorProto.STRING, dims=[2], string_data=payload)
    packed = helper.make_tensor("packed", TensorProto.UINT4, [3], [1, 2, 15])
    empty = numpy_helper.from_array(np.empty((0, 2), dtype=np.float64), "empty")
    model = helper.make_model(helper.make_graph([], "g", [], [], [strings, packed, empty]))
    loaded = fb.deserialize(fb.serialize(ir.serde.deserialize_model(model)))
    initializers = loaded.graph.initializers
    assert list(initializers["strings"].const_value.string_data()) == payload
    np.testing.assert_array_equal(initializers["packed"].const_value.numpy(), [1, 2, 15])
    assert initializers["empty"].const_value.numpy().shape == (0, 2)


def test_nested_types_and_zero_valued_attributes():
    value = ValueInfoProto(name="x")
    tensor = value.type.optional_type.elem_type.sequence_type.elem_type.tensor_type
    tensor.elem_type = TensorProto.FLOAT
    tensor.shape.dim.add(dim_value=0, denotation="DATA_BATCH")
    tensor.shape.dim.add(dim_param="width")
    node = helper.make_node("Custom", ["x", ""], ["y"], domain="test", axis=0, alpha=-0.0)
    output = ValueInfoProto(name="y", type=value.type)
    proto = helper.make_model(
        helper.make_graph([node], "g", [value], [output]),
        opset_imports=[helper.make_opsetid("test", 1)],
    )
    model = ir.serde.deserialize_model(proto)
    loaded = fb.deserialize(fb.serialize(model))
    assert ir.serde.serialize_model(loaded) == ir.serde.serialize_model(model)
    assert np.signbit(loaded.graph.node(0).attributes["alpha"].value)


def test_reject_non_model_and_external_weights(tmp_path):
    path = tmp_path / "invalid.onnx2"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        fb.open_model(path)
    with pytest.raises(ValueError, match="identifier"):
        fb.deserialize(b"not a model")

    model, _ = _model()
    value = model.graph.initializers["weight"]
    value.const_value = ir.ExternalTensor(
        "weights.bin", None, None, name=value.name, dtype=value.dtype, shape=value.shape
    )
    with pytest.raises(ValueError, match="embed"):
        fb.serialize(model)
