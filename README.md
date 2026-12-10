# onnx-flatbuffers

Serialize an [`onnx-ir`](https://onnx.ai/ir-py/) model to a FlatBuffers file with
embedded weights:

```python
import onnx_ir as ir
import onnx_flatbuffers as fb

model = ir.load("model.onnx")
fb.save(model, "model.onnx2")
mapped_model = fb.load("model.onnx2")

# Or access FlatBuffers tables directly, without constructing an IR graph.
table = fb.open_model("model.onnx2")
raw_weights = fb.tensor_data(table.Graph().Initializer(0))
```

`serialize(model)` returns the same format as `save`, as in-memory bytes.
`deserialize(buffer)` also accepts an existing read-only mmap. The wire format is
[`onnx_mod.fbs`](onnx-flatbuffers/onnx_mod.fbs) with root `Model` and identifier
`OFB3`, not an embedded ONNX protobuf. Older wire layouts are not supported.

`open_model` maps the file read-only and reads tables on demand. Individual
string accesses allocate bytes; raw tensor vector access exposes a NumPy view.
`load` constructs an editable Python IR graph directly from the FlatBuffers
tables, without creating an ONNX protobuf or using the IR proto serde.
Embedded byte-addressable numeric
weights (initializers and tensor attributes, including inside subgraphs and
functions) are read-only NumPy views of the same mapping, not protobuf copies.
The mapping stays alive with the table or any surviving tensor/array view,
even after the model is gone. Don't overwrite or truncate a mapped file while
its views are live.

`save` writes a single native FlatBuffer with `Tensor.raw_data64`, a
`vector64` of bytes: both the offset from the table field and the vector's
length are little-endian 64-bit values. It streams payloads after the
FlatBuffer metadata and can exceed 2 GiB with 64-bit Python. Contiguous
little-endian NumPy-backed tensors are written without making a full payload
copy; other tensor implementations may materialize a payload while writing.
The FlatBuffers metadata builder remains limited to buffers under 2 GiB.
Use `save` rather than `serialize` for large models to avoid holding the
complete encoded file in memory. Older `OFBS` files are not supported.

Upstream flatc 25.2.10 supports native `vector64` in C++ but rejects Python
and Rust code generation for that schema, and the upstream Python builder
only emits 32-bit offsets. The C++ bindings use upstream
`FlatBufferBuilder64`; the Python adapter writes and reads the native
64-bit field directly, with no native runtime dependency or custom
container. Use `tensor_data` to read weights from a mapped table in Python.
For large buffers, C++ callers using the generated verifier must set
`flatbuffers::Verifier::Options::max_size` greater than the file size.

String tensors materialize on the IR path. Packed sub-byte tensors retain a
zero-copy `numpy_packed()` view; `numpy()` unpacks their values. External
tensor locations, offsets, and lengths are preserved without embedding or
copying sidecar files. An `ExternalData` table marks a tensor as external;
byte offsets and lengths are optional unsigned integers. Dimensions contain
either a size (including zero), a symbol, or neither for an unknown dimension.
An external table with no location instead describes a named runtime tensor.
Construct one with `fb.RuntimeTensor(name, dtype, shape)`. Saving and loading
the reference does not access a sidecar or invent a path. Before execution,
the consuming runtime must supply the matching tensor by name, dtype and
shape (for example, replace the initializer's `const_value` with an `ir.Tensor`).
Initializer tensors use the graph value's name on disk, as in TensorProto;
tensors outside initializers keep their own names.
`load` resolves relative sidecar locations against the
model file's directory; pass `base_dir` to `deserialize` for in-memory data.
Keep the same relative sidecar layout when moving models. The IR codec does
not expose proto-only state such as training graphs, sparse initializers,
segmented tensors, map/opaque types, or extra external-data keys not stored
by `onnx_ir.ExternalTensor`. Sparse tensor attributes use the public
`SparseTensorProtocol`. Arbitrary Python `meta` entries are not serialized;
ONNX graph quantization annotations are. Subgraphs inherit their enclosing
model or function's opset imports. Function graph names and quantization
annotations are not stored, but function initializers are. Value information
does not store constants or standalone shapes; tensor type variants retain
their shapes.
The schema includes protobuf-derived fields beyond those the IR codec can
materialize.
The Python bindings do not verify the full FlatBuffer; open only trusted files.

Run the property tests with `python -m pytest` after installing `.[test]`.
Set `ONNX_FB_LARGE_TEST=1` to include a real >2 GiB write and mmap check;
allow at least 2 GiB of free disk space and use 64-bit Python.

To regenerate the schema and bindings, run `python tools/generate_schema.py`
then `bash tools/generate.sh onnx-flatbuffers/onnx_mod.fbs` with flatc 25.2.10.
The schema generator verifies the pinned upstream proto checksum, reads the
compiled descriptor, and requires every field to be mapped. Append fields to
`tools/schema_layout.py` without reordering existing fields or union tags.
The layout also specifies intentional wire overrides, including `vector64`
for raw tensor bytes and the ONNX type and dimension oneofs.
Protobuf's typed numeric arrays and tensor segments are intentionally excluded;
embedded numeric tensors use only `raw_data64`.
