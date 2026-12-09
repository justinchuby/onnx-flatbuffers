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

`serialize(model)` produces a legacy inline FlatBuffer in memory;
`deserialize(buffer)` reads either layout and also accepts an existing read-only mmap. The wire format is
[`onnx_mod.fbs`](onnx-flatbuffers/onnx_mod.fbs) with root `Model` and identifier
`OFBS`, not an embedded ONNX protobuf.

`open_model` maps the file read-only and reads tables on demand. Individual
string accesses allocate bytes; raw tensor vector access exposes a NumPy view.
`load` constructs a normal editable Python IR graph, including a temporary
protobuf representation of graph metadata. Embedded byte-addressable numeric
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
The FlatBuffers metadata builder and the legacy `serialize` API remain
limited to buffers under 2 GiB. Readers in this package accept legacy
`raw_data` and new `raw_data64` files; legacy readers cannot read weights
written by `save`.

Upstream flatc 25.2.10 supports native `vector64` in C++ but rejects Python
and Rust code generation for that schema, and the upstream Python builder
only emits 32-bit offsets. The C++ bindings use upstream
`FlatBufferBuilder64`; the Python adapter writes and reads the native
64-bit field directly, with no native runtime dependency or custom
container. Use `tensor_data` rather than `RawDataAsNumpy()` to read both
formats in Python.
For large buffers, C++ callers using the generated verifier must set
`flatbuffers::Verifier::Options::max_size` greater than the file size.

String tensors and packed sub-byte tensors materialize on the IR path (packed
bytes can still be accessed without copying through `open_model`). External
weights must be embedded in the IR model before saving. Training graphs,
sparse initializers and sparse tensor attributes are outside the `onnx-ir`
round trip. Other schema and IR limits apply, such as opaque types and nested
type denotations. The Python bindings do not verify the full FlatBuffer; open
only trusted files.

Run the property tests with `python -m pytest` after installing `.[test]`.
Set `ONNX_FB_LARGE_TEST=1` to include a real >2 GiB write and mmap check;
allow at least 2 GiB of free disk space and use 64-bit Python.
