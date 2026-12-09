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
`OFB2`, not an embedded ONNX protobuf.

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

String tensors and packed sub-byte tensors materialize on the IR path (packed
bytes can still be accessed without copying through `open_model`). External
tensor locations, offsets, and lengths are preserved without embedding or
copying sidecar files. `load` resolves relative sidecar locations against the
model file's directory; pass `base_dir` to `deserialize` for in-memory data.
Keep the same relative sidecar layout when moving models. Training graphs,
sparse initializers and sparse tensor attributes are outside the `onnx-ir`
round trip. Map and opaque types are not supported by `onnx-ir` serde.
The round trip targets ONNX model semantics, not Python-only IR state such as
arbitrary `meta` entries, per-node operator version overrides, or a function's
internal graph name. ONNX op versions are carried by opset imports; ONNX
quantization annotations are serialized even though `onnx-ir` stores them in
`meta`. Upstream [serde](https://github.com/onnx/ir-py/blob/7c31e12fb31a852e1746f66dc2db5cff905a8ec5/src/onnx_ir/serde.py)
normalizes some protobuf presence and omits metadata disallowed by the model IR
version, such as device configurations before IR 11.
The Python bindings do not verify the full FlatBuffer; open only trusted files.

Run the property tests with `python -m pytest` after installing `.[test]`.
Set `ONNX_FB_LARGE_TEST=1` to include a real >2 GiB write and mmap check;
allow at least 2 GiB of free disk space and use 64-bit Python.
