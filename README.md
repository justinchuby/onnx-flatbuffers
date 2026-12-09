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
raw_weights = table.Graph().Initializer(0).RawDataAsNumpy()
```

`serialize(model)` and `deserialize(buffer)` are the in-memory equivalents;
`deserialize` also accepts an existing read-only mmap. The wire format is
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
its views are live. Saving builds the full output in memory.
The Python FlatBuffers builder limits a file to less than 2 GiB.

String tensors and packed sub-byte tensors materialize on the IR path (packed
bytes can still be accessed without copying through `open_model`). External
weights must be embedded in the IR model before saving. Training graphs,
sparse initializers and sparse tensor attributes are outside the `onnx-ir`
round trip. Other schema and IR limits apply, such as opaque types and nested
type denotations. The Python bindings do not verify the full FlatBuffer; open
only trusted files.
