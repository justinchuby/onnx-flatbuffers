# onnx-flatbuffers

Save and load [`onnx-ir`](https://onnx.ai/ir-py/) models in a FlatBuffers format
that memory-maps embedded weights. The codec works directly with ONNX IR;
FlatBuffers files are not ONNX protobuf files.

## Install

```sh
pip install onnx-flatbuffers
```

The examples below target the **unreleased** version. To try it, clone this
repository and run `pip install .` from the checkout.

## Save and load

```python
import numpy as np
import onnx_ir as ir
import onnx_flatbuffers as fb

weight = ir.Value(
    name="weight", const_value=ir.Tensor(np.array([1, 2], dtype=np.float32))
)
graph = ir.Graph([], [weight], nodes=[], initializers=[weight], opset_imports={"": 23})
model = ir.Model(graph, ir_version=10)

fb.save(model, "model.onnx2")
loaded = fb.load("model.onnx2")
print(loaded.graph.initializers["weight"].const_value.numpy())  # [1. 2.]

# Read the same weights without constructing an IR graph.
table = fb.open_model("model.onnx2")
raw = fb.tensor_data(table.Graph().Initializer(0))
assert not raw.flags.writeable
```

To convert an existing ONNX model, use `fb.save(ir.load("model.onnx"), "model.onnx2")`.
For in-memory files, use `fb.serialize(model)` and `fb.deserialize(buffer)`.

## What is memory-mapped?

`fb.open_model` maps the file read-only and accesses tables on demand.
`fb.load` builds an editable Python IR graph, but embedded byte-addressable
numeric tensors remain read-only NumPy views of the mapping. Live views retain
the mapping even after the model is gone. Do not overwrite or truncate the file
while any mapped views are live.

String tensors materialize when loaded into IR. Packed sub-byte tensors expose
a zero-copy `numpy_packed()` view; `numpy()` unpacks them. Use `save` for large
models: it streams payloads and supports files over 2 GiB with 64-bit Python,
while FlatBuffers metadata itself must fit below 2 GiB. Some tensor
implementations may materialize their bytes when saving.

The Python reader does not verify the entire FlatBuffer; open only trusted files.

## External weights

- **Sidecars:** Existing `ir.ExternalTensor` references retain their file paths
  and byte ranges. Saving does not copy or embed the sidecar. `fb.load` resolves
  relative paths against the model file's directory; pass `base_dir` to
  `fb.deserialize` when loading a buffer. Preserve the relative layout when
  moving the model and its weights.
  Sidecar paths must stay below that directory: absolute paths, parent
  traversal, and symlinks resolving outside it are rejected. Only load models
  and sidecar directories you trust; do not modify links while weights are in use.
- **Runtime-resolved weights (unreleased):** Use
  `fb.RuntimeTensor("weight", ir.DataType.FLOAT, ir.Shape([2]))` as an
  initializer's `const_value` to store a named reference without a file path.
  Saving and loading do not look for a weight file. Before execution, the
  consuming runtime must supply matching data, for example by replacing the
  initializer's `const_value` with an `ir.Tensor`. Initializers use the graph
  value name as their lookup name; other tensors keep their own names.

## Format compatibility

This unreleased checkout writes `OFB3` files, which are not compatible with
files written by the current PyPI release. Use the same version to write and
read files; do not assume compatibility between unreleased revisions that
share an identifier. To migrate, regenerate the file from the original ONNX
model with the intended reader version.

The IR codec does not represent every ONNX field. It does not expose training
graphs, sparse initializers, segmented tensors, map/opaque types, or arbitrary
Python `meta` entries. Graph quantization annotations and function initializers
are stored; function quantization annotations are not. A loaded function body
uses the function's name rather than storing a separate graph name.
Subgraphs inherit their enclosing model or function's opset imports. Value
information stores shapes through tensor type variants, not as standalone shapes
or cached constants.

## Contributing

Install with `pip install -e ".[test]"`, then run `python -m pytest`.
Set `ONNX_FB_LARGE_TEST=1` to exercise a real >2 GiB write and mmap; use
64-bit Python and allow at least 3 GiB of free disk space.

Regenerate [`onnx_mod.fbs`](onnx-flatbuffers/onnx_mod.fbs) with
`python tools/generate_schema.py`, then run
`bash tools/generate.sh onnx-flatbuffers/onnx_mod.fbs` with flatc from the
`v25.12.19-2026-02-06-03fffb2` FlatBuffers release.
The generator checks the pinned upstream ONNX proto checksum and requires every
field to be mapped or explicitly excluded. Append fields in
`tools/schema_layout.py` without reordering existing fields or union tags.

Embedded numeric data uses native `vector64` bytes, not protobuf typed numeric
arrays. The pinned flatc generates native `vector64` bindings only for C++; the
Python codec handles that field directly, and Python and Rust generated bindings
expose metadata. C++ callers verifying a large file must set
`flatbuffers::Verifier::Options::max_size` greater than the file size.
