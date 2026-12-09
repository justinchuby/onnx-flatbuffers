#!/usr/bin/env bash
set -euo pipefail

# For flatc usage, see https://google.github.io/flatbuffers/flatbuffers_guide_using_schema_compiler.html
schema=$1
metadata_schema=$schema
if grep -q 'vector64' "$schema"; then
    # flatc only generates native vector64 bindings for C++.
    temporary=$(mktemp -d)
    trap 'rm -f "$metadata_schema"; rmdir "$temporary"' EXIT
    metadata_schema="$temporary/$(basename "$schema")"
    sed '/raw_data64:\[ubyte\]/s/, vector64/, deprecated/; /raw_data64:\[ubyte\]/s/raw_data64:\[ubyte\]/raw_data64_placeholder:ulong/' \
        "$schema" > "$metadata_schema"
fi
flatc -o onnx-flatbuffers/python/ "$metadata_schema" --gen-mutable --python --gen-onefile --python-typing
flatc -o onnx-flatbuffers/cpp "$schema" --gen-mutable --cpp --cpp-std c++17 --no-prefix --scoped-enums --natural-utf8 --gen-compare --gen-name-strings --reflect-types --reflect-names
flatc -o onnx-flatbuffers/rust "$metadata_schema" --gen-mutable --rust --reflect-types --reflect-names
if [ "$(basename "$schema")" = onnx_mod.fbs ]; then
    # Older flatc emits forward annotations without delaying their evaluation.
    sed -i '1a from __future__ import annotations' onnx-flatbuffers/python/onnx_mod_generated.py
    awk 'NF { if (NR > last + 1 && last) print ""; print; last = NR }' \
        onnx-flatbuffers/python/onnx_mod_generated.py > src/onnx_flatbuffers/fbs.py
    cp onnx-flatbuffers/python/onnx_mod_generated.pyi src/onnx_flatbuffers/fbs.pyi
fi
