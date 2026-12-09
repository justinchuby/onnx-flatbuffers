#!/usr/bin/env bash
set -euo pipefail

# For flatc usage, see https://google.github.io/flatbuffers/flatbuffers_guide_using_schema_compiler.html
schema=$1
legacy_schema=$schema
if grep -q '(vector64)' "$schema"; then
    # flatc only generates native vector64 bindings for C++.
    temporary=$(mktemp -d)
    trap 'rm -f "$legacy_schema"; rmdir "$temporary"' EXIT
    legacy_schema="$temporary/$(basename "$schema")"
    sed '/raw_data64:\[ubyte\] (vector64);/d' "$schema" > "$legacy_schema"
fi
flatc -o onnx-flatbuffers/python/ "$legacy_schema" --gen-mutable --python --gen-onefile --python-typing
flatc -o onnx-flatbuffers/cpp "$schema" --gen-mutable --cpp --cpp-std c++17 --no-prefix --scoped-enums --natural-utf8 --gen-compare --gen-name-strings --reflect-types --reflect-names
flatc -o onnx-flatbuffers/rust "$legacy_schema" --gen-mutable --rust --reflect-types --reflect-names
