#!/usr/bin/env python3
"""Rewrite an f64 StableHLO text module as the f32 program used on the GPU.

Usage: ir_f32.py IN.mlir[.gz] OUT.mlir

Every f64 tensor becomes f32 and every f64 constant is rounded once to the
nearest f32. Integer and boolean types are untouched. Matrix products ask for
the highest precision: by default XLA runs f32 products as TF32 (about 10
mantissa bits) on Ampere and newer GPUs. Standard library only.
"""
import array
import gzip
import re
import struct
import sys
from pathlib import Path

HEX_BLOB = re.compile(r'dense<"0x([0-9A-Fa-f]+)">')
HEX_SCALAR = re.compile(r'\b0x([0-9A-Fa-f]{16})\b')
F64 = re.compile(r'(?<![A-Za-z0-9_])f64\b|(?<=x)f64\b')


def blob(match):
    values = array.array("d")
    values.frombytes(bytes.fromhex(match.group(1)))
    return 'dense<"0x' + array.array("f", values).tobytes().hex().upper() + '">'


def scalar(match):
    value = struct.unpack(">d", bytes.fromhex(match.group(1)))[0]
    return "0x" + struct.pack(">f", value).hex().upper()


DOT = re.compile(r'precision = \[DEFAULT, DEFAULT\]')


def convert(line):
    if "stablehlo.dot_general" in line:
        line, count = DOT.subn("precision = [HIGHEST, HIGHEST]", line)
        if not count and "HIGHEST" not in line:
            sys.exit(f"ir_f32: dot_general without a precision attribute: {line[:200]}")
    if not F64.search(line):
        return line
    if "stablehlo.constant" in line and re.search(r"tensor<(?:\d+x)*f64>\s*$", line):
        if HEX_BLOB.search(line):
            line = HEX_BLOB.sub(blob, line)
        else:
            line = HEX_SCALAR.sub(scalar, line)
    return F64.sub("f32", line)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    if sys.byteorder != "little":
        sys.exit("ir_f32: little-endian host required")
    source = Path(sys.argv[1])
    opener = gzip.open if source.suffix == ".gz" else open
    with opener(source, "rt") as src, open(sys.argv[2], "w") as dst:
        for line in src:
            line = convert(line)
            if "f64" in line:
                sys.exit(f"ir_f32: f64 left in: {line[:200]}")
            dst.write(line)


if __name__ == "__main__":
    main()
