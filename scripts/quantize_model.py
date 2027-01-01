#!/usr/bin/env python
"""Shrink an Echo ONNX model for the browser: 8-bit weights, the same answers, the same speed.

    python scripts/quantize_model.py models/asl_signs.onnx data/candidates/asl-w8/asl_signs.onnx

The browser downloads a model before it can read a sign, so size is waiting time.  Each weight
matrix is stored as int8 with one scale per block of 32 numbers, behind a DequantizeLinear node
(ONNX opset 21 blocked quantization): about 30% of the float32 size.  The browser engine turns
them back into float32 once, when the model loads (session option ``session.disable_quant_qdq``
lets ONNX Runtime fold the DequantizeLinear nodes into constants), so the model then runs as fast
as before.

Tried and dropped:

* quantizing the numbers flowing between layers as well (ONNX Runtime's dynamic quantization):
  the first layer reads the raw hand and body numbers, whose ranges differ a lot, and the ISL
  sign model fell from 98% to 51% on clips as filmed;
* one scale per output channel instead of per block (works at opset 17): a little lower on both
  ISL tests (signs 98.4% -> 98.2%, fluent sentences 80.0% -> 79.0% of 300), where blocks of 32
  matched full precision (fluent: 80.7% vs 80.6% of 1,000 sentences, the same word error rate);
* MatMulNBits (weight-only, blocks of 32): as accurate, but it unpacks the weights on every run,
  so each model call took 20-70% longer in the browser.

Gemm layers (the sign models' output head, attention out-projections) are rewritten as
MatMul + Add first, so their weights are stored the same way; the head of the 2,930-sign ASL
model alone is 3 MB.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def _gemm_to_matmul(model: onnx.ModelProto) -> int:
    """Rewrite Gemm(A, const B, const C) as MatMul(A, B') + C, in place.  → how many."""
    g = model.graph
    inits = {i.name: i for i in g.initializer}
    nodes = []
    done = 0
    for n in g.node:
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        ok = (
            n.op_type == "Gemm"
            and len(n.input) >= 2
            and n.input[1] in inits
            and (len(n.input) < 3 or not n.input[2] or n.input[2] in inits)
            and attrs.get("transA", 0) == 0
            and float(attrs.get("alpha", 1.0)) == 1.0
            and float(attrs.get("beta", 1.0)) == 1.0
        )
        if not ok:
            nodes.append(n)
            continue
        w = numpy_helper.to_array(inits[n.input[1]])
        if attrs.get("transB", 0):
            w = np.ascontiguousarray(w.T)
        wname = f"{n.input[1]}__mm"
        g.initializer.append(numpy_helper.from_array(w, wname))
        has_bias = len(n.input) >= 3 and n.input[2]
        mm_out = f"{n.output[0]}__mm" if has_bias else n.output[0]
        nodes.append(helper.make_node("MatMul", [n.input[0], wname], [mm_out], name=f"{n.name}__mm"))
        if has_bias:
            nodes.append(helper.make_node("Add", [mm_out, n.input[2]], [n.output[0]], name=f"{n.name}__add"))
        done += 1
    del g.node[:]
    g.node.extend(nodes)
    # Drop initializers nothing reads any more (the original Gemm weights).
    used = {x for n in g.node for x in n.input}
    keep = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(keep)
    return done


MIN_SIZE = 4096  # smaller weights (biases, norms, depthwise kernels) stay float32
BLOCK = 32
OPSET = 21  # blocked DequantizeLinear
QUANTIZE = ("MatMul", "Conv")


def _blocked(w: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """w → (int8 weights, float32 scales with dim ceil(w.shape[axis] / BLOCK) on axis)."""
    w = np.moveaxis(w.astype(np.float32), axis, 0)
    n = w.shape[0]
    blocks = -(-n // BLOCK)
    padded = np.zeros((blocks * BLOCK, *w.shape[1:]), dtype=np.float32)
    padded[:n] = w
    peak = np.abs(padded.reshape(blocks, BLOCK, *w.shape[1:])).max(axis=1)
    scale = np.where(peak > 0, peak / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / np.repeat(scale, BLOCK, axis=0)[:n]), -127, 127).astype(np.int8)
    return np.moveaxis(q, 0, axis), np.moveaxis(scale, 0, axis)


def quantize_for_browser(src: Path, dst: Path) -> dict:
    """MatMul and Conv weights → int8 + a scale per block of 32 + DequantizeLinear.  → a summary."""
    from onnx import version_converter

    model = onnx.load(str(src))
    gemms = _gemm_to_matmul(model)
    model = version_converter.convert_version(model, OPSET)
    g = model.graph
    inits = {i.name: i for i in g.initializer}
    # weight name → the axis its blocks run along: the inputs summed over (MatMul B is (in, out);
    # Conv W is (out, in, k))
    targets: dict[str, int] = {}
    for n in g.node:
        if n.op_type in QUANTIZE and len(n.input) > 1 and n.input[1] in inits:
            w = inits[n.input[1]]
            axis = 0 if n.op_type == "MatMul" else 1
            if (
                int(np.prod(w.dims)) >= MIN_SIZE
                and w.data_type == onnx.TensorProto.FLOAT
                and w.dims[axis] >= BLOCK
                and targets.get(n.input[1], axis) == axis
            ):
                targets[n.input[1]] = axis
    readers: dict[str, list] = {}
    for n in g.node:
        for x in n.input:
            readers.setdefault(x, []).append(n)
    new_inits = []
    dq_nodes = []
    for name, axis in targets.items():
        q, scale = _blocked(numpy_helper.to_array(inits[name]), axis)
        new_inits += [numpy_helper.from_array(q, f"{name}__q"), numpy_helper.from_array(scale, f"{name}__scale")]
        out = f"{name}__dq"
        dq_nodes.append(
            helper.make_node(
                "DequantizeLinear", [f"{name}__q", f"{name}__scale"], [out], name=out, axis=axis, block_size=BLOCK
            )
        )
        for n in readers.get(name, []):
            for i, x in enumerate(n.input):
                if x == name:
                    n.input[i] = out
    keep = [i for i in g.initializer if i.name not in targets]
    del g.initializer[:]
    g.initializer.extend(keep + new_inits)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(dq_nodes + nodes)
    onnx.checker.check_model(model)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    return {
        "gemm_rewritten": gemms,
        "quantized": len(targets),
        "bytes_in": src.stat().st_size,
        "bytes_out": dst.stat().st_size,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    args = ap.parse_args()
    info = quantize_for_browser(args.src, args.dst)
    print(
        f"{args.src.name}: {info['bytes_in'] / 1e6:.1f} MB -> {info['bytes_out'] / 1e6:.1f} MB "
        f"({info['quantized']} layers in 8 bits, {info['gemm_rewritten']} Gemm rewritten)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
