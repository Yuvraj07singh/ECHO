"""The static build's helpers: pages get static mode and a matching CSP; weights round-trip;
models shrink to 8-bit weights with the same answers; big files get .gz copies."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def build_static():
    spec = importlib.util.spec_from_file_location("build_static", ROOT / "scripts" / "build_static.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pages_load_static_mode_first_with_a_csp_for_their_inline_scripts(build_static):
    inline = "console.log('hi')"
    html = (
        '<html><head><meta charset="UTF-8" /><title>x</title>'
        f'<script src="/static/js/core.js?v=1"></script></head><body><script>{inline}</script>'
        '<a href="/api/community/dataset?lang=isl">data</a></body></html>'
    )
    out = build_static.static_page(html, "9.9")
    head = out[: out.index("</head>")]
    assert head.index("/static/js/static-mode.js?v=9.9") < head.index("/static/js/core.js")
    digest = base64.b64encode(hashlib.sha256(inline.encode()).digest()).decode()
    assert f"'sha256-{digest}'" in head
    assert "https://api.mymemory.translated.net" in head and "https://*.hf.co" in head
    assert "'wasm-unsafe-eval'" in head
    assert "connect-src 'self' blob:" in head  # the tracker's WebAssembly from the on-device cache
    # Downloads that need the server point at it.
    assert f'href="{build_static.SERVER_URL}/api/community/dataset?lang=isl"' in out


def test_a_page_without_a_charset_is_refused(build_static):
    with pytest.raises(SystemExit):
        build_static.static_page("<html><head></head></html>", "1")


def test_weights_npz_becomes_json_and_float32_bin(build_static, tmp_path):
    w = np.arange(6, dtype=np.float32).reshape(2, 3)
    b = np.array([0.5, -1.5, 2.0], dtype=np.float32)
    np.savez(tmp_path / "m.npz", W0=w, b0=b, labels=np.array(["a", "b", "c"]))
    build_static.npz_to_arrays(tmp_path / "m.npz", tmp_path / "out" / "m", {"note": 1})
    meta = json.loads((tmp_path / "out" / "m.json").read_text(encoding="utf-8"))
    blob = (tmp_path / "out" / "m.bin").read_bytes()
    assert meta["labels"] == ["a", "b", "c"] and meta["meta"] == {"note": 1}
    for name, want in (("W0", w), ("b0", b)):
        a = meta["arrays"][name]
        got = np.frombuffer(blob, dtype="<f4", count=a["size"], offset=a["offset"]).reshape(a["shape"])
        np.testing.assert_array_equal(got, want)


def test_the_engine_ships_every_file_the_worker_imports():
    worker = (ROOT / "web" / "js" / "engine" / "engine-worker.js").read_text(encoding="utf-8")
    for name in ("features.js", "handshape.js", "gesture.js", "language.js", "readers.js", "personal.js", "session.js"):
        assert f"withV('{name}')" in worker
        assert (ROOT / "web" / "js" / "engine" / name).exists()
    assert "withV('../asset-cache.js')" in worker and (ROOT / "web" / "js" / "asset-cache.js").exists()
    for name in ("ort.wasm.min.js", "ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs", "NOTICE.txt"):
        assert (ROOT / "web" / "vendor" / "ort" / name).exists()


def _tiny_model(path: Path) -> np.ndarray:
    """x (1, 4, 64) -> MatMul (64, 96) -> Gemm (transB, 50 outputs): a sign model's shape, small."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    w1 = rng.standard_normal((64, 96)).astype(np.float32) * 0.2
    w1[3, 5] = 4.0  # an outlier: only its own block of 32 may lose precision
    w2 = rng.standard_normal((50, 96)).astype(np.float32) * 0.2
    b2 = rng.standard_normal(50).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w1"], ["h"]),
            helper.make_node("Reshape", ["h", "shape"], ["h2"]),
            helper.make_node("Gemm", ["h2", "w2", "b2"], ["y"], transB=1),
        ],
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 64])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4, 50])],
        [
            numpy_helper.from_array(w1, "w1"),
            numpy_helper.from_array(w2, "w2"),
            numpy_helper.from_array(b2, "b2"),
            numpy_helper.from_array(np.array([4, 96], dtype=np.int64), "shape"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return rng.standard_normal((1, 4, 64)).astype(np.float32)


def test_models_shrink_to_8_bit_weights_with_the_same_answers(tmp_path):
    import onnx
    import onnxruntime as ort

    spec = importlib.util.spec_from_file_location("quantize_model", ROOT / "scripts" / "quantize_model.py")
    quantize = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(quantize)
    x = _tiny_model(tmp_path / "m.onnx")
    info = quantize.quantize_for_browser(tmp_path / "m.onnx", tmp_path / "q.onnx")
    assert info["gemm_rewritten"] == 1 and info["quantized"] == 2
    assert info["bytes_out"] < 0.45 * info["bytes_in"]
    q = onnx.load(str(tmp_path / "q.onnx"))
    assert [n.op_type for n in q.graph.node].count("DequantizeLinear") == 2
    assert not any(n.op_type == "Gemm" for n in q.graph.node)
    floats = [i.name for i in q.graph.initializer if i.data_type == onnx.TensorProto.FLOAT and len(i.dims) == 2]
    assert floats and all(name.endswith("__scale") for name in floats)  # weights are int8, scales per block

    def run(path, fold):
        options = ort.SessionOptions()
        if fold:  # what the browser engine does (readers.js)
            options.add_session_config_entry("session.disable_quant_qdq", "1")
        return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]

    want = run(tmp_path / "m.onnx", False)
    for fold in (False, True):
        got = run(tmp_path / "q.onnx", fold)
        assert np.abs(got - want).max() < 0.02 * np.abs(want).max()
        assert (got.argmax(axis=1) == want.argmax(axis=1)).all()


def test_big_files_get_a_gzip_copy_only_when_it_saves(build_static, tmp_path):
    import gzip

    (tmp_path / "a").mkdir()
    runtime = b"\0asm" + bytes(200_000)  # compresses well
    (tmp_path / "a" / "x.wasm").write_bytes(runtime)
    (tmp_path / "a" / "y.onnx").write_bytes(np.random.default_rng(0).bytes(50_000))  # does not
    (tmp_path / "a" / "z.js").write_bytes(bytes(50_000))  # not a big-file type
    count, saved = build_static.gzip_copies(tmp_path)
    assert count == 1 and saved > 150_000
    assert gzip.decompress((tmp_path / "a" / "x.wasm.gz").read_bytes()) == runtime
    assert not (tmp_path / "a" / "y.onnx.gz").exists() and not (tmp_path / "a" / "z.js.gz").exists()
    # The same bytes every build (no timestamp inside), so an unchanged file uploads as unchanged.
    first = (tmp_path / "a" / "x.wasm.gz").read_bytes()
    build_static.gzip_copies(tmp_path)
    assert (tmp_path / "a" / "x.wasm.gz").read_bytes() == first
