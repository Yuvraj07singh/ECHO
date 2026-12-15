"""Tests for LandmarkExtractor, Preprocessor, and SequenceBuffer."""

import numpy as np
import pytest

from echo.core.preprocessor import Preprocessor
from echo.core.sequence_buffer import SequenceBuffer


def test_preprocessor_shapes_and_nan_handling():
    pre = Preprocessor(feature_dim=189)
    raw = np.random.randn(189).astype(np.float32)
    raw[0] = np.nan
    raw[5] = np.inf

    out_no_vel = pre.process(raw, compute_velocity=False)
    assert out_no_vel.shape == (189,)
    assert np.all(np.isfinite(out_no_vel))

    out_vel = pre.process(raw, compute_velocity=True)
    assert out_vel.shape == (378,)
    assert np.all(np.isfinite(out_vel))


def test_sequence_buffer_sliding_window():
    buf = SequenceBuffer(max_length=10, feature_dim=189, overlap=5)
    assert not buf.is_ready()

    for i in range(10):
        buf.add_frame(np.full((189,), float(i), dtype=np.float32))

    assert buf.is_ready()
    seq = buf.get_sequence()
    assert seq.shape == (10, 189)

    consumed = buf.consume()
    assert consumed.shape == (10, 189)
    assert len(buf) == 5
    assert not buf.is_ready()


def test_landmark_extractor_blank_frame():
    from echo.core.landmark_extractor import LandmarkExtractor

    extractor = LandmarkExtractor()
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    vec = extractor.extract(blank)
    assert vec.shape == (189,)
    assert vec.dtype == np.float32
    extractor.close()
