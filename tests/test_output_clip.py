import numpy as np
import pytest

from src.output_clip import measure_candidate, select_candidates


def test_output_reconstruction_can_reverse_weight_sse_ranking():
    weight = np.array([[1.0, 0.45]])
    inputs = np.array([[3.0, 1.0]])
    clipped, full_range = [measure_candidate(weight, inputs, (2, c, None)) for c in (0.7, 1.0)]
    assert clipped.weight.sum_clip == pytest.approx(0.09)
    assert clipped.weight.sum_round == pytest.approx(0.0625)
    assert clipped.weight.sum_total == pytest.approx(0.1525)
    assert clipped.output.clip == pytest.approx(0.81)
    assert clipped.output.rounding == pytest.approx(0.0625)
    assert clipped.output.cross == pytest.approx(-0.45)
    assert clipped.output.overall == pytest.approx(0.4225)
    assert full_range.output.overall == pytest.approx(0.2025)
    chosen = select_candidates([clipped, full_range], 0.7)
    assert chosen["weight_sse"].threshold == 0.7 and chosen["output_sse"].threshold == 1.0


def test_identity_calibration_recovers_weight_sse_and_zero_cross():
    weight = np.array([[1.0, 0.45], [0.9, 0.1]])
    measured = measure_candidate(weight, np.eye(2), (2, 0.7, None))
    assert measured.output.overall == pytest.approx(measured.weight.sum_total)
    assert measured.output.cross == pytest.approx(0)
