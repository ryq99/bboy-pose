"""Tests for bboy_pose.smoothing."""

import numpy as np
import pytest

from bboy_pose import smoothing

_FPS = 30.0


def _times(n: int) -> np.ndarray:
    return np.round(np.arange(n) * 1000.0 / _FPS)


def test_interpolate_gaps_fills_short_gap_linearly():
    values = np.array([0.0, np.nan, np.nan, 3.0])
    filled = smoothing.interpolate_gaps(values, _times(4), max_gap_ms=200)
    np.testing.assert_allclose(filled, [0.0, 1.0, 2.0, 3.0], atol=0.02)


def test_interpolate_gaps_uses_time_not_index():
    values = np.array([0.0, np.nan, 3.0])
    filled = smoothing.interpolate_gaps(
        values, np.array([0, 100, 300]), max_gap_ms=300
    )
    assert filled[1] == pytest.approx(1.0)


def test_interpolate_gaps_leaves_long_gaps_and_ends():
    values = np.array([np.nan, 0.0] + [np.nan] * 10 + [5.0, np.nan])
    filled = smoothing.interpolate_gaps(values, _times(14), max_gap_ms=200)
    assert np.isnan(filled[0]) and np.isnan(filled[-1])
    assert np.isnan(filled[2:12]).all()
    assert not np.isnan(values[1])  # input is not modified
    assert np.isnan(values[2])


def test_interpolate_gaps_works_per_landmark():
    values = np.zeros((3, 33, 2))
    values[1, 5, 0] = np.nan
    values[2, 5, 0] = 2.0
    filled = smoothing.interpolate_gaps(values, _times(3))
    assert filled[1, 5, 0] == pytest.approx(1.0, abs=0.02)
    assert filled.shape == values.shape


def test_one_euro_keeps_constant_signal():
    values = np.full((50, 2), 7.0)
    np.testing.assert_allclose(smoothing.one_euro(values, _times(50)), 7.0)


def test_one_euro_reduces_jitter_when_still():
    rng = np.random.default_rng(0)
    values = 100.0 + rng.normal(0.0, 2.0, size=300)
    smoothed = smoothing.one_euro(values, _times(300), min_cutoff_hz=1.0)
    assert np.std(smoothed[30:]) < 0.5 * np.std(values[30:])


def test_one_euro_beta_reduces_lag_in_fast_motion():
    # A fast linear move: 1000 units per second.
    times = _times(60)
    values = times.astype(float)
    slow = smoothing.one_euro(values, times, min_cutoff_hz=0.5, beta=0.0)
    fast = smoothing.one_euro(values, times, min_cutoff_hz=0.5, beta=0.05)
    lag_slow = np.mean(values[30:] - slow[30:])
    lag_fast = np.mean(values[30:] - fast[30:])
    assert lag_fast < 0.25 * lag_slow


def test_one_euro_zero_phase_removes_lag():
    times = _times(90)
    values = times.astype(float)
    causal = smoothing.one_euro(values, times, min_cutoff_hz=1.0)
    zero_phase = smoothing.one_euro(
        values, times, min_cutoff_hz=1.0, zero_phase=True
    )
    middle = slice(30, 60)
    lag_causal = np.mean(np.abs(values[middle] - causal[middle]))
    lag_zero_phase = np.mean(np.abs(values[middle] - zero_phase[middle]))
    assert lag_zero_phase < 0.1 * lag_causal


def test_one_euro_restarts_after_missing_value():
    values = np.array([0.0, 0.0, np.nan, 50.0, 50.0])
    smoothed = smoothing.one_euro(values, _times(5), min_cutoff_hz=0.1)
    assert np.isnan(smoothed[2])
    assert smoothed[3] == pytest.approx(50.0)


@pytest.mark.parametrize("zero_phase", [False, True])
def test_one_euro_handles_empty_input(zero_phase):
    result = smoothing.one_euro(
        np.zeros((0, 3)), np.zeros(0), zero_phase=zero_phase
    )
    assert result.shape == (0, 3)


@pytest.mark.parametrize(
    "kwargs",
    [{"min_cutoff_hz": 0.0}, {"derivative_cutoff_hz": -1.0}, {"beta": -0.1}],
)
def test_one_euro_rejects_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        smoothing.one_euro(np.zeros(3), _times(3), **kwargs)


@pytest.mark.parametrize(
    "values, timestamps_ms",
    [(np.zeros(3), np.array([0, 100])), (np.zeros(3), np.array([0, 50, 50]))],
)
def test_rejects_bad_timestamps(values, timestamps_ms):
    with pytest.raises(ValueError):
        smoothing.interpolate_gaps(values, timestamps_ms)
    with pytest.raises(ValueError):
        smoothing.one_euro(values, timestamps_ms)


def test_smooth_landmarks_fills_then_smooths():
    points = np.full((10, 33, 2), 10.0)
    points[4, :, :] = np.nan
    smoothed = smoothing.smooth_landmarks(points, _times(10))
    assert not np.isnan(smoothed).any()
    np.testing.assert_allclose(smoothed, 10.0)
