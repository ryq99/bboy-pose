"""Temporal smoothing and gap filling for landmark time series.

Pose models jitter from frame to frame and lose the dancer for a few frames
during fast power moves. Both hurt velocity-based analysis: jitter looks like
motion during a freeze, and gaps break rotation counting. This module fills
short gaps and smooths what remains.

Values are arrays of shape (T, ...), with time on the first axis and NaN where
a landmark is missing, typically landmark coordinates of shape (T, 33, D).
Timestamps are milliseconds of shape (T,), strictly increasing.

The smoother is the One Euro filter (Casiez, Roussel and Vogel, CHI 2012). Its
cutoff frequency rises with speed, so it smooths hard while the body is still
(freezes) and lags little while it moves fast (power moves). That fits
breaking better than a fixed-window filter such as Savitzky-Golay, which must
trade freeze jitter against blurring a fast spin with one window size.

A causal One Euro filter still lags behind continuous fast motion. Clips are
processed offline, so `smooth_landmarks` averages a forward and a backward
pass by default, which removes most of the lag.
"""

import numpy as np


def _check(
    values: np.ndarray, timestamps_ms: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Converts inputs to float arrays and validates their shapes and times."""
    values = np.asarray(values, dtype=np.float64)
    seconds = np.asarray(timestamps_ms, dtype=np.float64) / 1000.0
    if seconds.ndim != 1 or len(seconds) != len(values):
        raise ValueError(
            "timestamps_ms must be 1-D and match values in length."
        )
    if np.any(np.diff(seconds) <= 0):
        raise ValueError("timestamps_ms must be strictly increasing.")
    return values, seconds


def interpolate_gaps(
    values: np.ndarray, timestamps_ms: np.ndarray, max_gap_ms: float = 200.0
) -> np.ndarray:
    """Fills short runs of missing values by linear interpolation in time.

    Each element along the trailing axes is filled independently. A run of
    NaNs is filled only if the time between the valid samples on either side
    is at most `max_gap_ms`; longer gaps and NaNs at either end of the series
    stay NaN, because guessing across them would invent motion.

    Args:
        values: Array of shape (T, ...) with NaN for missing values.
        timestamps_ms: Strictly increasing times of shape (T,).
        max_gap_ms: Longest span, between the valid samples around a gap, that
            is filled.

    Returns:
        A new array of the same shape with short gaps filled.

    Raises:
        ValueError: If shapes disagree or times don't increase.
    """
    values, seconds = _check(values, timestamps_ms)
    filled = values.copy()
    flat = filled.reshape(len(filled), -1)
    max_gap_s = max_gap_ms / 1000.0
    for column in range(flat.shape[1]):
        series = flat[:, column]
        valid = np.flatnonzero(~np.isnan(series))
        if len(valid) < 2:
            continue
        for left, right in zip(valid[:-1], valid[1:]):
            if right - left > 1 and seconds[right] - seconds[left] <= max_gap_s:
                inner = slice(left + 1, right)
                series[inner] = np.interp(
                    seconds[inner],
                    [seconds[left], seconds[right]],
                    [series[left], series[right]],
                )
    return filled


def _alpha(cutoff_hz: np.ndarray | float, dt: float) -> np.ndarray:
    """Exponential smoothing factor for a first-order low-pass filter."""
    tau = 1.0 / (2.0 * np.pi * np.asarray(cutoff_hz))
    return 1.0 / (1.0 + tau / dt)


def one_euro(
    values: np.ndarray,
    timestamps_ms: np.ndarray,
    min_cutoff_hz: float = 1.0,
    beta: float = 0.0,
    derivative_cutoff_hz: float = 1.0,
    zero_phase: bool = False,
) -> np.ndarray:
    """Smooths a time series with the One Euro filter.

    By default the filter is causal (each output uses only the past), so it
    can run on live video, but it lags behind fast motion. For offline clips,
    `zero_phase=True` averages a forward and a backward pass, which cancels
    most of that lag. A NaN input resets the filter for that element, and the
    output stays NaN there.

    Args:
        values: Array of shape (T, ...) with NaN for missing values.
        timestamps_ms: Strictly increasing times of shape (T,).
        min_cutoff_hz: Cutoff frequency when the signal is still. Lower
            values remove more jitter during freezes but add lag.
        beta: How fast the cutoff rises with speed. Higher values reduce lag
            in fast moves. It depends on the units of `values`: speed is
            measured in value units per second, so a beta tuned for pixel
            coordinates is far too small for normalized ones.
        derivative_cutoff_hz: Cutoff frequency for the speed estimate.
        zero_phase: If true, average forward and backward passes. Needs the
            whole series, so it's for offline use only.

    Returns:
        The smoothed array, same shape as `values`.

    Raises:
        ValueError: If shapes disagree, times don't increase or a parameter
            is negative or zero where it can't be.
    """
    values, seconds = _check(values, timestamps_ms)
    if min_cutoff_hz <= 0 or derivative_cutoff_hz <= 0:
        raise ValueError("Cutoff frequencies must be positive.")
    if beta < 0:
        raise ValueError("beta must be non-negative.")
    params = (min_cutoff_hz, beta, derivative_cutoff_hz)
    forward = _one_euro_causal(values, seconds, *params)
    if not zero_phase or len(values) == 0:
        return forward
    reversed_seconds = seconds[-1] - seconds[::-1]
    backward = _one_euro_causal(values[::-1], reversed_seconds, *params)[::-1]
    return (forward + backward) / 2.0


def _one_euro_causal(
    values: np.ndarray,
    seconds: np.ndarray,
    min_cutoff_hz: float,
    beta: float,
    derivative_cutoff_hz: float,
) -> np.ndarray:
    """Runs one forward pass of the One Euro filter; see `one_euro`."""
    output = np.full_like(values, np.nan)
    if len(values) == 0:
        return output
    previous = np.full(values.shape[1:], np.nan)
    previous_speed = np.zeros(values.shape[1:])
    for t, current in enumerate(values):
        restart = np.isnan(previous)
        if t == 0:
            dt = None
        else:
            dt = seconds[t] - seconds[t - 1]
        if dt is not None:
            speed = (current - previous) / dt
            a_d = _alpha(derivative_cutoff_hz, dt)
            speed = np.where(
                restart, 0.0, a_d * speed + (1 - a_d) * previous_speed
            )
            cutoff = min_cutoff_hz + beta * np.abs(speed)
            a = _alpha(cutoff, dt)
            smoothed = np.where(
                restart, current, a * current + (1 - a) * previous
            )
        else:
            speed = np.zeros(values.shape[1:])
            smoothed = current.copy()
        missing = np.isnan(current)
        smoothed = np.where(missing, np.nan, smoothed)
        previous = smoothed
        previous_speed = np.where(missing, 0.0, speed)
        output[t] = smoothed
    return output


def smooth_landmarks(
    points: np.ndarray,
    timestamps_ms: np.ndarray,
    max_gap_ms: float = 200.0,
    min_cutoff_hz: float = 3.0,
    beta: float = 0.005,
    zero_phase: bool = True,
) -> np.ndarray:
    """Fills short gaps, then applies the One Euro filter for offline clips.

    The defaults suit landmarks in pixels at about 30 fps. They were picked
    on a synthetic spinning clip and are a starting point until the labeled
    evaluation set (README backlog F5) exists.

    Args:
        points: Landmarks of shape (T, NUM_LANDMARKS, D) in pixels, NaN where
            missing.
        timestamps_ms: Strictly increasing times of shape (T,).
        max_gap_ms: Longest gap to fill; see `interpolate_gaps`.
        min_cutoff_hz: See `one_euro`.
        beta: See `one_euro`; tuned for pixel units.
        zero_phase: See `one_euro`.

    Returns:
        Smoothed landmarks of the same shape.
    """
    filled = interpolate_gaps(points, timestamps_ms, max_gap_ms=max_gap_ms)
    return one_euro(
        filled,
        timestamps_ms,
        min_cutoff_hz=min_cutoff_hz,
        beta=beta,
        zero_phase=zero_phase,
    )
