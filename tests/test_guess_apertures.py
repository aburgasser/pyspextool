"""Test that apertures found with `guess` stay close to the guess positions."""
import numpy as np

from pyspextool.extract.core import find_spatialprofile_peaks


def _peaks(centers, heights, guesses, noise=0.002):
    angles = np.arange(0, 15, 0.15)
    profile = sum(h * np.exp(-0.5 * ((angles - c) / 0.4) ** 2)
                  for c, h in zip(centers, heights))
    profile = profile + np.random.default_rng(3).normal(0, noise, angles.size)
    info = {"angles": angles, "profile": profile,
            "uncertainty": np.full(angles.size, noise)}
    return find_spatialprofile_peaks(
        [info], {"method": "guess", "value": np.array([guesses])})


def test_guess_finds_both_peaks():
    out = _peaks([3.9, 11.0], [1.0, -1.0], [3.5, 11.5])
    np.testing.assert_allclose(out["peak_positions"][0], [3.9, 11.0], atol=0.05)
    assert list(out["peak_signs"][0]) == [1, -1]


def test_guess_does_not_move_to_the_other_peak():
    # Only one trace is visible: the second aperture must stay near its guess.
    out = _peaks([3.9], [1.0], [3.7, 11.2])
    first, second = out["peak_positions"][0]
    assert abs(first - 3.9) < 0.05
    assert abs(second - 11.2) <= 2.0


def test_close_guesses_stay_apart():
    out = _peaks([5.0], [1.0], [5.0, 6.5])
    assert np.diff(out["peak_positions"][0])[0] > 0.5


def test_single_guess():
    out = _peaks([7.4], [1.0], [7.0])
    assert abs(out["peak_positions"][0, 0] - 7.4) < 0.05
