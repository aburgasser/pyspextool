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


def test_auto_positive_peaks_only():
    # Three stars, and a negative peak from a star in the sky image
    angles = np.arange(0, 15, 0.15)
    profile = sum(h * np.exp(-0.5 * ((angles - c) / 0.4) ** 2)
                  for c, h in zip([1.4, 4.0, 7.3, 10.3], [-0.6, 0.2, 1.0, 0.7]))
    info = {"angles": angles, "profile": profile,
            "uncertainty": np.full(angles.size, 0.002)}
    out = find_spatialprofile_peaks([info], {"method": "auto", "value": 3},
                                    positive=True)
    np.testing.assert_allclose(out["peak_positions"][0], [4.0, 7.3, 10.3], atol=0.1)
    assert list(out["peak_signs"][0]) == [1, 1, 1]


def test_fixed_positions_are_not_rounded():
    # `fixed` uses the positions as they are, in every order
    import pyspextool as ps
    from pyspextool.extract import config
    from pyspextool.extract.trace_apertures import trace_apertures

    ps.pyspextool_setup("spex")
    positions = np.tile([3.5, 5.9, 9.9], (2, 1))
    config.state.update({
        "select_done": True, "do_all_steps": False, "orders": np.array([5, 6]),
        "doorders": np.array([1, 1]), "aperture_positions": positions,
        "aperture_type": "fixed"})
    trace_apertures(verbose=False, qa_show=False, qa_write=False)
    np.testing.assert_allclose(config.state["tracecoeffs"][:, 0], positions.ravel())
    assert np.all(config.state["tracecoeffs"][:, 1] == 0)
