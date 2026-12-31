import os

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from pyspextool.batch import batch


def make_raw(dead=False, level=500.0):
    image = np.random.default_rng(1).normal(5, 2, (1024, 1024))
    image[200:300, :] += level
    if dead:
        image[0:512, 516:1024:8] = 0
    return np.round(image * 4).astype(np.int32)


def write_raw(path, image):
    hdu = fits.PrimaryHDU(image)
    hdu.header["DIVISOR"] = 4
    hdu.writeto(path)


def test_find_dead_columns():
    assert batch.findDeadColumns(make_raw() / 4) == []
    assert batch.findDeadColumns(make_raw(dead=True) / 4) == [(0, c) for c in range(516, 1024, 8)]
    assert batch.findDeadColumns(np.zeros((2048, 2048))) == []


def test_repair_data(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    write_raw(data / "spc0001.a.fits", make_raw())
    write_raw(data / "spc0002.b.fits", make_raw(dead=True))
    original = (data / "spc0002.b.fits").read_bytes()
    for _ in range(2):  # a second run gives the same result
        folder, numbers = batch.repairData(str(data) + "/")
        assert folder == str(data) + "_repaired"
        assert numbers == "2"
        assert (data / "spc0002.b.fits").read_bytes() == original
        assert sorted(os.listdir(folder)) == ["spc0001.a.fits", "spc0002.b.fits"]
        with fits.open(os.path.join(folder, "spc0002.b.fits")) as hdu:
            assert hdu[0].header["DEADFIX"] == 64
            assert hdu[0].data.dtype.kind == "i"
            assert batch.findDeadColumns(hdu[0].data / 4) == []
            good = np.ones((1024, 1024), bool)
            good[0:512, 516:1024:8] = False
            assert np.array_equal(hdu[0].data[good], make_raw(dead=True)[good])
        assert fits.getdata(os.path.join(folder, "spc0001.a.fits")).sum() == make_raw().sum()


def test_repair_data_without_dead_columns(tmp_path):
    write_raw(tmp_path / "spc0001.a.fits", make_raw())
    assert batch.repairData(str(tmp_path)) == (str(tmp_path), "")
    assert os.path.exists(str(tmp_path) + "_repaired") is False


def test_match_calibrations():
    # sets taken before and after a target, the second at a very different airmass
    cals = pd.DataFrame({
        "FILE_NUMBER": [129, 130, 131, 143, 144, 145],
        "AIRMASS": [1.06] * 3 + [2.78] * 3,
        "MJD": [100.465] * 3 + [100.490] * 3,
    })
    target = pd.DataFrame({
        "NAME": ["T"] * 4, "FILE_NUMBER": [135, 136, 137, 138],
        "AIRMASS": [1.06] * 4, "MJD": [100.475] * 4,
    })
    assert batch.matchCalibrations(cals, target) == "129-131"
    # a small airmass difference does not change the closest set
    near = cals.assign(AIRMASS=[1.06] * 3 + [1.20] * 3)
    assert batch.matchCalibrations(near, target) == "143-145"
    # without airmass and time, falls back to the file number
    cols = ["NAME", "FILE_NUMBER"]
    assert batch.matchCalibrations(cals[["FILE_NUMBER"]], target[cols]) == "143-145"
