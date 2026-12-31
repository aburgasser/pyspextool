import pandas as pd

from pyspextool.batch import batch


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
