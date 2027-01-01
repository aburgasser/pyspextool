import os

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import pytest
from astropy.io import fits

import pyspextool as ps
from pyspextool.batch import batch
from pyspextool.pyspextoolerror import pySpextoolError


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
        folder, numbers, arcs, _ = batch.repairData(str(data) + "/")
        assert folder == str(data) + "_repaired"
        assert numbers == "2"
        assert arcs == ""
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
    assert batch.repairData(str(tmp_path)) == (str(tmp_path), "", "", [])
    assert os.path.exists(str(tmp_path) + "_repaired") is False


def test_partial_readout(tmp_path):
    # three dead channels: not repaired, reported instead
    image = make_raw()
    for k in [1, 3, 6]:
        image[0:512, 512+k:1024:8] = 0
    write_raw(tmp_path / "spc0003.b.fits", image)
    write_raw(tmp_path / "spc0004.a.fits", make_raw())
    assert batch.repairData(str(tmp_path)) == (str(tmp_path), "", "", ["spc0003.b.fits"])


def test_drop_partial_readouts():
    names = ["flat0001.a.fits"] + [f"spc{i:04d}.a.fits" for i in range(2, 12)]
    dp = pd.DataFrame({"FILE": names, "MODE": "Prism",
                       "NAME": ["flat_lamp"] + ["T"] * 6 + ["S"] * 4,
                       "TYPE": ["calibration"] + ["target"] * 6 + ["standard"] * 4})
    bad = ["flat0001.a.fits", "spc0005.a.fits", "spc0006.a.fits"]
    dropped = batch.dropPartialReadouts(dp, bad)
    # 5 is paired with 4, and 6 with 7; the calibration frame keeps its type
    assert dropped == ["flat0001.a.fits"] + [f"spc{i:04d}.a.fits" for i in [4, 5, 6, 7]]
    assert list(dp["TYPE"]) == ["calibration"] + ["target"] * 2 + ["ignore"] * 4 + ["standard"] * 4
    # frames already ignored in the log change nothing
    assert batch.dropPartialReadouts(dp, bad[1:]) == []


@pytest.mark.parametrize("spt, result", [
    ("A0V", "A"), ("B9.5III", "A"), ("kA5hF0mF2", "A"),
    ("G2V", "G"), ("G5", "G"), ("G5III", "G"), ("F5V", "G"), ("G8III", "G"),
    ("F5/6V", "G"), ("G8/K0III", "G"), ("dG2", "G"),
    ("F4V", "-"), ("F2IV", "-"), ("G9III", "-"), ("K0III", "-"), ("M2", "-"),
    ("G", "-"), ("-", "-"), ("nan", "-"), ("", "-"),
])
def test_standard_class(spt, result):
    assert batch.standardClass(spt) == result


def test_ignore_incomplete_calibrations():
    def rows(first, names, mode):
        return [{"FILE": f"{n[:4].strip('_')}{first+i:04d}.a.fits", "NAME": n, "MODE": mode,
                 "TYPE": "calibration"} for i, n in enumerate(names)]
    flat, arc = batch.FLAT_NAME, batch.ARC_NAME
    dp = pd.DataFrame(
        rows(1, [flat] * 5 + [arc], "SXD")         # complete
        + rows(7, [flat] * 5, "LXD2.1")            # no arcs, right after another mode
        + rows(20, [arc] * 2, "SXD")               # no flats
        + rows(30, [arc, flat, flat], "Prism")     # complete
        + rows(40, [flat, arc], "Prism")           # one flat
        + [{"FILE": "spc0050.a.fits", "NAME": "T", "MODE": "SXD", "TYPE": "target"}])
    assert sorted(batch.ignoreIncompleteCalibrations(dp)) == ["20-21", "40-41", "7-11"]
    assert list(dp["TYPE"]) == (["calibration"] * 6 + ["ignore"] * 7
                                + ["calibration"] * 3 + ["ignore"] * 2 + ["target"])
    assert batch.ignoreIncompleteCalibrations(dp) == []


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
    # the set used by the standard comes first, if its airmass is close enough
    assert batch.matchCalibrations(near, target, prefer="129-131") == "129-131"
    assert batch.matchCalibrations(cals, target, prefer="143-145") == "129-131"
    assert batch.matchCalibrations(near, target, prefer="1-6") == "143-145"
    # without airmass and time, falls back to the file number
    cols = ["NAME", "FILE_NUMBER"]
    assert batch.matchCalibrations(cals[["FILE_NUMBER"]], target[cols]) == "143-145"


def write_arc(path, level, lamp, **settings):
    write_raw(path, make_raw(level=level))
    for key, value in {"ARG_SRC": lamp, "GRAT": "LongXD2.1", **settings}.items():
        fits.setval(path, key, value=value)


@pytest.mark.parametrize("on, off, result", [
    ("arc_on0037.a.fits", "arc_off0038.b.fits", "arc0037.a.fits"),
    ("arc0037.a.fits", "arc0038.b.fits", "arc0037.a.fits"),
    ("arc-00037.a.fits", "arc-00038.a.fits", "arc-00037.a.fits"),
])
def test_subtract_arcs(tmp_path, on, off, result):
    data = tmp_path / "data"
    data.mkdir()
    write_arc(data / on, 700.0, "On")
    write_arc(data / off, 200.0, "Off")
    write_arc(data / result.replace("37", "22"), 500.0, "On")
    original = (data / on).read_bytes()
    for _ in range(2):  # a second run gives the same result
        folder, numbers, arcs, _ = batch.repairData(str(data))
        assert (numbers, arcs) == ("", "37")
        assert (data / on).read_bytes() == original
        with fits.open(os.path.join(folder, result)) as hdu:
            assert hdu[0].header["ARCDIFF"] is True
            assert np.array_equal(hdu[0].data, make_raw(level=700.0) - make_raw(level=200.0))


def test_arc_pairs_use_the_header(tmp_path):
    # the names say on/off, but the lamp was on in both frames
    write_arc(tmp_path / "arc_on0037.a.fits", 700.0, "On")
    write_arc(tmp_path / "arc_off0038.b.fits", 700.0, "On")
    # different settings, and a lamp-off frame that is not in the same run
    write_arc(tmp_path / "arc0050.a.fits", 700.0, "On", ITIME=1.0)
    write_arc(tmp_path / "arc0051.b.fits", 200.0, "Off", ITIME=2.0)
    write_arc(tmp_path / "arc0060.a.fits", 700.0, "On", ITIME=2.0)
    assert batch.matchArcPairs(sorted(str(f) for f in tmp_path.iterdir())) == []


def test_order_edges_off_detector():
    # an order that runs off the bottom of the detector is cut where its lower edge leaves it
    from pyspextool.extract.core import locate_orders
    rows = np.arange(1024)[:, None]
    center = 60 - 0.05 * np.arange(1024)[None, :]
    image = np.where(np.abs(rows - center) < 40, 1000.0, 0.0)
    coeffs, xranges = locate_orders(
        image, np.array([[200, 50]]), np.array([[10, 1000]]), 5, np.array([70, 90]), 1, 3, 0.85, 5,
        qa_show=False)
    bottom = coeffs[0, 0, 0] + coeffs[0, 0, 1] * xranges[0]
    assert np.all(bottom >= 0)
    assert xranges[0][1] < 450


def test_combined_sets():
    def targets(**extra):
        return {"TARGETS": {
            "NAME": ["T", "T", "S", "T", "U", "U"],
            "MODE": ["SXD", "SXD", "SXD", "Prism", "SXD", "SXD"],
            "SLIT": ["0.5x15"] * 5 + ["0.8x15"],
            "FIX-MOVE": ["fixed"] * 6,
            "FILES": ["11-14,19-20", "42-45", "50-53", "60-61", "70-71", "80-81"], **extra}}
    groups = batch.combinedSets(targets())
    assert len(groups) == 1  # other modes and slits are not combined
    assert groups[0]["INDEX"] == [0, 1]
    assert groups[0]["SETS"] == ["11-20", "42-45"]
    assert groups[0]["SUFFIX"] == "11-45"
    assert groups[0]["FILES"] == [11, 12, 13, 14, 19, 20, 42, 43, 44, 45]
    assert batch.combinedSets(targets(COMBINE_SETS=[True, False] + [True] * 4)) == []


def test_extraction_steps(tmp_path):
    ps.pyspextool_setup("spex")
    for name in ["sky0100.b", "venus0101.a", "venus0102.a", "arc0103.a", "venus0103.a"]:
        (tmp_path / f"{name}.fits").touch()
    par = {"DATA_FOLDER": str(tmp_path), "SPECTRA_FILE_PREFIX": "spectra"}
    row = {"NAME": "T", "PREFIX": "venus", "FILES": "101-102", "NOD": "A-B", "SKY": None}
    assert batch.extractionSteps(row, par) == [([101, 102], ["venus", "101,102"], "spectra")]
    assert batch.extractionSteps({**row, "NOD": "A"}, par) == [
        ([101], ["venus", "101"], "spectra"), ([102], ["venus", "102"], "spectra")]
    # one sky image for all, with another prefix
    steps = batch.extractionSteps({**row, "NOD": "A-SKY", "SKY": 100, "FILES": "101-103"}, par)
    assert [s[1] for s in steps] == [f"venus0{n}.a.fits,sky0100.b.fits" for n in [101, 102, 103]]
    assert steps[0][2] == "spectra0101,spectra0100"
    # a prefix that ends in a digit
    (tmp_path / "n20101.a.fits").touch()
    steps = batch.extractionSteps({**row, "PREFIX": "n2", "NOD": "A-SKY", "SKY": 100, "FILES": "101"}, par)
    assert steps[0][1] == "n20101.a.fits,sky0100.b.fits"
    # without SKY the files alternate
    steps = batch.extractionSteps({**row, "NOD": "A-SKY", "FILES": "101,100"}, par)
    assert steps == [([101, 100], "venus0101.a.fits,sky0100.b.fits", "spectra0101,spectra0100")]
    with pytest.raises(pySpextoolError):
        batch.extractionSteps({**row, "FILES": "101-103"}, par)


def test_sky_and_background_options(tmp_path):
    driver = tmp_path / "driver.txt"
    row = "SCI_SET SXD 0.3x15 fixed ps {} V v {} f.fits w.fits S A0V 9-10 {}\n"
    driver.write_text("STD_SET SXD 0.3x15 fixed ps A-B S A0V 1 1 v 9-10 f.fits w.fits None\n"
                      + row.format("A-SKY", "1-6", "sky=7;psf=7.2;background=none;fixed=7.5")
                      + row.format("A-B", "11-12", "psf=2")
                      + row.format("A", "13", "fixed=8.4;background=0.5-2.5,12-14"))
    t = batch.readDriver(str(driver))["TARGETS"]
    assert t["SKY"][0] == 7 and t["SKY"][1] is None or np.isnan(t["SKY"][1])
    assert np.isnan(t["BACKGROUND_RADIUS"][0]) and t["BACKGROUND_RADIUS"][1] == 2.5
    assert t["APERTURE"] == [7.2, 1.5, 1.5] and t["PSF_RADIUS"] == [7.2, 2.0, 1.5]
    assert t["BACKGROUND_REGIONS"][2] == "0.5-2.5,12-14"
    assert not isinstance(t["BACKGROUND_REGIONS"][1], str)


def test_naps_option(tmp_path):
    driver = tmp_path / "driver.txt"
    row = "SCI_SET SXD 0.3x15 fixed ps {} V v {} f.fits w.fits S A0V 9-10 {}\n"
    head = "STD_SET SXD 0.3x15 fixed ps A-B S A0V 1 1 v 9-10 f.fits w.fits None\n"
    driver.write_text(head + row.format("A-SKY", "1-6", "naps=3")
                      + row.format("A-SKY", "7-8", "naps=3;fixed=4,7.3,10.3")
                      + row.format("A", "11", "guess=4,7.3")
                      + row.format("A", "12", "None")
                      + row.format("A-B", "13-14", "None")
                      + row.format("A-B", "15-16", "fixed=3,5,10,12"))
    par = batch.readDriver(str(driver))
    assert par["TARGETS"]["NAPS"] == [3, 3, 2, 1, 2, 4]
    # sets with different numbers of apertures are separate sources
    assert [g["INDEX"] for g in batch.combinedSets(par)] == [[0, 1], [2, 5], [3, 4]]
    driver.write_text(head + row.format("A-SKY", "1-6", "naps=3;fixed=4,7.3"))
    with pytest.raises(pySpextoolError):
        batch.readDriver(str(driver))


def test_write_csv(tmp_path):
    spectra = np.arange(2 * 3 * 4 * 5, dtype=float).reshape(6, 4, 5)  # 2 orders, 3 apertures
    batch.writeCSV(str(tmp_path / "x.fits"), spectra, {"napertures": 3})
    assert sorted(os.listdir(tmp_path)) == ["x-ap2.csv", "x-ap3.csv", "x.csv"]
    for k, name in enumerate(["x", "x-ap2", "x-ap3"]):
        data = np.loadtxt(tmp_path / f"{name}.csv", delimiter=",")
        assert np.array_equal(data, spectra[k, :3].T)


def test_telluric_option(tmp_path):
    driver = tmp_path / "driver.txt"
    row = "SCI_SET SXD 0.3x15 fixed ps A-B V v {} f.fits w.fits S G2V 9-10 {}\n"
    head = "STD_SET SXD 0.3x15 fixed ps A-B S G2V 1 1 v 9-10 f.fits w.fits None\n"
    driver.write_text(head + row.format("1-2", "telluric=basic") + row.format("3-4", "None")
                      + row.format("5-6", "telluric=A0V") + row.format("7-8", "telluric=Reflectance"))
    t = batch.readDriver(str(driver))["TARGETS"]["TELLURIC"]
    assert t[0] == "basic" and t[1] not in batch.TELLURIC_TYPES and t[2:] == ["A0 V", "reflectance"]
    driver.write_text(head + row.format("1-2", "telluric=other"))
    with pytest.raises(pySpextoolError):
        batch.readDriver(str(driver))


def test_no_lamp_frames_in_the_log():
    dp = pd.DataFrame({"FILE": ["a0001.a.fits"], "NAME": ["x"], "TYPE": ["target"], "MODE": ["SXD"]})
    assert batch.ignoreIncompleteCalibrations(dp) == []


def test_ignore_dark_lamps():
    files = [f"flat00{k:02d}.a.fits" for k in range(1, 9)]
    dp = pd.DataFrame({"FILE": files, "NAME": [batch.FLAT_NAME] * 8, "TYPE": ["calibration"] * 8,
                       "MODE": ["Prism"] * 6 + ["LXD1.9"] * 2, "SLIT": ["0.5x15"] * 8})
    signal = dict(zip(files, [1000, 900, 2, 950, 1010, 980, 20, 21]))
    assert batch.ignoreDarkLamps(dp, signal) == [files[2]]
    assert list(dp["TYPE"]).count("ignore") == 1
    image = np.zeros((100, 100)); image[0, :10] = 1e6  # hot pixels are not light
    assert batch.lampSignal(image) == 0
    image[40:80] = 500
    assert batch.lampSignal(image) == 500


def test_match_brightest():
    cat = pd.DataFrame({"RA": [10.0, 10.003], "DEC": [5.0, 5.0], "VMAG": [8.5, 6.6]})
    coord = SkyCoord(10.0005, 5.0, unit="deg")
    assert batch.quickMatch(coord, cat)["VMAG"] == 8.5
    assert batch.quickMatch(coord, cat, brightest="VMAG")["VMAG"] == 6.6


def test_check_signal(monkeypatch):
    flux = {"a": 10.0, "b": 9.0, "c": 0.1, "d": 8.0}
    monkeypatch.setattr(batch, "read_spectra_fits", lambda f: (np.full((1, 4, 5), flux[f]), {}))
    assert batch.checkSignal(list(flux)) == ["c"]
    assert batch.checkSignal(["a"]) == []
