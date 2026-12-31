import os
import re

import pandas as pd
import pytest

import pyspextool as ps
from pyspextool.batch import qa


@pytest.fixture(autouse=True)
def setup_pyspextool():
    ps.pyspextool_setup("spex")


def test_page_files_are_installed():
    for key in ["CSS_FILE", "D3_FILE", "VIEWER_FILE", "TEMPLATE_FILE", "SOURCE_TEMPLATE_FILE"]:
        assert os.path.exists(qa.QA_PARAMETERS[key]), key


def test_styles_match_between_files():
    with open(qa.QA_PARAMETERS["CSS_FILE"]) as f: css = f.read()
    with open(qa.QA_PARAMETERS["TEMPLATE_FILE"]) as f: template = f.read()
    with open(qa.QA_PARAMETERS["VIEWER_FILE"]) as f: viewer = f.read()
    assert qa.QA_PARAMETERS["STYLE"] == "bright"
    for style in ["bright", "dark", "compact"]:
        assert 'data-set-style="{}"'.format(style) in template
        assert "'{}'".format(style) in viewer
    for style in ["dark", "compact"]:
        assert '[data-style="{}"] {{'.format(style) in css


def test_viewer_bands_avoid_telluric_bands():
    with open(qa.QA_PARAMETERS["VIEWER_FILE"]) as f: viewer = f.read()
    bands = viewer[viewer.index("bands: "):viewer.index("telluric: ")]
    bands = {b: (float(x), float(y)) for b, x, y in re.findall(r"\['(\w)', ([\d.]+), ([\d.]+)\]", bands)}
    telluric = viewer[viewer.index("telluric: "):]
    telluric = re.findall(r"\[([\d.]+), ([\d.]+)\]", telluric[:telluric.index("\n")])
    assert list(bands) == ["Z", "J", "H", "K", "L", "M"]
    for lo, hi in bands.values():
        assert lo < hi
        assert all(hi <= float(a) or lo >= float(b) for a, b in telluric)


def test_hlines():
    lines = {line["name"]: line for line in qa.viewerHlines(0.65, 2.5)}
    assert lines["Pa\u03b2"]["x"] == pytest.approx(1.282159)
    assert lines["Br\u03b3"]["x"] == pytest.approx(2.166120)
    assert "H\u03b1" not in lines
    assert lines["Br 10"]["n"] == 6


def test_total_integration():
    log = pd.DataFrame({"INTEGRATION": [30.0, 30.0, 5.0], "COADDS": [4, 4, 1]})
    assert qa.totalIntegration(log) == 245.0
    assert qa.totalIntegration(log[["INTEGRATION"]]) == 65.0
