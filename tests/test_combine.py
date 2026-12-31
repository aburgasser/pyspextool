import glob
import os

import numpy as np

import pyspextool as ps
from pyspextool.combine.load_spectra import align_spectra


def _spectrum(waves, slope=2.0):
    # one aperture; the flux is a straight line, which interpolation keeps
    return np.array([[w, slope*w, np.full(w.size, 0.1), np.zeros(w.size)]
                     for w in waves])


def test_align_spectra():
    grid = np.linspace(1.0, 2.0, 101)

    # matching files are returned as they are
    a, b = _spectrum([grid, grid+1]), _spectrum([grid, grid+1], slope=3.0)
    out, orders = align_spectra([a, b], [np.array([3, 4])]*2, 1)
    assert out[0] is a and out[1] is b
    assert list(orders) == [3, 4]

    # shifted by half a pixel, one order more, and more pixels
    longer = np.linspace(1.005, 2.105, 111)
    c = _spectrum([longer, longer+1, longer+2])
    c[0, 3, 10] = 1
    out, orders = align_spectra([a, c], [np.array([3, 4]), np.array([3, 4, 5])], 1)
    assert list(orders) == [3, 4, 5]
    assert out[0].shape == out[1].shape == (3, 4, 111)
    np.testing.assert_array_equal(out[0][:, 0], out[1][:, 0])
    np.testing.assert_array_equal(out[0][:2, 1, :101], a[:, 1])
    assert np.all(np.isnan(out[0][2, 1]))
    assert np.isnan(out[1][0, 1, 0])  # starts at 1.005, so 1.0 is outside
    np.testing.assert_allclose(out[1][0, 1, 1:101], 2*grid[1:])
    np.testing.assert_allclose(out[1][0, 2, 1:101], 0.1)
    np.testing.assert_allclose(out[1][2, 1], c[2, 1])
    assert list(np.flatnonzero(out[1][0, 3])) == [10, 11]


def test_combine():

    #
    # uSpeX SXD
    #
    
    proc_path = "tests/test_data/processed/uspex-SXD/proc"
    qa_path = "tests/test_data/processed/uspex-SXD/qa"

    ps.pyspextool_setup("uspex",
        qa_path=qa_path,
        proc_path=proc_path,
        verbose=True,
        qa_show=False,
        qa_write=True,
        qa_extension=".png",
    )

    ps.combine.combine(["spectra", "1-8"], "cspectra1-8", statistic="mean")
    ps.combine.combine(["spectra", "11-16"], "cspectra11-16", statistic="mean")
    

    fits_files = [os.path.join(proc_path, "cspectra1-8.fits"), os.path.join(proc_path, "cspectra11-16.fits")]
    png_files = glob.glob(os.path.join(qa_path, "*.png"))

    assert os.path.exists(fits_files[0])
    assert os.path.exists(fits_files[1])
    assert len(png_files) == 6

    # CLEANUP
    # remove generated files
    for files in fits_files + png_files:
        os.remove(files)

    #
    # uSpeX prism
    #
    
    proc_path = "tests/test_data/processed/uspex-prism/proc"
    qa_path = "tests/test_data/processed/uspex-prism/qa"

    ps.pyspextool_setup("uspex",
        qa_path=qa_path,
        proc_path=proc_path,
        verbose=True,
        qa_show=False,
        qa_write=True,
        qa_extension=".png",
    )

    ps.combine.combine(["spectra", "1-2"], "cspectra1-2")
    ps.combine.combine(["spectra", "7-8"], "cspectra7-8")
    

    fits_files = glob.glob(os.path.join(proc_path, "cspectra*.fits"))
    png_files = glob.glob(os.path.join(qa_path, "*.png"))

    assert len(fits_files) == 2
    assert len(png_files) == 6

    # CLEANUP
    # remove generated files
    for files in fits_files + png_files:
        os.remove(files)



    #
    # SpeX SXD
    #
    
    proc_path = "tests/test_data/processed/spex-SXD/proc"
    qa_path = "tests/test_data/processed/spex-SXD/qa"

    ps.pyspextool_setup("spex",
        qa_path=qa_path,
        proc_path=proc_path,
        verbose=True,
        qa_show=False,
        qa_write=True,
        qa_extension=".png",
    )

    ps.combine.combine(["spectra", "626-635"], "cspectra626-635")
    ps.combine.combine(["spectra", "636-645"], "cspectra636-645")
    

    fits_files = glob.glob(os.path.join(proc_path, "cspectra6*.fits"))
    png_files = glob.glob(os.path.join(qa_path, "*.png"))

    assert len(fits_files) == 2
    assert len(png_files) == 6

    # CLEANUP
    # remove generated files
    for files in fits_files + png_files:
        os.remove(files)


    #
    # SpeX prism
    #
    
    proc_path = "tests/test_data/processed/spex-prism/proc"
    qa_path = "tests/test_data/processed/spex-prism/qa"

    ps.pyspextool_setup("spex",
        qa_path=qa_path,
        proc_path=proc_path,
        verbose=True,
        qa_show=False,
        qa_write=True,
        qa_extension=".png",
    )

    ps.combine.combine(["spectra", "1-7"], "cspectra1-7")
    ps.combine.combine(["spectra", "8-14"], "cspectra8-14")
    

    fits_files = glob.glob(os.path.join(proc_path, "cspectra*.fits"))
    png_files = glob.glob(os.path.join(qa_path, "*.png"))

    assert len(fits_files) == 2
    assert len(png_files) == 6

    # CLEANUP
    # remove generated files
    for files in fits_files + png_files:
        os.remove(files)

        
