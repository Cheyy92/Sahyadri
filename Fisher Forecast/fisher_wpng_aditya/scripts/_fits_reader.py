"""
_fits_reader.py — Astropy-based FITS BINTABLE access (replaces the hand-written byte parser).

* finds the first genuine BinTableHDU (not simply "the HDU after the primary");
* returns native-endian NumPy arrays;
* raises clear errors for missing files / columns.
"""
from pathlib import Path

import numpy as np
from astropy.io import fits


class FitsReadError(RuntimeError):
    pass


def _first_bintable(hdul, path):
    for i, h in enumerate(hdul):
        if isinstance(h, fits.BinTableHDU):
            return i, h
    raise FitsReadError(f"{path}: no BINTABLE extension (HDUs: {[type(h).__name__ for h in hdul]})")


def bintable_info(path):
    """{'hdu', 'nrows', 'columns': [(name, tform), ...]} from the header only (cheap)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"FITS file not found: {path}")
    with fits.open(path, memmap=True) as hdul:
        i, h = _first_bintable(hdul, path)
        return {"hdu": i, "nrows": int(h.header["NAXIS2"]),
                "columns": [(c.name, c.format) for c in h.columns]}


def read_bintable(path, columns=None):
    """Return {column: array} for the first BINTABLE. `columns=None` reads every column."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"FITS file not found: {path}")
    with fits.open(path, memmap=False) as hdul:
        _, h = _first_bintable(hdul, path)
        names = [c.name for c in h.columns]
        want = names if columns is None else list(columns)
        missing = [c for c in want if c not in names and c.lower() not in [n.lower() for n in names]]
        if missing:
            raise FitsReadError(f"{path}: missing column(s) {missing}; available {names}")
        out = {}
        for c in want:
            col = np.asarray(h.data[c])
            out[c] = np.ascontiguousarray(col, dtype=col.dtype.newbyteorder("="))
        return out


read_fits_bintable = read_bintable      # backwards-compatible name used by the old scripts
