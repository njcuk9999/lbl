"""Generic file-reading helpers shared across pca2d: a retried FITS open, a
tolerant header-float read, and a glob of a science folder."""

from __future__ import annotations

import glob
import os
import time
from typing import Any, Dict, List, Optional, Union

from astropy.io import fits

from .logger import log


def header_float(header: Union[fits.Header, Dict[str, Any]], key: str,
                 default: float = float('nan')) -> float:
    """Read a header key as a float, tolerating APERO's string 'NaN'.

    Some frames have EXTSNxxx (and other numeric keys) written as the *string*
    'NaN' rather than a float. Left alone, that turns an array of SNRs into a
    string array and every downstream isfinite() raises.
    """
    value = header.get(key, default)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return float(default) if default is not None else float('nan')
    try:
        return float(value)
    except (TypeError, ValueError):
        return float('nan')


def robust_open(path: str, attempts: int = 3,
                pause: float = 2.0) -> fits.HDUList:
    """fits.open, retried when the first read comes back malformed.

    On a cloud-synced directory the file may be a placeholder that the provider
    materialises on first access. Under disk pressure that materialisation
    sometimes hands back a partially written file rather than blocking, and
    astropy reports it as "No SIMPLE card found" on a file that is perfectly
    valid a second later. Observed on this dataset with OneDrive Files
    On-Demand on a volume at 99% capacity.

    A retry is not a fix for that; moving the data off the cloud folder and off
    the full disk is. It is here so that one flaky file does not cost a
    four-minute read of 782 exposures, and so that the log says plainly when it
    is happening.
    """
    last = None
    for attempt in range(int(attempts)):
        try:
            hdulist = fits.open(path, memmap=False)
            if attempt:
                msg = ("{0} read on attempt {1}; the storage is not returning "
                       "files reliably")
                margs = [os.path.basename(path), attempt + 1]
                log(msg.format(*margs), 'warn')
            return hdulist
        except Exception as exc:                        # noqa: BLE001
            last = exc
            if attempt + 1 < int(attempts):
                time.sleep(float(pause))
    raise last


def find_spectra(directory: str, pattern: str,
                 max_files: Optional[int] = None) -> List[str]:
    files = sorted(glob.glob(os.path.join(directory, pattern)))
    if max_files is not None:
        files = files[: int(max_files)]
    return files
