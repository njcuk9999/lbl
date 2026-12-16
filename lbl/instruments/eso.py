#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
The ESO-pipeline instruments (espdr: HARPS, HARPS-N at the TNG, NIRPS,
ESPRESSO): their primary header carries ESO_PRODUCT_KEY, and their
pipeline writes 0 where it has no data - read as NaN (zeros_as_nan)

Created on 2026-12-15

@author: cook
"""
import numpy as np


# =============================================================================
# Define classes
# =============================================================================
class ESOInstrument:
    """
    Mixed into an Instrument subclass whose files are an ESO pipeline's
    product (espdr): overrides zeros_as_nan to read a file's 0 as NaN
    wherever its primary header carries ESO_PRODUCT_KEY. Mix in first
    (`class Harps_ESO(ESOInstrument, Harps):`) so this overrides
    Instrument's no-op default.
    """
    #: the key of a product of an ESO pipeline, in its primary header
    ESO_PRODUCT_KEY = 'HIERARCH ESO PRO CATG'

    def zeros_as_nan(self, data: np.ndarray,
                     primary_header=None) -> np.ndarray:
        """
        An image of a product of an ESO pipeline with its 0 as NaN: the
        pipeline writes 0 where it has no data (a NaN placeholder), and a 0
        read as a flux, a blaze or an error makes divisions by zero and
        lines of no data that look measured. A file whose primary header
        has no ESO_PRODUCT_KEY (APERO's, the CADC's, the DRS's e2ds,
        SOPHIE's...) is returned as it is, and so are tables and images of
        integers (QUALDATA).

        :param data: np.ndarray, the data read from a fits file
        :param primary_header: the file's primary header, or None

        :return: np.ndarray, the data, its 0 as NaN for such a product
        """
        if (primary_header is None
                or self.ESO_PRODUCT_KEY not in primary_header):
            return data
        if data.dtype.kind != 'f' or data.ndim == 0:
            return data
        data[data == 0] = np.nan
        return data
