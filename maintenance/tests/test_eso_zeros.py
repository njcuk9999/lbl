"""ESO's pipelines (espdr: NIRPS, HARPS, HARPS-N at the TNG, ESPRESSO) write
0 where they have no data: an ESO-pipeline instrument reads them as NaN with
its own zeros_as_nan (lbl.instruments.eso.ESOInstrument.zeros_as_nan), called
by the method that calls lbl.core.io.load_fits/load_fits_multi - not
automatically inside those functions, which read a file as it is
(lbl.core.io.load_fits); and the header of an rdb combines a value too large
to be squared without a warning."""
import warnings

import numpy as np
import pytest
from astropy.io import fits

from lbl.core import io
from lbl.instruments import default
from lbl.instruments import eso
from lbl.science import general


def _s2d(path, header=True):
    head = fits.Header()
    if header:
        head['HIERARCH ESO PRO CATG'] = 'S2D_BLAZE_TELL_CORR_A'
    flux = np.array([[0.0, 2.0, 3.0], [4.0, 0.0, np.nan]])
    fits.HDUList([fits.PrimaryHDU(header=head),
                  fits.ImageHDU(flux, name='SCIDATA'),
                  fits.ImageHDU(np.array([[0, 1, 0]], dtype=np.uint16),
                                name='QUALDATA')]).writeto(path)


def test_load_fits_reads_a_file_as_it_is(tmp_path):
    _s2d(tmp_path / 'eso.fits')
    flux, head = io.load_fits(str(tmp_path / 'eso.fits'), extname='SCIDATA',
                              primary_header=True)
    assert (flux == 0).sum() == 2 and np.isnan(flux).sum() == 1
    assert 'HIERARCH ESO PRO CATG' in head
    datas, _ = io.load_fits_multi(str(tmp_path / 'eso.fits'), ['SCIDATA'],
                                  'SCIDATA')
    assert (datas[0] == 0).sum() == 2


def test_an_eso_product_s_zeros_are_nan(tmp_path):
    _s2d(tmp_path / 'eso.fits')
    instrument = eso.ESOInstrument()
    flux, head = io.load_fits(str(tmp_path / 'eso.fits'), extname='SCIDATA',
                              primary_header=True)
    flux = instrument.zeros_as_nan(flux, head)
    assert np.isnan(flux).sum() == 3 and not (flux == 0).any()
    # integers (QUALDATA) as they are
    qual, _ = io.load_fits(str(tmp_path / 'eso.fits'), extname='QUALDATA',
                           primary_header=True)
    qual = instrument.zeros_as_nan(qual, head)
    assert qual.dtype == np.uint16 and (qual == 0).sum() == 2
    # no header: as it is
    assert not np.isnan(instrument.zeros_as_nan(flux.copy(), None)).all()


def test_another_pipeline_s_zeros_stay(tmp_path):
    _s2d(tmp_path / 'other.fits', header=False)
    instrument = eso.ESOInstrument()
    flux, head = io.load_fits(str(tmp_path / 'other.fits'),
                              extname='SCIDATA', primary_header=True)
    flux = instrument.zeros_as_nan(flux, head)
    assert (flux == 0).sum() == 2 and np.isnan(flux).sum() == 1


def test_a_non_eso_instrument_s_zeros_stay(tmp_path):
    _s2d(tmp_path / 'eso.fits')
    instrument = default.Instrument('TEST')
    flux, head = io.load_fits(str(tmp_path / 'eso.fits'), extname='SCIDATA',
                              primary_header=True)
    flux = instrument.zeros_as_nan(flux, head)
    assert (flux == 0).sum() == 2 and np.isnan(flux).sum() == 1


def test_a_header_value_too_large_to_square(tmp_path):
    key = 'HIERARCH ESO INS PRES102 VAL'
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        out = general.combine_rv_headers({key: [2.45e198, 1.0, 2.0]},
                                         {key: ''})
    std = next(v for k, v in out.items() if k.startswith('HIERARCH CSTD'))
    mean = next(v for k, v in out.items() if k.startswith('HIERARCH CAVG'))
    assert std[0] == 'NaN' and mean[0] == pytest.approx(2.45e198 / 3)
