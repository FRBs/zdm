"""The Loudas model must accept a redshift exactly equal to its lowest tabulated redshift."""
import numpy as np
import pytest

from zdm import optical as opt


@pytest.mark.parametrize("fname", ["p_mr_distributions_dz0.01_z_in_0_1.2.h5"])
def test_lowest_tabulated_redshift(fname):
    model = opt.loudas_model(fname=fname)
    model.init_args(1.0)
    z_lowest = model.zbins[0]                      # equal, bit for bit, to the lowest tabulated redshift
    mr = np.linspace(10., 30., 50)
    result = model.get_pmr_gz(mr, z_lowest)        # raised IndexError before the fix
    assert np.all(np.isfinite(result))
    assert np.all(result >= 0.)
