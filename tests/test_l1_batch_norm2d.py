from __future__ import annotations

import pickle
import warnings

import numpy as np
import pytest

import luminamoon
from luminamoon.nn import L1BatchNorm2d, RaBatchNorm2d


def test_l1_batch_norm2d_and_deprecated_ra_batch_norm2d_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LUMINAMOON_SUPPRESS_WARNINGS", raising=False)
    assert luminamoon.L1BatchNorm2d is L1BatchNorm2d
    assert luminamoon.RaBatchNorm2d is RaBatchNorm2d
    x = np.random.default_rng(42).standard_normal((2, 4, 3, 3)).astype(np.float32)

    bn = L1BatchNorm2d(4)
    y = bn(x)
    assert y.shape == x.shape

    with pytest.warns(DeprecationWarning, match=r"L1BatchNorm2d.*2\.5\.0|2\.5\.0.*L1BatchNorm2d"):
        legacy = RaBatchNorm2d(4)

    # isinstance and issubclass checks work both ways across the 3-minor window.
    assert isinstance(bn, L1BatchNorm2d)
    assert isinstance(bn, RaBatchNorm2d)
    assert isinstance(legacy, L1BatchNorm2d)
    assert isinstance(legacy, RaBatchNorm2d)
    assert issubclass(L1BatchNorm2d, RaBatchNorm2d)
    assert issubclass(RaBatchNorm2d, L1BatchNorm2d)

    # User subclasses of RaBatchNorm2d must not match plain L1BatchNorm2d instances.
    class _UserCustomBN(RaBatchNorm2d):
        pass

    assert not isinstance(bn, _UserCustomBN)
    assert not issubclass(L1BatchNorm2d, _UserCustomBN)

    # Pickling deprecated RaBatchNorm2d instances must succeed without <locals> errors.
    restored = pickle.loads(pickle.dumps(legacy))
    assert isinstance(restored, L1BatchNorm2d)
    np.testing.assert_allclose(restored(x), y, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(legacy(x), y, rtol=1e-6, atol=1e-6)

    # LUMINAMOON_SUPPRESS_WARNINGS=1 or "on" silences the deprecation warning.
    for flag in ("1", "on"):
        monkeypatch.setenv("LUMINAMOON_SUPPRESS_WARNINGS", flag)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _ = RaBatchNorm2d(4)
        assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]
