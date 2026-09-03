import pytest

import quantities


def test_principal_quantities():
    values = quantities.values()
    assert values["tau_s"] == pytest.approx(16.0108549633)
    assert values["beta"] == pytest.approx(0.6215469546)
    assert values["mean_retention_s"] == pytest.approx(23.0432581249)
    assert values["kernel_h1"][0] == pytest.approx(0.01325)
    assert values["kernel_h2"][0] == pytest.approx(-0.035625)
    assert values["kernel_cross_timing"][0] == pytest.approx(0.048875)
    assert values["trunc_h1"][0] == pytest.approx(0.063625)
    assert values["trunc_h2"][0] == pytest.approx(0.095125)
    assert values["homeostasis"][0] == pytest.approx(0.44025)
    assert values["eligibility_required"][0] == pytest.approx(0.34025)


def test_corrected_truncation_tests():
    values = quantities.values()
    assert values["trunc_h1"][2] == pytest.approx(9.1552734375e-05)
    assert values["trunc_h2"][2] == pytest.approx(9.1552734375e-05)
    assert values["trunc_cross_timing"][2] == pytest.approx(0.02874755859375)
