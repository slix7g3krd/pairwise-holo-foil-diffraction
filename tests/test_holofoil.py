import pytest
import graphics.holofoil as mod

CASES = [
    ("holo_spectral_diffraction", (1,)),
    ("holo_grating_period_mip", (1,)),
    ("holo_tangent_handedness", (1,)),
    ("holo_brdf_energy_norm", (1,)),
    ("holo_lut_hdr_range", (1,)),
    ("holo_view_replay", (1,)),
    ("holo_polarization", (1,)),
    ("load_holofoil", (1,)),
    ("build_grating", (1,)),
    ("present_holofoil", (1,)),
    ("validate_holofoil", (1,)),
    ("metrics_holofoil", (1,)),
    ("audit_holofoil", (1,)),
    ("fallback_holofoil", (1,)),
    ("determinism_holofoil", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
