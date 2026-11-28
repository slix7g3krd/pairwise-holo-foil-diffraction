"""物理行为回归：逐条锁住题面点名的六个缺陷。"""

import math

import pytest

import graphics.holofoil as m


def test_spectral_is_continuous_not_three_peaks():
    s = m.holo_spectral_diffraction(period_nm=900)
    # 采样点数远多于 RGB 三峰，且各阶效率归一。
    assert s["integrated_samples"] > 3
    assert math.isclose(sum(s["order_efficiency"]), 1.0, abs_tol=1e-6)
    # 负一级与正一级对称、非零：不是只查固定三峰。
    orders = dict(zip(s["orders"], s["order_efficiency"]))
    assert orders[-1] > 0 and math.isclose(orders[-1], orders[1], rel_tol=1e-6)


def test_spectral_peak_shifts_with_view():
    # 转动视角时共振波长平移，颜色必须连续变化，而不是固定三峰下的跳变。
    colors = [
        tuple(round(c, 3) for c in m.holo_spectral_diffraction(incidence_deg=a)["rgb"])
        for a in (-30, -15, 0, 15, 30)
    ]
    assert len(set(colors)) >= 3
    # 对称视角给出相同颜色（无手性泄漏）。
    assert colors[0] == colors[-1]
    assert colors[1] == colors[-2]


def test_mip_preserves_period_instead_of_flattening():
    r = m.holo_grating_period_mip(period_nm=720, distance=100.0)
    assert r["period_preserved"] is True
    assert r["diffraction_visible"] is True
    # mip 被周期上限钳住，不会随距离无限升高。
    assert r["lod"] <= r["lod_period_cap"] + 1e-9
    assert r["iridescence_attenuation"] > 0.0


def test_subwavelength_period_fades_not_flattens():
    r = m.holo_grating_period_mip(period_nm=400, wavelength_nm=550)
    assert r["diffraction_visible"] is False
    assert r["iridescence_attenuation"] == 0.0


def test_mirrored_tangent_is_repaired():
    right = m.holo_tangent_handedness(tangent=(1, 0, 0), bitangent=(0, 1, 0))
    left = m.holo_tangent_handedness(tangent=(1, 0, 0), bitangent=(0, -1, 0))
    assert left["mirrored"] is True
    assert left["flip_applied"] is True
    assert left["consistent"] is True
    # 自动修补把两侧归一到同一等级符号，左右不再镜像反色。
    assert right["order_sign"] == left["order_sign"] == 1
    # 切线被翻到法平面另一侧。
    assert left["tangent"][0] == pytest.approx(-1.0)
    # 显式要求镜像时才让等级反向。
    assert m.holo_tangent_handedness(bitangent=(0, -1, 0), flip_handedness=True)["order_sign"] == -1


def test_brdf_energy_normalized_at_reference_roughness():
    b = m.holo_brdf_energy_norm(roughness=0.3, reference_roughness=0.3)
    assert b["width_matches_reference"] is True
    assert math.isclose(b["energy_ratio"], 1.0, abs_tol=1e-9)
    assert b["overexposed"] is False
    # 多余的 2 倍峰值增益不再进入归一后的能量。
    assert math.isclose(b["normalized_peak"], b["peak"], rel_tol=1e-12)
    assert math.isclose(b["peak_ratio_vs_reference"], 2.0, rel_tol=1e-12)


def test_lut_keeps_negative_diffraction_order():
    lut = m.holo_lut_hdr_range()
    assert lut["signed"] is True
    assert lut["negative_preserved"] is True
    assert min(lut["decoded"]) < 0.0
    # 量化误差不超过半个步长，且不出现断阶。
    assert lut["max_error"] <= lut["step"] / 2 + 1e-12
    assert lut["staircase"] is False
    # 旧的 8 bit [0,1] 编码会把负样本全部截掉。
    assert lut["legacy_negative_lost"] > 0


def test_view_replay_is_deterministic_and_continuous():
    a = m.holo_view_replay()
    b = m.holo_view_replay()
    assert a["digest"] == b["digest"]
    assert a["monotonic_frames"] is True
    assert a["continuous"] is True
    assert len(a["angles_deg"]) == a["steps"]
    assert m.determinism_holofoil()["stable"] is True


def test_validate_and_audit_pass():
    assert m.validate_holofoil()["ok"] is True
    audit = m.audit_holofoil()
    assert audit["clean"] is True and audit["issues"] == []
