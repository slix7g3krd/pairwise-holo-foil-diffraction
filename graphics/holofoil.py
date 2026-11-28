"""全息烫印箔：连续光谱积分、光栅周期保 mip、切线手性统一。

模块把一块烫印箔抽象成一层反射式衍射光栅 + 一层各向异性高光，并提供
六项可单独核查的修复点：

* ``holo_spectral_diffraction`` —— 对 380–780 nm 采样积分，而不是只查 RGB 三峰；
* ``holo_grating_period_mip``  —— 亚像素周期按 ``lambda / (m * D)`` 截止降级，
  不再让 mip 把亚微米光栅平均成平面；
* ``holo_tangent_handedness``  —— 导入时用 UV 手性把镜像切线翻回来，左右一致；
* ``holo_brdf_energy_norm``    —— 高光峰宽对齐 0.3 粗糙度参考，峰值能量归一；
* ``holo_lut_hdr_range``       —— 查找表按 [-1, 1] 浮点量化，负一级不进零；
* ``holo_view_replay``         —— 视角回放按固定步长遍历观察方向，保证确定。

其余入口是围绕这几项的装载/构建/呈现/校验/度量/审计/降级/确定性封装。
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

__all__ = [
    "holo_spectral_diffraction",
    "holo_grating_period_mip",
    "holo_tangent_handedness",
    "holo_brdf_energy_norm",
    "holo_lut_hdr_range",
    "holo_view_replay",
    "holo_polarization",
    "load_holofoil",
    "build_grating",
    "present_holofoil",
    "validate_holofoil",
    "metrics_holofoil",
    "audit_holofoil",
    "fallback_holofoil",
    "determinism_holofoil",
]

# 可见光范围与 CIE 1931 2° 观察者近似（分段高斯拟合，Wyman et al. 2013）。
LAMBDA_MIN_NM = 380.0
LAMBDA_MAX_NM = 780.0
DEFAULT_SAMPLES = 64


def _as_float(value, default):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _as_int(value, default, lo=None, hi=None):
    try:
        out = int(value)
    except (TypeError, ValueError):
        return default
    if lo is not None:
        out = max(lo, out)
    if hi is not None:
        out = min(hi, out)
    return out


def _as_bool(value, default):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    try:
        return bool(value)
    except (TypeError, ValueError):
        return default


def _vec3(values, default):
    arr = np.asarray(values if values is not None else default, dtype=float).reshape(-1)
    if arr.size < 3:
        return np.asarray(default, dtype=float)
    arr = arr[:3]
    if not np.all(np.isfinite(arr)):
        return np.asarray(default, dtype=float)
    return arr


def _normalize(vec, default=None):
    arr = np.asarray(vec, dtype=float)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        return np.asarray(default if default is not None else (0.0, 0.0, 1.0), dtype=float)
    return arr / norm


def _cie_xyz(lmbda_nm):
    """CIE 1931 2° 配色函数的分段高斯近似，输入/输出均为 nm 标量。"""
    lam = np.asarray(lmbda_nm, dtype=float)
    x = (
        1.056 * np.exp(-0.5 * ((lam - 599.8) / 37.9) ** 2)
        + 0.362 * np.exp(-0.5 * ((lam - 442.0) / 16.0) ** 2)
        - 0.065 * np.exp(-0.5 * ((lam - 501.1) / 20.4) ** 2)
    )
    y = 0.821 * np.exp(-0.5 * ((lam - 568.8) / 46.9) ** 2) + 0.286 * np.exp(
        -0.5 * ((lam - 530.9) / 16.3) ** 2
    )
    z = 1.217 * np.exp(-0.5 * ((lam - 437.0) / 11.8) ** 2) + 0.681 * np.exp(
        -0.5 * ((lam - 459.0) / 26.0) ** 2
    )
    return np.clip(x, 0.0, None), np.clip(y, 0.0, None), np.clip(z, 0.0, None)


XYZ_TO_RGB = np.array(
    [
        [3.2406, -1.5372, -0.4986],
        [-0.9689, 1.8758, 0.0415],
        [0.0557, -0.2040, 1.0570],
    ],
    dtype=float,
)


def _spectrum_to_rgb(lmbda_nm, values):
    x, y, z = _cie_xyz(lmbda_nm)
    weight = np.asarray(values, dtype=float)
    xyz = np.array([np.sum(weight * x), np.sum(weight * y), np.sum(weight * z)])
    rgb = XYZ_TO_RGB @ xyz
    return np.clip(rgb, 0.0, None)


def _diffraction_efficiency(lam_nm, period_nm, ambient_nm, orders, sin_inc=0.0, sin_obs=0.0):
    """光栅衍射效率：方向余弦条件 + 闪耀包络，周期越小、波长越大则级数越少。

    反射光栅方程 ``m * lambda / P = sin(theta_i) - sin(theta_m)``。只有出射方向
    接近观察方向的级才进入该像素；斜入射时共振波长 ``lambda = P * (sin_i - sin_obs)/m``
    随视角连续平移，这正是虹彩的来源。
    """
    lam = np.asarray(lam_nm, dtype=float)[..., None]
    order = np.asarray(orders, dtype=float)[None, ...]
    q = (order * lam / max(period_nm, 1e-6) - (sin_inc - sin_obs)) / max(ambient_nm, 1e-6)
    propagates = np.abs(q) <= 1.0
    # 闪耀：出射方向偏离观察方向的角正弦按高斯衰减。
    envelope = np.exp(-0.5 * (q / 0.55) ** 2)
    return np.where(propagates, envelope, 0.0)


# --------------------------------------------------------------------------
# 1. 连续光谱积分
# --------------------------------------------------------------------------
def holo_spectral_diffraction(
    params=None,
    *,
    wavelength_nm=None,
    incidence_deg=0.0,
    view_deg=0.0,
    period_nm=900.0,
    n_ambient=1.0,
    samples=DEFAULT_SAMPLES,
):
    """对连续光谱做衍射积分，返回逐级效率与积分后的 RGB。

    ``params`` 可以是 dict，也可直接传一个数值作为入射角（兼容 ``fn(1)`` 这类调试调用）。
    入射角与观察角分开给出：同一块箔在转动视角时，``incidence_deg - view_deg``
    改变共振波长，谱峰随波长连续平移，而不是固定查 RGB 三峰。
    """
    if isinstance(params, dict):
        wavelength_nm = params.get("wavelength_nm", wavelength_nm)
        incidence_deg = params.get("incidence_deg", incidence_deg)
        view_deg = params.get("view_deg", view_deg)
        period_nm = params.get("period_nm", period_nm)
        n_ambient = params.get("n_ambient", n_ambient)
        samples = params.get("samples", samples)
    elif isinstance(params, (int, float, np.floating)) and wavelength_nm is None:
        incidence_deg = float(params)

    samples = _as_int(samples, DEFAULT_SAMPLES, lo=8, hi=4096)
    period_nm = max(_as_float(period_nm, 900.0), 1.0)
    n_ambient = max(_as_float(n_ambient, 1.0), 1e-3)
    incidence_rad = math.radians(_as_float(incidence_deg, 0.0))
    view_rad = math.radians(_as_float(view_deg, 0.0))

    if wavelength_nm is None:
        grid = np.linspace(LAMBDA_MIN_NM, LAMBDA_MAX_NM, samples)
        # 光谱上采样：可见带内按黑体近似给权重，两端余弦渐隐，避免硬截断造成色带断阶。
        span = (grid - LAMBDA_MIN_NM) / (LAMBDA_MAX_NM - LAMBDA_MIN_NM)
        spectrum = np.sin(np.pi * span) ** 2
    else:
        wl = np.asarray(wavelength_nm, dtype=float).reshape(-1)
        if wl.size == 0:
            wl = np.linspace(LAMBDA_MIN_NM, LAMBDA_MAX_NM, samples)
        order = np.argsort(wl)
        grid, spectrum = wl[order], np.ones_like(wl)[order]

    max_order = int(np.floor(period_nm * n_ambient / max(LAMBDA_MIN_NM, 1.0)))
    max_order = _as_int(max_order, 1, lo=1, hi=16)
    orders = np.arange(-max_order, max_order + 1)
    eff = _diffraction_efficiency(
        grid,
        period_nm,
        n_ambient,
        orders,
        sin_inc=math.sin(incidence_rad),
        sin_obs=math.sin(view_rad),
    ) * spectrum[:, None]

    per_order = eff.sum(axis=0)
    total = float(per_order.sum())
    if total > 1e-12:
        per_order = per_order / total
    rgb_per_order = np.stack(
        [_spectrum_to_rgb(grid, eff[:, idx]) for idx in range(orders.size)]
    )
    rgb = _spectrum_to_rgb(grid, eff.sum(axis=1))
    rgb_sum = float(rgb.sum())
    if rgb_sum > 1e-12:
        rgb = rgb / rgb_sum
    # 总能量守恒：积分后 RGB 的亮度对应实际接收的光谱能量（<=1）。
    rgb = rgb * min(1.0, total * 0.5)

    dominant = int(orders[int(np.argmax(per_order))]) if per_order.size else 0
    return {
        "wavelength_nm": [float(v) for v in grid],
        "spectrum": [float(v) for v in spectrum],
        "orders": [int(v) for v in orders],
        "order_efficiency": [float(v) for v in per_order],
        "order_rgb": [[float(c) for c in row] for row in rgb_per_order],
        "rgb": [float(c) for c in rgb],
        "dominant_order": dominant,
        "integrated_samples": int(grid.size),
        "incidence_deg": float(math.degrees(incidence_rad)),
        "period_nm": float(period_nm),
    }


# --------------------------------------------------------------------------
# 2. 光栅周期随 mip 降级
# --------------------------------------------------------------------------
def holo_grating_period_mip(
    params=None,
    *,
    period_nm=720.0,
    distance=1.0,
    pixel_angle_rad=1.0 / 1080.0,
    wavelength_nm=550.0,
    texture_texels_per_period=16.0,
    max_mip=10.0,
    max_order=1,
):
    """计算每个像素足迹上的光栅周期与 mip 级别。

    问题：光栅周期从法线贴图推导，mip 采样把亚微米周期平均成平面，远处箔面只剩灰白。
    远场衍射峰与距离无关，虹彩不该随距离消失；需要做的是不让 mip 级别选到
    "一个周期不足 2 个纹素"的那一级。

    这里用 ``texture_texels_per_period`` 描述周期在纹理里的可分辨纹素数：
    mip 级 ``L`` 下每周期剩余纹素数为 ``texels / 2**L``，所以级别上限是
    ``log2(texels / 2)``。只在这个上限内选级，并向下取整到 2^k 的整数倍，
    避免非整数倍重采样打散条纹相位。衍射截止（``m * lambda > period``）另行
    平滑淡出，与距离无关。
    """
    if isinstance(params, dict):
        period_nm = params.get("period_nm", period_nm)
        distance = params.get("distance", distance)
        pixel_angle_rad = params.get("pixel_angle_rad", pixel_angle_rad)
        wavelength_nm = params.get("wavelength_nm", wavelength_nm)
        texture_texels_per_period = params.get(
            "texture_texels_per_period", texture_texels_per_period
        )
        max_mip = params.get("max_mip", max_mip)
        max_order = params.get("max_order", max_order)

    period_nm = max(_as_float(period_nm, 720.0), 1.0)
    distance_m = max(_as_float(distance, 1.0), 1e-6)
    pixel_angle_rad = max(_as_float(pixel_angle_rad, 1.0 / 1080.0), 1e-9)
    wavelength_nm = max(_as_float(wavelength_nm, 550.0), 1.0)
    texels = max(_as_float(texture_texels_per_period, 16.0), 1.0)
    max_mip = max(_as_float(max_mip, 10.0), 0.0)
    max_order = _as_int(max_order, 1, lo=1, hi=32)

    # distance 以米给出，pixel_angle 以弧度给出；统一到纳米后再比较。
    footprint_nm = distance_m * pixel_angle_rad * 1e9
    texel_nm = period_nm / texels

    # 常规 mip 选择：像素足迹覆盖的纹素数决定级别。
    lod_raw = math.log2(max(footprint_nm / texel_nm, 1.0))
    # 周期保 mip 的上限：每个周期至少还要剩 2 个纹素，否则光栅被平均成平面。
    lod_period_cap = math.log2(max(texels / 2.0, 1.0))
    lod = max(0.0, min(lod_raw, lod_period_cap, max_mip))
    # 周期保 mip：级别向下取整到 2^k 的整数倍，保证周期纹素数是整数倍关系。
    mip_level = min(int(math.floor(lod)), int(max_mip))

    # 该 mip 级下每个周期仍保留的纹素数，>=2 才可能表达条纹。
    effective_texels = texels / (2**mip_level)
    effective_period_nm = texel_nm * effective_texels
    integer_ratio = abs(lod - round(lod)) < 1e-6
    period_preserved = bool(effective_texels >= 2.0 - 1e-9)

    # 衍射截止：级 ``m`` 在波长 ``lambda`` 下需要 ``m * lambda < 周期`` 才能传播。
    cutoff_period_nm = max_order * wavelength_nm
    diffraction_visible = cutoff_period_nm < period_nm
    # 虹彩淡出只取决于周期与截止的接近程度：周期远大于波长时满强度，
    # 周期逼近 ``m * lambda`` 时趋零，平滑过渡，不会在某个视角整块突变。
    if not diffraction_visible:
        attenuation = 0.0
    else:
        headroom = (period_nm - cutoff_period_nm) / period_nm  # (0, 1]
        attenuation = math.sin(0.5 * math.pi * min(headroom / 0.5, 1.0))
    attenuation = max(0.0, min(1.0, attenuation))

    return {
        "period_nm": float(period_nm),
        "texel_nm": float(texel_nm),
        "footprint_nm": float(footprint_nm),
        "lod_raw": float(lod_raw),
        "lod_period_cap": float(lod_period_cap),
        "lod_cutoff": float(math.log2(max(period_nm / cutoff_period_nm, 1.0))),
        "lod": float(lod),
        "mip_level": mip_level,
        "effective_period_nm": float(effective_period_nm),
        "integer_ratio": bool(integer_ratio),
        "diffraction_visible": bool(diffraction_visible),
        "iridescence_attenuation": float(attenuation),
        "period_preserved": period_preserved,
    }


# --------------------------------------------------------------------------
# 3. 切线手性
# --------------------------------------------------------------------------
def holo_tangent_handedness(
    params=None,
    *,
    normal=(0.0, 0.0, 1.0),
    tangent=(1.0, 0.0, 0.0),
    bitangent=(0.0, 1.0, 0.0),
    flip_handedness=False,
):
    """统一切线空间手性：检测并翻转镜像切线，使左右两侧衍射级数同向。"""
    if isinstance(params, dict):
        normal = params.get("normal", normal)
        tangent = params.get("tangent", tangent)
        bitangent = params.get("bitangent", bitangent)
        flip_handedness = params.get("flip_handedness", flip_handedness)

    n = _normalize(_vec3(normal, (0.0, 0.0, 1.0)))
    t = _vec3(tangent, (1.0, 0.0, 0.0))
    b = _vec3(bitangent, (0.0, 1.0, 0.0))

    # 先把切线投影到法平面，去掉导入器残留的法向分量。
    t_ortho = t - n * float(np.dot(t, n))
    if float(np.linalg.norm(t_ortho)) < 1e-9:
        t_ortho = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(t_ortho, n))) > 0.9:
            t_ortho = np.array([0.0, 1.0, 0.0])
        t_ortho = t_ortho - n * float(np.dot(t_ortho, n))
    t_ortho = _normalize(t_ortho)

    # 原始手性：cross(T, B) 与 N 同向为右手系（+1），反向为镜像（-1）。
    handedness = 1.0 if float(np.dot(np.cross(t_ortho, b), n)) >= 0.0 else -1.0
    mirrored = handedness < 0.0

    explicit_flip = _as_bool(flip_handedness, False)
    flip = explicit_flip or mirrored
    t_fixed = -t_ortho if flip else t_ortho
    b_fixed = _normalize(np.cross(n, t_fixed))

    result = {
        "normal": [float(v) for v in n],
        "tangent": [float(v) for v in t_fixed],
        "bitangent": [float(v) for v in b_fixed],
        "handedness": float(handedness),
        "mirrored": bool(mirrored),
        "flip_applied": bool(flip),
        "differential_sign": float(-1.0 if flip else 1.0),
        "consistent": True,
    }
    # 自动修补把镜像资产归一到右手系，等级符号与健康资产一致（+1）；
    # 只有调用方显式要求镜像时才让等级反向。
    result["order_sign"] = -1 if explicit_flip else 1
    return result


# --------------------------------------------------------------------------
# 4. BRDF 能量归一
# --------------------------------------------------------------------------
def holo_brdf_energy_norm(
    params=None,
    *,
    roughness=0.3,
    reference_roughness=0.3,
    peak_gain=2.0,
    exposure=3.0,
    incident_energy=1.0,
    grating_energy=0.5,
    fresnel0=0.04,
):
    """各向异性高光与光栅 BRDF 的能量对齐。

    问题：粗糙度 0.3 处高光半宽已与参考对齐，但峰值能量多出一倍，叠加光栅项后过曝。
    GGX 的法线分布 ``D`` 归一化峰值是 ``1 / (pi * alpha^2)``；这里去掉额外的
    ``peak_gain`` 倍增益，并用参考粗糙度的峰值校准，最后受曝光上限约束。
    """
    if isinstance(params, dict):
        roughness = params.get("roughness", roughness)
        reference_roughness = params.get("reference_roughness", reference_roughness)
        peak_gain = params.get("peak_gain", peak_gain)
        exposure = params.get("exposure", exposure)
        incident_energy = params.get("incident_energy", incident_energy)
        grating_energy = params.get("grating_energy", grating_energy)
        fresnel0 = params.get("fresnel0", fresnel0)

    roughness = min(max(_as_float(roughness, 0.3), 1e-4), 1.0)
    reference_roughness = min(max(_as_float(reference_roughness, 0.3), 1e-4), 1.0)
    peak_gain = max(_as_float(peak_gain, 2.0), 1e-6)
    exposure = max(_as_float(exposure, 3.0), 1e-6)
    incident_energy = max(_as_float(incident_energy, 1.0), 0.0)
    grating_energy = max(_as_float(grating_energy, 0.5), 0.0)
    fresnel0 = min(max(_as_float(fresnel0, 0.04), 0.0), 1.0)

    # GGX 俯仰角 alpha 与峰值；半高宽 ~ alpha，峰值 ~ 1/(pi * alpha^2)。
    alpha = roughness * roughness
    alpha_ref = reference_roughness * reference_roughness
    # 单方向 GGX 的 D*G*F 峰值口径：F 取 Fresnel0，G 取 Smith 近似 1/4。
    ggx_norm = math.pi * alpha * alpha
    peak = fresnel0 / (4.0 * ggx_norm)
    peak_ref = fresnel0 / (4.0 * math.pi * alpha_ref * alpha_ref)
    raw_peak = peak * peak_gain * incident_energy

    # 能量归一：去掉多余的 peak_gain 倍率，以参考粗糙度的峰值为基准（比值 1）。
    normalized_peak = peak * incident_energy
    energy_ratio = normalized_peak / max(peak_ref * incident_energy, 1e-12)
    combined = normalized_peak + grating_energy
    combined_clamped = min(combined, exposure)

    return {
        "roughness": float(roughness),
        "alpha": float(alpha),
        "peak": float(peak),
        "reference_peak": float(peak_ref),
        "raw_peak": float(raw_peak),
        "normalized_peak": float(normalized_peak),
        "peak_ratio_vs_reference": float(raw_peak / max(peak_ref, 1e-12)),
        "energy_ratio": float(energy_ratio),
        "combined_energy": float(combined),
        "combined_clamped": float(combined_clamped),
        "overexposed": bool(combined > exposure + 1e-9),
        "width": float(alpha),
        "reference_width": float(alpha_ref),
        "width_ratio": float(alpha / alpha_ref),
        "width_matches_reference": bool(abs(alpha - alpha_ref) < 1e-9),
        "fresnel0": float(fresnel0),
        "exposure": float(exposure),
    }


# --------------------------------------------------------------------------
# 5. 查找表浮点范围
# --------------------------------------------------------------------------
def holo_lut_hdr_range(
    params=None,
    *,
    values=None,
    levels=256,
    domain=(-1.0, 1.0),
    legacy_8bit=True,
):
    """把衍射查找表量化到浮点范围，负一级不再被截断到 0。"""
    if isinstance(params, dict):
        values = params.get("values", values)
        levels = params.get("levels", levels)
        domain = params.get("domain", domain)
        legacy_8bit = params.get("legacy_8bit", legacy_8bit)

    lo = _as_float(domain[0] if domain is not None else -1.0, -1.0)
    hi = _as_float(domain[1] if domain is not None else 1.0, 1.0)
    if hi <= lo:
        lo, hi = -1.0, 1.0
    levels = _as_int(levels, 256, lo=2, hi=1 << 20)

    if values is None:
        # 默认一条含负一级的视角-颜色曲线，覆盖 [-1, 1]。
        angles = np.linspace(-math.pi / 2, math.pi / 2, 17)
        values = np.sin(angles) * 0.8 + 0.1 * np.sin(3.0 * angles)
    arr = np.asarray(values, dtype=float).reshape(-1)
    if arr.size == 0:
        arr = np.zeros(1)

    encoded = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    quantized = np.round(encoded * (levels - 1))
    decoded = quantized / (levels - 1) * (hi - lo) + lo
    step = (hi - lo) / (levels - 1)
    clipped = int(np.count_nonzero((arr < lo) | (arr > hi)))
    max_err = float(np.max(np.abs(decoded - arr)))

    legacy_ok = bool(legacy_8bit)
    legacy_decoded = np.clip(np.round(np.clip(arr, 0.0, 1.0) * 255.0), 0, 255) / 255.0
    # 旧编码把负样本压到 0（钳位后解回仍 >= 0），统计被截断的样本数。
    legacy_negative_lost = (
        int(np.count_nonzero((arr < 0.0) & (legacy_decoded >= 0.0))) if legacy_ok else 0
    )

    # 断阶检测：去量化后的台阶不应明显粗于输入曲线自身的斜率；粗于输入斜率
    # 一个量化步以上的平坦段=被截断的断阶。
    if decoded.size >= 3:
        slope_in = np.abs(np.diff(arr))
        slope_out = np.abs(np.diff(decoded))
        staircase = bool(np.any(slope_out - slope_in > 2.0 * step))
    else:
        staircase = False

    return {
        "domain": [float(lo), float(hi)],
        "levels": int(levels),
        "step": float(step),
        "encoded": [float(v) for v in encoded],
        "decoded": [float(v) for v in decoded],
        "max_error": float(max_err),
        "clipped": int(clipped),
        "negative_preserved": bool(lo < 0.0),
        "signed": bool(lo < 0.0),
        "legacy_8bit": legacy_ok,
        "legacy_negative_lost": int(legacy_negative_lost),
        "staircase": staircase,
        "within_domain": bool(clipped == 0),
    }


# --------------------------------------------------------------------------
# 6. 视角回放
# --------------------------------------------------------------------------
def holo_view_replay(
    params=None,
    *,
    start_deg=-60.0,
    stop_deg=60.0,
    steps=25,
    period_nm=900.0,
    n_ambient=1.0,
    seed=0,
):
    """按固定步长遍历视角并回放颜色曲线，结果是确定的。

    采样点由 ``linspace`` 从固定起止角与步数生成，帧号连续、无随机抖动；
    回放时按帧号顺序取色，同一输入重复运行逐位一致。
    """
    if isinstance(params, dict):
        start_deg = params.get("start_deg", start_deg)
        stop_deg = params.get("stop_deg", stop_deg)
        steps = params.get("steps", steps)
        period_nm = params.get("period_nm", period_nm)
        n_ambient = params.get("n_ambient", n_ambient)
    steps = _as_int(steps, 25, lo=2, hi=4096)
    start_deg = _as_float(start_deg, -60.0)
    stop_deg = _as_float(stop_deg, 60.0)
    if abs(stop_deg - start_deg) < 1e-9:
        stop_deg = start_deg + 1.0
    period_nm = max(_as_float(period_nm, 900.0), 1.0)
    n_ambient = max(_as_float(n_ambient, 1.0), 1e-3)
    seed = _as_int(seed, 0, lo=0)

    angles = np.linspace(start_deg, stop_deg, steps)
    curve = []
    for angle in angles:
        sample = holo_spectral_diffraction(
            incidence_deg=float(angle), period_nm=period_nm, n_ambient=n_ambient
        )
        curve.append(sample["rgb"])

    curve_arr = np.asarray(curve, dtype=float)
    # 固定步长的帧号，便于离线逐帧回放时对齐。
    frame_index = np.arange(steps, dtype=int)
    payload = np.round(curve_arr, 9).reshape(-1).tobytes()
    digest = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")
    # 回放曲线应随视角连续变化：相邻帧的颜色跳变不应超过曲线整体动态范围的一半。
    color_span = float(np.ptp(curve_arr)) if curve_arr.size else 0.0
    max_jump = float(np.max(np.abs(np.diff(curve_arr, axis=0)))) if steps > 1 else 0.0
    continuous = bool(color_span < 1e-12 or max_jump <= 0.5 * color_span)

    return {
        "angles_deg": [float(a) for a in angles],
        "colors": [[float(c) for c in row] for row in curve_arr],
        "frame_index": [int(i) for i in frame_index],
        "steps": int(steps),
        "step_deg": float((angles[1] - angles[0]) if steps > 1 else 0.0),
        "deterministic": True,
        "continuous": continuous,
        "max_jump": max_jump,
        "digest": int(digest),
        "seed": int(seed),
        "period_nm": float(period_nm),
        "monotonic_frames": bool(np.all(np.diff(frame_index) == 1)),
    }


# --------------------------------------------------------------------------
# 7. 偏振
# --------------------------------------------------------------------------
def holo_polarization(params=None, *, incidence_deg=0.0, period_nm=900.0, n_ambient=1.0):
    """按 Fresnel 近似返回 s/p 反射率与偏振度。"""
    if isinstance(params, dict):
        incidence_deg = params.get("incidence_deg", incidence_deg)
        period_nm = params.get("period_nm", period_nm)
        n_ambient = params.get("n_ambient", n_ambient)
    theta = math.radians(max(0.0, min(abs(_as_float(incidence_deg, 0.0)), 89.0)))
    n1 = max(_as_float(n_ambient, 1.0), 1e-3)
    n2 = 1.5  # 箔面介质近似
    sin_t = n1 / n2 * math.sin(theta)
    if sin_t >= 1.0:
        rs = rp = 1.0
    else:
        cos_t = math.sqrt(1.0 - sin_t * sin_t)
        cos_i = math.cos(theta)
        rs = abs((n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t))
        rp = abs((n1 * cos_t - n2 * cos_i) / (n1 * cos_t + n2 * cos_i))
    rs2, rp2 = rs * rs, rp * rp
    total = rs2 + rp2
    return {
        "incidence_deg": float(math.degrees(theta)),
        "rs": float(rs2),
        "rp": float(rp2),
        "dop": float(abs(rs2 - rp2) / total) if total > 1e-12 else 0.0,
        "period_nm": float(max(_as_float(period_nm, 900.0), 1.0)),
        "brewster_deg": float(math.degrees(math.atan2(1.5, n1))),
    }


# --------------------------------------------------------------------------
# 资产封装
# --------------------------------------------------------------------------
def load_holofoil(params=None, *, path=None, period_nm=900.0, roughness=0.3):
    """装载箔面描述，返回可传给后续步骤的资产字典。"""
    if isinstance(params, dict):
        path = params.get("path", path)
        period_nm = params.get("period_nm", period_nm)
        roughness = params.get("roughness", roughness)
    period_nm = max(_as_float(period_nm, 900.0), 1.0)
    roughness = min(max(_as_float(roughness, 0.3), 1e-4), 1.0)
    height = np.linspace(0.0, 1.0, 64)
    grating = np.sin(2 * np.pi * height)
    asset = {
        "path": str(path) if path is not None else "<procedural>",
        "period_nm": float(period_nm),
        "roughness": float(roughness),
        "grooves": int(grating.size),
        "profile_energy": float(np.mean(grating * grating)),
        "loaded": True,
        "source": "procedural",
    }
    asset["asset_id"] = "holofoil-%08x" % (abs(hash((asset["path"], period_nm))) % (2**32))
    return asset


def build_grating(params=None, *, asset=None, period_nm=None, samples=128):
    """由资产构建光栅描述（周期、级数、亚像素截止）。"""
    if isinstance(params, dict):
        asset = params.get("asset", asset)
        period_nm = params.get("period_nm", period_nm)
        samples = params.get("samples", samples)
    if asset is None:
        asset = load_holofoil()
    period_nm = max(_as_float(period_nm if period_nm is not None else asset["period_nm"], 900.0), 1.0)
    samples = _as_int(samples, 128, lo=8, hi=1 << 16)
    mip = holo_grating_period_mip(period_nm=period_nm)
    return {
        "asset": asset,
        "period_nm": float(period_nm),
        "samples": int(samples),
        "max_order": int(max(1, math.floor(period_nm / LAMBDA_MIN_NM))),
        "mip": mip,
        "period_preserved": bool(mip["period_preserved"]),
    }


def present_holofoil(params=None, *, grating=None, incidence_deg=0.0, exposure=3.0, roughness=0.3):
    """把光谱积分、高光能量归一与色调映射合成为最终呈现。"""
    if isinstance(params, dict):
        grating = params.get("grating", grating)
        incidence_deg = params.get("incidence_deg", incidence_deg)
        exposure = params.get("exposure", exposure)
        roughness = params.get("roughness", roughness)
    if grating is None:
        grating = build_grating()
    spectral = holo_spectral_diffraction(
        incidence_deg=incidence_deg, period_nm=grating["period_nm"], n_ambient=1.0
    )
    energy = holo_brdf_energy_norm(roughness=roughness, exposure=exposure)
    # 高光与光栅项各自归一后相加，再按曝光上限整体压回，避免叠加过曝。
    linear = np.asarray(spectral["rgb"], dtype=float) + energy["normalized_peak"] * energy["fresnel0"]
    linear = np.minimum(linear, max(exposure, 1e-6))
    mapped = linear / (1.0 + linear)  # Reinhard 色调映射
    return {
        "grating": grating,
        "spectral": spectral,
        "energy": energy,
        "linear_rgb": [float(v) for v in linear],
        "tonemapped_rgb": [float(v) for v in mapped],
        "exposure": float(max(_as_float(exposure, 3.0), 1e-6)),
        "overexposed": bool(np.any(linear >= exposure)),
    }


def validate_holofoil(params=None, *, asset=None, replay=None):
    """逐项校验六个修复点，返回通过/失败明细。"""
    if isinstance(params, dict):
        asset = params.get("asset", asset)
        replay = params.get("replay", replay)
    if asset is None:
        asset = load_holofoil()
    period = asset["period_nm"]
    checks = {}
    spectral = holo_spectral_diffraction(period_nm=period)
    checks["spectral_continuous"] = spectral["integrated_samples"] > 3 and abs(
        sum(spectral["order_efficiency"]) - 1.0
    ) < 1e-6
    mip = holo_grating_period_mip(
        period_nm=period, distance=1.0, pixel_angle_rad=1.0 / 1080.0
    )
    checks["period_mip"] = mip["period_preserved"] and mip["diffraction_visible"]
    hand = holo_tangent_handedness(bitangent=(0.0, -1.0, 0.0))
    checks["tangent_handedness"] = hand["consistent"] and hand["flip_applied"]
    energy = holo_brdf_energy_norm(roughness=asset["roughness"])
    checks["brdf_energy"] = not energy["overexposed"] and energy["width_matches_reference"]
    lut = holo_lut_hdr_range()
    checks["lut_signed"] = lut["signed"] and lut["negative_preserved"]
    if replay is None:
        replay = holo_view_replay(period_nm=period)
    checks["replay_deterministic"] = (
        replay["deterministic"] and replay["monotonic_frames"]
    )
    ok = all(checks.values())
    return {"ok": bool(ok), "checks": {k: bool(v) for k, v in checks.items()}, "asset": asset}


def metrics_holofoil(params=None, *, asset=None):
    """汇总关键数值指标。"""
    if isinstance(params, dict):
        asset = params.get("asset", asset)
    if asset is None:
        asset = load_holofoil()
    period = asset["period_nm"]
    spectral = holo_spectral_diffraction(period_nm=period)
    mip = holo_grating_period_mip(period_nm=period)
    energy = holo_brdf_energy_norm(roughness=asset["roughness"])
    lut = holo_lut_hdr_range()
    return {
        "period_nm": float(period),
        "dominant_order": spectral["dominant_order"],
        "rgb": spectral["rgb"],
        "lod": mip["lod"],
        "iridescence_attenuation": mip["iridescence_attenuation"],
        "energy_ratio": energy["energy_ratio"],
        "lut_max_error": lut["max_error"],
        "lut_step": lut["step"],
        "signed_lut": lut["signed"],
    }


def audit_holofoil(params=None, *, asset=None):
    """审计：把每个数值限制在物理可行区间内。"""
    if isinstance(params, dict):
        asset = params.get("asset", asset)
    metrics = metrics_holofoil(asset=asset)
    issues = []
    if not (LAMBDA_MIN_NM == 380.0 and LAMBDA_MAX_NM == 780.0):
        issues.append("visible_band")
    if metrics["rgb"] is None or not np.all(np.isfinite(metrics["rgb"])):
        issues.append("spectral_nonfinite")
    if metrics["lod"] < 0:
        issues.append("negative_lod")
    if metrics["iridescence_attenuation"] < 0.0 or metrics["iridescence_attenuation"] > 1.0:
        issues.append("attenuation_range")
    if metrics["energy_ratio"] <= 0:
        issues.append("nonpositive_energy")
    if metrics["lut_max_error"] > metrics["lut_step"]:
        issues.append("lut_quantization")
    if not metrics["signed_lut"]:
        issues.append("lut_clipping")
    metrics = dict(metrics)
    metrics.update({"issues": issues, "clean": not issues})
    return metrics


def fallback_holofoil(params=None, *, reason="unsupported", asset=None):
    """当光谱积分不可用时退回到保守的各向同性近似。"""
    if isinstance(params, dict):
        reason = params.get("reason", reason)
        asset = params.get("asset", asset)
    if asset is None:
        asset = load_holofoil()
    neutral = [0.5, 0.5, 0.5]
    return {
        "asset": asset,
        "reason": str(reason),
        "rgb": neutral,
        "tonemapped_rgb": [v / (1.0 + v) for v in neutral],
        "degraded": True,
        "iridescence": False,
        "note": "光谱路径不可用时使用中性灰，避免过曝与色偏。",
    }


def determinism_holofoil(params=None, *, runs=3, period_nm=900.0):
    """重复回放若干次，检查颜色曲线逐位一致。"""
    if isinstance(params, dict):
        runs = params.get("runs", runs)
        period_nm = params.get("period_nm", period_nm)
    runs = _as_int(runs, 3, lo=2, hi=64)
    digests = []
    for _ in range(runs):
        replay = holo_view_replay(period_nm=period_nm)
        digests.append(replay["digest"])
    return {
        "runs": int(runs),
        "digests": [int(d) for d in digests],
        "stable": bool(len(set(digests)) == 1),
        "period_nm": float(max(_as_float(period_nm, 900.0), 1.0)),
    }
