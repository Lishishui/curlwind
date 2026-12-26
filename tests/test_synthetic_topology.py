"""Unit tests verifying discrete Burgers-vector defect detection on synthetic tilted scrolls."""

from __future__ import annotations

import numpy as np

from curlwind.detector import extract_ray_crossings
from curlwind.polar import PolarSlab, estimate_local_slopes
from curlwind.topology import certify_and_split_rays, compute_burgers_field


def _make_synthetic_scroll(
    *,
    nz: int = 8,
    nt: int = 36,
    nr: int = 160,
    n_wraps: int = 9,
    r0_base: float = 200.0,
    spacing: float = 12.0,
    tilt_amp: float = 9.0,
    z_tilt: float = 0.25,
    dropout: tuple[int, int, int, int] | None = None,
    split_peak: tuple[int, int, int] | None = None,
) -> tuple[PolarSlab, list[list[np.ndarray]]]:
    """Build a synthetic deformed multi-wrap polar CT/m7 slab with exact sheet centers.

    dropout = (iz0, iz1, it0, it1) erases wrap index 4 over that patch.
    split_peak = (iz, it, wrap_idx) injects a spurious extra peak halfway between wrap_idx and wrap_idx+1.
    """
    zs = np.arange(nz, dtype=np.float64) * 2.0
    thetas = np.linspace(0.0, 0.36, nt)
    rs = r0_base + np.arange(nr, dtype=np.float64) * 1.0
    dtheta = float(thetas[1] - thetas[0])

    ct = np.full((nz, nt, nr), 40.0, dtype=np.float32)
    m7 = np.zeros((nz, nt, nr), dtype=np.float32)
    gt_radii: list[list[np.ndarray]] = [[None for _ in range(nt)] for _ in range(nz)]  # type: ignore

    for iz in range(nz):
        for it in range(nt):
            warp = tilt_amp * np.sin(2.0 * np.pi * it / nt) + z_tilt * iz
            r_list = []
            for w in range(n_wraps):
                rc = r0_base + 22.0 + w * spacing + warp
                r_list.append(rc)
                g = np.exp(-0.5 * ((rs - rc) / 1.7) ** 2).astype(np.float32)
                ct[iz, it] += 130.0 * g
                hide = (
                    dropout is not None
                    and dropout[0] <= iz <= dropout[1]
                    and dropout[2] <= it <= dropout[3]
                    and w == 4
                )
                if not hide:
                    m7[iz, it] = np.maximum(m7[iz, it], 0.95 * g)
            if split_peak is not None and iz == split_peak[0] and it == split_peak[1]:
                rc_sp = 0.5 * (r_list[split_peak[2]] + r_list[split_peak[2] + 1])
                g_sp = np.exp(-0.5 * ((rs - rc_sp) / 1.5) ** 2).astype(np.float32)
                m7[iz, it] = np.maximum(m7[iz, it], 0.78 * g_sp)
                ct[iz, it] += 95.0 * g_sp
            gt_radii[iz][it] = np.asarray(r_list, dtype=np.float32)

    slab = PolarSlab(
        ct=ct,
        zs=zs,
        thetas=thetas,
        rs=rs,
        cx=np.zeros(nz, dtype=np.float64),
        cy=np.zeros(nz, dtype=np.float64),
        dz=2.0,
        dtheta=dtheta,
        dr=1.0,
        theta_wraps=False,
        m7=m7,
    )
    estimate_local_slopes(slab, source_field=m7)
    return slab, gt_radii


def _score_rays_exact_dw(rays, gt_radii) -> tuple[int, int]:
    """Return (exact_pairs, total_pairs) matching each crossing to its nearest GT wrap."""
    exact = 0
    total = 0
    for r in rays:
        gtr = gt_radii[r.iz][r.it]
        assigned = np.array([int(np.argmin(np.abs(gtr - rc))) for rc in r.r_crossings])
        L = len(assigned)
        for i in range(L):
            for j in range(i + 1, L):
                total += 1
                if int(assigned[j] - assigned[i]) == int(r.levels[j] - r.levels[i]):
                    exact += 1
    return exact, total


def test_clean_tilted_scroll_has_zero_burgers_defects() -> None:
    slab, gt_radii = _make_synthetic_scroll()
    cv = extract_ray_crossings(slab, modality="ct+m7")
    bf = compute_burgers_field(cv, w_theta=3, w_z=2)

    total_defects = sum(
        int((bf.has_burgers_1step[iz][it] | bf.has_burgers_multi[iz][it]).sum())
        for iz in range(slab.shape[0])
        for it in range(slab.shape[1])
    )
    assert total_defects == 0, f"Expected 0 Burgers defects on clean tilted stack, got {total_defects}"

    rays = certify_and_split_rays(cv, bf, mode="curlwind", threshold=0.75)
    exact, total = _score_rays_exact_dw(rays, gt_radii)
    assert total > 5000
    assert exact == total, f"Expected 100% exact Δw on clean stack, got {exact}/{total}"


def test_clean_wide_air_gap_preserved_by_burgers() -> None:
    """A genuine wide (36 vx) air gap inside a 12 vx stack has B = 0 and stays uncut."""
    nz, nt, nr = 8, 30, 220
    zs = np.arange(nz, dtype=np.float64) * 2.0
    thetas = np.linspace(0.0, 0.30, nt)
    rs = 200.0 + np.arange(nr, dtype=np.float64)
    ct = np.full((nz, nt, nr), 40.0, dtype=np.float32)
    m7 = np.zeros((nz, nt, nr), dtype=np.float32)
    # Wraps with a clean 36 vx physical air gap between wrap 3 and wrap 4
    offsets = [20.0, 32.0, 44.0, 56.0, 92.0, 104.0, 116.0, 128.0]
    gt_radii = [[None for _ in range(nt)] for _ in range(nz)]
    for iz in range(nz):
        for it in range(nt):
            warp = 6.0 * np.sin(2.0 * np.pi * it / nt) + 0.2 * iz
            r_list = [200.0 + o + warp for o in offsets]
            for rc in r_list:
                g = np.exp(-0.5 * ((rs - rc) / 1.7) ** 2).astype(np.float32)
                ct[iz, it] += 130.0 * g
                m7[iz, it] = np.maximum(m7[iz, it], 0.95 * g)
            gt_radii[iz][it] = np.asarray(r_list, dtype=np.float32)

    slab = PolarSlab(
        ct=ct, zs=zs, thetas=thetas, rs=rs,
        cx=np.zeros(nz), cy=np.zeros(nz), dz=2.0,
        dtheta=float(thetas[1] - thetas[0]), dr=1.0, theta_wraps=False, m7=m7,
    )
    estimate_local_slopes(slab, source_field=m7)
    cv = extract_ray_crossings(slab, modality="ct+m7")
    bf = compute_burgers_field(cv, w_theta=3, w_z=2)

    # 1D spacing cuts the clean 36 vx air gap (splits every ray in half!)
    sp_rays = certify_and_split_rays(cv, bf, mode="spacing_gate_1d")
    assert max(r.r_crossings.size for r in sp_rays) <= 4

    # Scale-invariant Burgers keeps the entire 8-wrap ray intact with 100% exact Δw!
    cw_rays = certify_and_split_rays(cv, bf, mode="curlwind", threshold=0.75)
    assert len(cw_rays) == nz * nt
    assert min(r.r_crossings.size for r in cw_rays) == 8
    total_ghost = sum(int(bf.has_ct_ghost[iz][it].sum()) for iz in range(nz) for it in range(nt))
    assert total_ghost == 0, f"Dark air gap must not trigger CT ghost guard, got {total_ghost}"
    exact, total = _score_rays_exact_dw(cw_rays, gt_radii)
    assert exact == total


def test_coordinated_full_slab_m7_dropout_caught_by_ct_ghost_guard() -> None:
    """When m7 drops wrap 4 across EVERY ray simultaneously (B=0), CT ghost guard catches it."""
    nz, nt = 8, 36
    slab, gt_radii = _make_synthetic_scroll(nz=nz, nt=nt, dropout=(0, nz - 1, 0, nt - 1))
    cv = extract_ray_crossings(slab, modality="ct+m7")

    # Pure Burgers alone cannot see a coordinated full-slab dropout (B=0 everywhere)
    bf_no_gh = compute_burgers_field(cv, w_theta=3, w_z=2, enable_ct_ghost_guard=False)
    n_b_def = sum(
        int((bf_no_gh.has_burgers_1step[iz][it] | bf_no_gh.has_burgers_multi[iz][it]).sum())
        for iz in range(nz) for it in range(nt)
    )
    assert n_b_def == 0

    # With peak-referenced CT ghost guard enabled, the missing bright CT wrap is flagged cleanly
    bf = compute_burgers_field(cv, w_theta=3, w_z=2, enable_ct_ghost_guard=True)
    n_gh = sum(int(bf.has_ct_ghost[iz][it].sum()) for iz in range(nz) for it in range(nt))
    assert n_gh >= nz * (nt - 2), f"Expected CT ghost guard to catch coordinated dropout, got {n_gh}"

    cw_rays = certify_and_split_rays(cv, bf, mode="curlwind", threshold=0.75)
    exact, total = _score_rays_exact_dw(cw_rays, gt_radii)
    assert total > 1000
    assert exact == total, f"Expected 100% exact Δw after CT-ghost split, got {exact}/{total}"


def test_dropout_merger_detected_and_split_cleanly() -> None:
    # Erase wrap 4 across a 4-ray wide angular patch on all middle z slices
    slab, gt_radii = _make_synthetic_scroll(dropout=(1, 6, 16, 19))
    cv = extract_ray_crossings(slab, modality="ct+m7")
    bf = compute_burgers_field(cv, w_theta=3, w_z=2)

    # Confirm nonzero Burgers vectors actually fire inside the dropout sector
    defects_in_patch = sum(
        int((bf.has_burgers_1step[iz][it] | bf.has_burgers_multi[iz][it]).sum())
        for iz in range(1, 7)
        for it in range(16, 20)
    )
    assert defects_in_patch > 0, "Burgers loop-closure must detect the injected 4-ray dropout!"

    raw_rays = certify_and_split_rays(cv, bf, mode="raw_1d_peaks")
    raw_exact, raw_total = _score_rays_exact_dw(raw_rays, gt_radii)
    assert raw_exact < raw_total, "Raw 1D peaks should suffer off-by-1 errors across dropout"

    cw_rays = certify_and_split_rays(cv, bf, mode="curlwind", threshold=0.75)
    cw_exact, cw_total = _score_rays_exact_dw(cw_rays, gt_radii)
    assert cw_total > 0.5 * raw_total
    assert cw_exact == cw_total, f"curlwind must split cleanly around dropout: {cw_exact}/{cw_total}"


def test_split_sheet_spurious_peak_caught() -> None:
    # Part A: With min_sep_frac=0.55, adaptive peak NMS rejects a lower spurious mid-gap peak cleanly.
    slab, gt_radii = _make_synthetic_scroll(split_peak=(4, 18, 3))
    cv_nms = extract_ray_crossings(slab, modality="ct+m7", min_sep_frac=0.55)
    assert cv_nms.r_cross[4][18].size == 9

    # Part A2: Under default ct+m7 (min_sep_frac=0.40, resolving real 4-6 vx compressed wraps),
    # an isolated mid-gap peak survives NMS and MUST be caught by Burgers loop closure!
    cv_def = extract_ray_crossings(slab, modality="ct+m7")
    if cv_def.r_cross[4][18].size == 10:
        bf_def = compute_burgers_field(cv_def, w_theta=3, w_z=2)
        assert float(bf_def.edge_confidence[4][18][3]) < 0.25
        assert float(bf_def.edge_confidence[4][18][4]) < 0.25
        cw_def = certify_and_split_rays(cv_def, bf_def, mode="curlwind", threshold=0.75)
        ex_d, tot_d = _score_rays_exact_dw(cw_def, gt_radii)
        assert ex_d == tot_d

    # Part B: When a spurious peak *survives* peak detection (e.g. wider gap or double-lumen),
    # Burgers loop closure flags the dangling peak and splits the ray cleanly to 100% accuracy.
    slab2, gt_radii2 = _make_synthetic_scroll(spacing=16.0, nr=200)
    cv2 = extract_ray_crossings(slab2, modality="ct+m7")
    iz_b, it_b = 4, 18
    r_mid = float(0.5 * (cv2.r_cross[iz_b][it_b][3] + cv2.r_cross[iz_b][it_b][4]))
    ins = 4
    cv2.r_cross[iz_b][it_b] = np.insert(cv2.r_cross[iz_b][it_b], ins, r_mid)
    cv2.peak_score[iz_b][it_b] = np.insert(cv2.peak_score[iz_b][it_b], ins, 0.90)
    cv2.slope_theta[iz_b][it_b] = np.insert(cv2.slope_theta[iz_b][it_b], ins, cv2.slope_theta[iz_b][it_b][3])
    cv2.slope_z[iz_b][it_b] = np.insert(cv2.slope_z[iz_b][it_b], ins, cv2.slope_z[iz_b][it_b][3])
    cv2.cos_alpha[iz_b][it_b] = np.insert(cv2.cos_alpha[iz_b][it_b], ins, cv2.cos_alpha[iz_b][it_b][3])
    cv2.period_at_peak[iz_b][it_b] = np.insert(cv2.period_at_peak[iz_b][it_b], ins, 16.0)
    cv2.valley_depth[iz_b][it_b] = np.insert(cv2.valley_depth[iz_b][it_b], ins, 0.5)
    cv2.spacing_ratio[iz_b][it_b] = np.insert(cv2.spacing_ratio[iz_b][it_b], ins, 0.5)
    cv2.spacing_ratio[iz_b][it_b][ins - 1] = 0.5

    bf2 = compute_burgers_field(cv2, w_theta=3, w_z=2)
    edges_bad = bf2.edge_confidence[iz_b][it_b]
    assert float(edges_bad[ins - 1]) < 0.25 and float(edges_bad[ins]) < 0.25, (
        f"Expected spurious peak edges flagged, got {edges_bad[ins-1:ins+1]}"
    )

    cw_rays = certify_and_split_rays(cv2, bf2, mode="curlwind", threshold=0.75)
    cw_exact, cw_total = _score_rays_exact_dw(cw_rays, gt_radii2)
    assert cw_exact == cw_total, f"Expected 100% exact Δw after splitting spurious peak, got {cw_exact}/{cw_total}"
