# demo_spatial_shape.py
# 3D visualization of polynomial-curvature continuum-robot shape estimation.
# The in-plane backbone is rendered in the base frame using the estimated
# bending-plane angle.

import numpy as np
import math, json, argparse
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d import Axes3D           # noqa: F401
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.optimize import least_squares
from scipy.integrate import solve_ivp

VERSION = "demo_spatial_shape"

# ──────────────────────── Publication style ──────────────────────────────────

def _apply_pub_style():
    """Apply IEEE Transactions on Robotics publication-quality rcParams."""
    plt.rcParams.update({
        # Font — Times New Roman (falls back to Times, then DejaVu Serif)
        'font.family':          'serif',
        'font.serif':           ['Times New Roman', 'Times', 'DejaVu Serif'],
        'font.size':            8,
        'axes.titlesize':       8,
        'axes.labelsize':       8,
        'xtick.labelsize':      7,
        'ytick.labelsize':      7,
        'legend.fontsize':      7,
        'legend.title_fontsize':7,
        # Line geometry
        'lines.linewidth':      1.2,
        'axes.linewidth':       0.6,
        'xtick.major.width':    0.6,
        'ytick.major.width':    0.6,
        'xtick.major.size':     2.5,
        'ytick.major.size':     2.5,
        'patch.linewidth':      0.5,
        # Grid
        'grid.linewidth':       0.4,
        'grid.alpha':           0.35,
        'grid.color':           '#b0b0b0',
        # Resolution
        'figure.dpi':           150,
        'savefig.dpi':          300,
        'savefig.bbox':         'tight',
        'savefig.pad_inches':   0.02,
    })

# Wong (2011) colorblind-friendly palette + extras
_COLORS = {
    'gt':    '#000000',   # black          — ground truth
    'pck0':  '#D55E00',   # vermillion     — PCK0
    'pck1':  '#0072B2',   # sky-blue       — PCK1
    'pck2':  '#009E73',   # bluish-green   — PCK2
    'force': '#CC79A7',   # reddish-purple — force arrow
    'arc':   '#E69F00',   # orange         — delta arc
    'plane': '#56B4E9',   # light-blue     — bending plane fill
    'tip':   '#333333',   # dark-grey      — tip / origin markers
}

# Per-model line styles: distinguishable in greyscale print
_LS = {'pck0': '-', 'pck1': '--', 'pck2': '-.'}

# ──────────────────────────── Utilities ──────────────────────────────────────

def Rz(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[ c, -s, 0.0],
                     [ s,  c, 0.0],
                     [0.0, 0.0, 1.0]], dtype=float)

def delta_from_tensions(q):
    q = np.asarray(q, float).ravel()
    return -math.atan2(q[1] - q[3], q[0] - q[2])

def tendon_offsets_Rp(Rp):
    phi = np.array([0.0, 0.5*np.pi, np.pi, 1.5*np.pi])
    return np.stack([Rp*np.cos(phi), Rp*np.sin(phi), np.zeros_like(phi)], axis=1)

def tip_moment_from_tensions(q, Rp):
    r = tendon_offsets_Rp(Rp)
    ez = np.array([0, 0, 1.0])
    M = np.zeros(3)
    for i in range(4):
        M += np.cross(r[i], q[i]*ez)
    return M

# ──────────────────────── In-plane → 3D transform ────────────────────────────

def inplane_to_3d(x_inplane, z_inplane, delta):
    """
    Map 2D bending-frame coordinates (x_inplane, z_inplane) to the 3D base frame.

    In the bending frame (Frame 1) the curve lives in the xz-plane, so every
    point is  p_1 = [x_inplane, 0, z_inplane]^T.
    The rotation from Frame 1 to base is  R = Rz(-delta), giving
        p_B = Rz(-delta) @ p_1

    Returns xB, yB, zB arrays (base frame, metres).
    """
    x_inplane = np.asarray(x_inplane, dtype=float)
    z_inplane = np.asarray(z_inplane, dtype=float)
    R = Rz(-delta)
    pts1 = np.column_stack([x_inplane, np.zeros_like(x_inplane), z_inplane])  # Nx3
    ptsB = (R @ pts1.T).T                                                      # Nx3
    return ptsB[:, 0], ptsB[:, 1], ptsB[:, 2]

# ──────────────────────── Planar elastica (GT) ───────────────────────────────

def integrate_planar_elastica(L, EI, Fx, Fz=0.0, kappa0=0.0, N=1500):
    s  = np.linspace(0.0, L, N)
    ds = s[1] - s[0]
    theta = np.zeros(N); kappa = np.zeros(N)
    x     = np.zeros(N); z     = np.zeros(N)
    theta[0] = kappa[0] = x[0] = z[0] = 0.0

    def deriv(y):
        th, kap, _, _ = y
        tx = math.sin(th); tz = math.cos(th)
        return np.array([kap, (tx*Fz - tz*Fx)/EI, tx, tz], dtype=float)

    y = np.array([theta[0], kappa[0], x[0], z[0]], dtype=float)
    for i in range(N-1):
        k1 = deriv(y); k2 = deriv(y + 0.5*ds*k1)
        k3 = deriv(y + 0.5*ds*k2); k4 = deriv(y + ds*k3)
        y += (ds/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        theta[i+1], kappa[i+1], x[i+1], z[i+1] = y

    return {"s": s, "theta": theta, "kappa": kappa, "x": x, "z": z}

def shoot_kappa0_for_target_tip_kappa(L, EI, Fx, Fz, kappaL_target,
                                      N=1500, max_iter=60, tol=1e-10):
    def res(k0):
        sol = integrate_planar_elastica(L, EI, Fx, Fz, kappa0=k0, N=N)
        return sol["kappa"][-1] - kappaL_target, sol

    guess = float(kappaL_target)
    k0_a = 0.7*guess if guess != 0 else 0.0
    k0_b = 1.3*guess if guess != 0 else 1e-6

    fa, sola = res(k0_a); fb, solb = res(k0_b)
    if abs(fa) < tol: return k0_a, sola
    if abs(fb) < tol: return k0_b, solb

    # Step-size limit: prevents secant iterate from escaping to ±inf
    k_scale    = max(abs(guess), 1e-4)
    step_limit = 50.0 * k_scale

    k_prev, f_prev = k0_a, fa
    k_curr, f_curr, sol_curr = k0_b, fb, solb
    for _ in range(max_iter):
        denom = f_curr - f_prev
        if abs(denom) < 1e-14:
            denom = 1e-14
        # Raw secant step, clamped to [-step_limit, +step_limit]
        raw_step = f_curr * (k_curr - k_prev) / denom
        if not math.isfinite(raw_step):
            raw_step = step_limit
        raw_step = max(-step_limit, min(step_limit, raw_step))
        k_next = k_curr - raw_step
        f_next, sol_next = res(k_next)
        if abs(f_next) < tol: return k_next, sol_next
        k_prev, f_prev = k_curr, f_curr
        k_curr, f_curr, sol_curr = k_next, f_next, sol_next
    return k_curr, sol_curr

def gt_inplane_shape(L, E, r_backbone, Rp, tensions, Fx, Fz,
                     lock_delta=False, delta_user=-math.pi/4, N=1500):
    I  = math.pi * r_backbone**4 / 4.0
    EI = E * I
    M_tip = tip_moment_from_tensions(tensions, Rp)
    M_mag = float(np.linalg.norm(M_tip[:2]))
    delta = delta_user if lock_delta else delta_from_tensions(tensions)
    kappaL_target = M_mag / EI
    k0, sol = shoot_kappa0_for_target_tip_kappa(L, EI, Fx, Fz, kappaL_target, N=N)
    return sol["x"], sol["z"], delta, sol

# ──────────────────────── PCK integration ────────────────────────────────────

def kappa_poly(S, s, order):
    s = float(s)
    if order == 0: return S[0]
    if order == 1: return S[0] + S[1]*s
    if order == 2: return S[0] + S[1]*s + S[2]*(s**2)
    raise ValueError("order must be 0, 1, or 2")

def integrate_shape_pck(S, order, L, s_eval=None,
                        rtol=1e-10, atol=1e-12, method="DOP853"):
    def f(s, y):
        return [L*math.sin(y[2]), L*math.cos(y[2]), kappa_poly(S, s, order)]
    if s_eval is None:
        s_eval = np.linspace(0.0, 1.0, 600)
    sol = solve_ivp(f, (0.0, 1.0), [0.0, 0.0, 0.0], method=method,
                    t_eval=s_eval, rtol=rtol, atol=atol,
                    dense_output=False, max_step=1e-2)
    if not sol.success:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")
    return sol.t, sol.y[0], sol.y[1], sol.y[2]

def tip_from_S(S, order, L):
    _, x, z, th = integrate_shape_pck(S, order, L, s_eval=np.array([0.0, 1.0]))
    return x[-1], z[-1], th[-1]

def reconstruct_curve(S, order, L, Nsamp=300):
    s_eval = np.linspace(0.0, 1.0, Nsamp)
    _, x, z, th = integrate_shape_pck(S, order, L, s_eval=s_eval)
    return x, z, th, s_eval

def residual_tip(S, order, xz_obs, th_obs, L, wp, wR):
    x_tip, z_tip, th_end = tip_from_S(S, order, L)
    dp  = np.array([x_tip, z_tip]) - np.asarray(xz_obs).reshape(2,)
    dth = th_end - th_obs
    return np.hstack([wp * dp, wR * dth])

def estimate_pck(order, S0, xz_obs, th_obs, L, wp, wR):
    rfun = lambda S: residual_tip(S, order, xz_obs, th_obs, L, wp, wR)
    res  = least_squares(rfun, np.asarray(S0, float), method='lm',
                         xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=800)
    return res.x

# ──────────────────────── 3D drawing helpers ─────────────────────────────────

def _draw_force_arrow_3d(ax, tip_3d_mm, Fx_inplane, Fz_inplane,
                         delta, L_mm, arrow_scale,
                         color=None):
    """Quiver arrow for applied force (bending frame → base frame, in mm)."""
    if color is None:
        color = _COLORS['force']
    nrm = math.hypot(Fx_inplane, Fz_inplane)
    if nrm < 1e-12:
        return
    F1    = np.array([Fx_inplane, 0.0, Fz_inplane])
    F_B   = Rz(-delta) @ F1
    length = arrow_scale * L_mm * nrm
    F_hat  = F_B / nrm
    ox, oy, oz = tip_3d_mm
    ax.quiver(ox, oy, oz,
              F_hat[0]*length, F_hat[1]*length, F_hat[2]*length,
              color=color, arrow_length_ratio=0.28, linewidth=1.4, zorder=8)

def _draw_delta_indicator_3d(ax, delta, radius_mm, z_base_mm=0.0,
                              color_arc=None, fontsize=7):
    """
    Visualise the bending-plane orientation angle δ in the XY base plane
    (coordinates already in mm).

    Draws:
      • short +X reference tick with 'X' label
      • arc from +X axis to the bending direction
      • dashed radial line along the bending direction
      • text label '$\\delta$=…°' at arc midpoint
    """
    if color_arc is None:
        color_arc = _COLORS['arc']

    bend_angle = -delta   # angle of bending direction from +X in base XY

    # Reference +X tick
    ax.plot([0, radius_mm*1.05], [0, 0], [z_base_mm, z_base_mm],
            color='#888888', lw=0.7, ls='-', alpha=0.7)
    ax.text(radius_mm*1.12, 0, z_base_mm, '$X$', fontsize=fontsize-1,
            color='#888888', ha='left', va='center')

    # Arc
    t_arc = np.linspace(0, bend_angle, 80)
    ax.plot(radius_mm*np.cos(t_arc), radius_mm*np.sin(t_arc),
            np.full_like(t_arc, z_base_mm),
            color=color_arc, lw=1.0, zorder=5)

    # Dashed radial line
    bx = radius_mm * 1.22 * math.cos(bend_angle)
    by = radius_mm * 1.22 * math.sin(bend_angle)
    ax.plot([0, bx], [0, by], [z_base_mm, z_base_mm],
            color=color_arc, ls='--', lw=0.8, zorder=4)

    # Label at arc midpoint
    mid = bend_angle / 2.0
    lx  = radius_mm * 1.50 * math.cos(mid)
    ly  = radius_mm * 1.50 * math.sin(mid)
    ax.text(lx, ly, z_base_mm,
            f'$\\delta$={math.degrees(delta):.1f}$^\\circ$',
            fontsize=fontsize, color=color_arc,
            ha='center', va='center', zorder=6)

def _draw_bending_plane_3d(ax, delta, L_mm, alpha=0.08, color=None):
    """Semi-transparent polygon highlighting the bending plane (coords in mm)."""
    if color is None:
        color = _COLORS['plane']
    R    = Rz(-delta)
    u    = R @ np.array([1.0, 0.0, 0.0])   # bending direction (base)
    v    = np.array([0.0, 0.0, 1.0])        # axial direction

    pad  = 0.08 * L_mm
    corners = [
        -pad * u,
         1.15*L_mm * u,
         1.15*L_mm * u + 1.05*L_mm * v,
        -pad * u        + 1.05*L_mm * v,
    ]
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    zs = [p[2] for p in corners]
    verts = [list(zip(xs, ys, zs))]
    poly = Poly3DCollection(verts, alpha=alpha,
                            facecolor=color, edgecolor='#4a90d9',
                            linewidth=0.4)
    ax.add_collection3d(poly)

# ──────────────────────── Per-subplot 3D plotter ─────────────────────────────

def _plot_one_cell_3d(ax, L, E, r, Rp, q, Fx, Fz,
                      NTRIALS, sig_x, sig_z, sig_th, wp, wR,
                      lock_delta, delta_user, arrow_scale,
                      style_pck_lw, gt_markers, gt_construction,
                      fs_label, fs_tick,
                      show_bending_plane, show_delta_arc, delta_arc_frac,
                      elev, azim,
                      r_idx=0, c_idx=0,
                      title_prefix="Config.", fs_title=11.0,
                      shared_lims=None,
                      auto_view=False):

    # ── Ground-truth in-plane shape ──────────────────────────────────────────
    x_gt, z_gt, delta, sol = gt_inplane_shape(
        L, E, r, Rp, q, Fx, Fz, lock_delta, delta_user)
    th_tip   = sol["theta"][-1]
    x_tip_gt = x_gt[-1]
    z_tip_gt = z_gt[-1]

    # ── PCK estimation from noisy tip measurements ────────────────────────────
    S0s, S1s, S2s = [], [], []
    for _ in range(NTRIALS):
        xm  = x_tip_gt + sig_x  * np.random.randn()
        zm  = z_tip_gt + sig_z  * np.random.randn()
        thm = th_tip   + sig_th * np.random.randn()
        S0s.append(estimate_pck(0, [0.0],           [xm, zm], thm, L, wp, wR))
        S1s.append(estimate_pck(1, [0.0, 0.0],      [xm, zm], thm, L, wp, wR))
        S2s.append(estimate_pck(2, [0.0, 0.0, 0.0], [xm, zm], thm, L, wp, wR))
    S0m = np.mean(np.vstack(S0s), axis=0)
    S1m = np.mean(np.vstack(S1s), axis=0)
    S2m = np.mean(np.vstack(S2s), axis=0)

    # ── Reconstruct curves (in-plane, then to 3D) ────────────────────────────
    x0_2d, z0_2d, _, _ = reconstruct_curve(S0m, 0, L)
    x1_2d, z1_2d, _, _ = reconstruct_curve(S1m, 1, L)
    x2_2d, z2_2d, _, _ = reconstruct_curve(S2m, 2, L)

    xBgt, yBgt, zBgt = inplane_to_3d(x_gt,   z_gt,   delta)
    xB0,  yB0,  zB0  = inplane_to_3d(x0_2d,  z0_2d,  delta)
    xB1,  yB1,  zB1  = inplane_to_3d(x1_2d,  z1_2d,  delta)
    xB2,  yB2,  zB2  = inplane_to_3d(x2_2d,  z2_2d,  delta)

    # ── Convert m → mm for all display coordinates ───────────────────────────
    mm = 1000.0
    xBgt, yBgt, zBgt = xBgt*mm, yBgt*mm, zBgt*mm
    xB0,  yB0,  zB0  = xB0*mm,  yB0*mm,  zB0*mm
    xB1,  yB1,  zB1  = xB1*mm,  yB1*mm,  zB1*mm
    xB2,  yB2,  zB2  = xB2*mm,  yB2*mm,  zB2*mm
    L_mm = L * mm

    # ── Transparent pane backgrounds + subtle grid ───────────────────────────
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor((0.75, 0.75, 0.75, 0.45))
    ax.grid(True, linewidth=0.35, alpha=0.35)

    # ── Bending-plane highlight ───────────────────────────────────────────────
    if show_bending_plane:
        _draw_bending_plane_3d(ax, delta, L_mm)

    # ── Delta indicator ───────────────────────────────────────────────────────
    if show_delta_arc:
        arc_radius_mm = delta_arc_frac * L_mm
        _draw_delta_indicator_3d(ax, delta, arc_radius_mm, z_base_mm=0.0,
                                 fontsize=fs_tick)

    # ── PCK curves ───────────────────────────────────────────────────────────
    lw = style_pck_lw
    ax.plot(xB0, yB0, zB0, color=_COLORS['pck0'], ls=_LS['pck0'],
            lw=lw, label='PCK0', zorder=4)
    ax.plot(xB1, yB1, zB1, color=_COLORS['pck1'], ls=_LS['pck1'],
            lw=lw, label='PCK1', zorder=4)
    ax.plot(xB2, yB2, zB2, color=_COLORS['pck2'], ls=_LS['pck2'],
            lw=lw, label='PCK2', zorder=4)

    # ── GT shape ─────────────────────────────────────────────────────────────
    if gt_markers > 0:
        N_gt  = len(xBgt)
        idx   = np.unique(np.linspace(0, N_gt-1, gt_markers, dtype=int))
        xBm   = xBgt[idx]; yBm = yBgt[idx]; zBm = zBgt[idx]
        if gt_construction and len(idx) > 1:
            ax.plot(xBm, yBm, zBm,
                    color=_COLORS['gt'], ls='--', lw=0.9, alpha=0.7,
                    label='GT', zorder=3)
        ax.scatter(xBm, yBm, zBm,
                   c=_COLORS['tip'], s=10, depthshade=True,
                   label='GT markers', zorder=5)
    else:
        ax.plot(xBgt, yBgt, zBgt,
                color=_COLORS['gt'], ls='-', lw=1.8, label='GT', zorder=3)

    # ── Tip marker ───────────────────────────────────────────────────────────
    tip3d = np.array([xBgt[-1], yBgt[-1], zBgt[-1]])
    ax.scatter(*tip3d, c=_COLORS['tip'], s=28, zorder=7, depthshade=False)

    # ── Force arrow (in 3D, mm) ───────────────────────────────────────────────
    _draw_force_arrow_3d(ax, tip3d, Fx, Fz, delta, L_mm, arrow_scale)

    # ── Base-frame origin marker ─────────────────────────────────────────────
    ax.scatter(0, 0, 0, c=_COLORS['tip'], s=22, marker='^',
               zorder=7, depthshade=False)

    # ── Axis limits (convert shared m limits → mm, or compute per-cell) ───────
    if shared_lims is not None:
        xlim = (shared_lims[0][0]*mm, shared_lims[0][1]*mm)
        ylim = (shared_lims[1][0]*mm, shared_lims[1][1]*mm)
        zlim = (shared_lims[2][0]*mm, shared_lims[2][1]*mm)
    else:
        all_x = np.concatenate([[0.0], xBgt, xB0, xB1, xB2])
        all_y = np.concatenate([[0.0], yBgt, yB0, yB1, yB2])
        all_z = np.concatenate([[0.0], zBgt, zB0, zB1, zB2])
        span = max(all_x.max()-all_x.min(), all_y.max()-all_y.min(),
                   all_z.max()-all_z.min(), 1e-4)
        pad  = 0.15 * span
        half = 0.5 * span + pad
        xc = 0.5*(all_x.min()+all_x.max())
        yc = 0.5*(all_y.min()+all_y.max())
        zc = 0.5*(all_z.min()+all_z.max())
        xlim = (xc-half, xc+half)
        ylim = (yc-half, yc+half)
        zlim = (max(0.0, zc-half), zc+half)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_zlim(*zlim)
    try:
        ax.set_box_aspect([1, 1, 1])
    except AttributeError:
        pass

    # ── Tick formatter: show integer mm values ────────────────────────────────
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.zaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))

    # ── View / labels / title ─────────────────────────────────────────────────
    if auto_view:
        view_azim = -math.degrees(delta)
    else:
        view_azim = azim
    ax.view_init(elev=elev, azim=view_azim)

    ax.set_xlabel('$X$ (mm)', fontsize=fs_label, labelpad=1)
    ax.set_ylabel('$Y$ (mm)', fontsize=fs_label, labelpad=1)
    ax.set_zlabel('$Z$ (mm)', fontsize=fs_label, labelpad=1)
    ax.tick_params(axis='both', labelsize=fs_tick, pad=1)

    delta_deg = math.degrees(delta)
    ax.set_title(
        f'$F_x$={Fx:.1f} N,  $F_z$={Fz:.1f} N\n'
        f'$\\delta$={delta_deg:.1f}$^\\circ$',
        fontsize=fs_title, pad=3)

# ──────────────────────── Force-grid helpers ─────────────────────────────────

def _force_grid_levels(Fx_levels, Fz_levels):
    Fx_levels = [float(v) for v in Fx_levels]
    Fz_levels = [float(v) for v in Fz_levels]
    return [[(Fx_col, Fz_row) for Fx_col in Fx_levels]
            for Fz_row in Fz_levels]

def _force_grid_compass3(Fx_mag, Fz_mag):
    Fx = float(Fx_mag); Fz = float(Fz_mag)
    return [[(Fx_col, Fz_row)
             for Fx_col in [-Fx, 0.0, +Fx]]
            for Fz_row in [+Fz, 0.0, -Fz]]

# ──────────────────────── Shared 3D limits (analogous to 6D _compute_limits_for_grid) ──

def _compute_global_limits_3d(L, E, r, Rp, q, grid,
                               lock_delta, delta_user, pad_frac=0.15):
    """
    Pre-compute a single cubic bounding box that covers GT shapes for every
    (Fx, Fz) cell in the grid.  Passing this to every subplot guarantees that
    all panels share the same axis ranges, so the bending plane looks identical
    across all cells (same delta → same plane orientation).
    """
    all_x, all_y, all_z = [0.0], [0.0], [0.0]
    for row in grid:
        for Fx, Fz in row:
            x_gt, z_gt, delta, _ = gt_inplane_shape(
                L, E, r, Rp, q, Fx, Fz, lock_delta, delta_user)
            xB, yB, zB = inplane_to_3d(x_gt, z_gt, delta)
            all_x.extend(xB.tolist())
            all_y.extend(yB.tolist())
            all_z.extend(zB.tolist())
    all_x = np.array(all_x); all_y = np.array(all_y); all_z = np.array(all_z)
    span = max(all_x.max() - all_x.min(),
               all_y.max() - all_y.min(),
               all_z.max() - all_z.min(),
               1e-4)
    pad  = pad_frac * span
    half = 0.5 * span + pad
    xc = 0.5 * (all_x.min() + all_x.max())
    yc = 0.5 * (all_y.min() + all_y.max())
    zc = 0.5 * (all_z.min() + all_z.max())
    xlim = (xc - half, xc + half)
    ylim = (yc - half, yc + half)
    zlim = (max(0.0, zc - half), zc + half)
    return xlim, ylim, zlim

# ──────────────────────── Figure driver ──────────────────────────────────────

def _plot_one_figure_3d(L, E, r, Rp, q, grid,
                        NTRIALS, sig_x, sig_z, sig_th, wp, wR,
                        lock_delta, delta_user, arrow_scale,
                        style_pck_lw, gt_markers, gt_construction,
                        title_prefix, fs_title, fs_label, fs_tick,
                        suptitle_on,
                        show_bending_plane, show_delta_arc, delta_arc_frac,
                        elev, azim,
                        cell_size, case_idx=1, auto_view=False):
    _apply_pub_style()

    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0

    # Pre-compute shared limits so every subplot has the same axis ranges,
    # which keeps the bending-plane orientation visually consistent.
    shared_lims = _compute_global_limits_3d(
        L, E, r, Rp, q, grid, lock_delta, delta_user)

    fig = plt.figure(figsize=(cell_size*cols, cell_size*rows),
                     constrained_layout=True)

    if suptitle_on:
        delta_deg = math.degrees(
            delta_user if lock_delta else delta_from_tensions(q))
        fig.suptitle(
            rf"$\tau$=[{q[0]:.1f}, {q[1]:.1f}, {q[2]:.1f}, {q[3]:.1f}] N"
            rf"  —  $\delta$={delta_deg:.1f}$^\circ$",
            fontsize=fs_title + 1, fontweight='bold')

    for r_idx in range(rows):
        for c_idx in range(cols):
            Fx, Fz = grid[r_idx][c_idx]
            ax = fig.add_subplot(rows, cols,
                                 r_idx*cols + c_idx + 1,
                                 projection='3d')
            _plot_one_cell_3d(
                ax, L, E, r, Rp, q, Fx, Fz,
                NTRIALS, sig_x, sig_z, sig_th, wp, wR,
                lock_delta, delta_user, arrow_scale,
                style_pck_lw, gt_markers, gt_construction,
                fs_label, fs_tick,
                show_bending_plane, show_delta_arc, delta_arc_frac,
                elev, azim,
                r_idx=r_idx, c_idx=c_idx,
                title_prefix=title_prefix, fs_title=fs_title,
                shared_lims=shared_lims,
                auto_view=auto_view)

    # ── Figure-level legend (placed outside axes, top-right corner) ───────────
    ax0 = fig.get_axes()[0]
    handles, labels = ax0.get_legend_handles_labels()
    if handles:
        # Deduplicate while preserving order
        seen = {}
        for h, l in zip(handles, labels):
            if l not in seen:
                seen[l] = h
        fig.legend(
            seen.values(), seen.keys(),
            loc='upper right',
            bbox_to_anchor=(1.0, 1.0),
            fontsize=fs_tick,
            frameon=True,
            framealpha=0.9,
            edgecolor='#cccccc',
            borderpad=0.6,
            handlelength=2.2,
            ncol=1,
        )

# ──────────────────────── Public API ─────────────────────────────────────────

def plot_force_grids_3d(L, E, r, Rp, tension_cases,
                        grid_mode="compass3",
                        Fgrid_pairs=None,
                        Fx_levels=None, Fz_levels=None,
                        NTRIALS=1, sig_x=0.01, sig_z=0.01, sig_th=0.01,
                        wp=None, wR=None,
                        lock_delta=False, delta_user=math.pi/4,
                        arrow_scale=0.08,
                        style_pck_lw=2.0,
                        gt_markers=10, gt_construction=True,
                        title_prefix="Config.",
                        fs_title=8.0, fs_label=8.0, fs_tick=7.0,
                        suptitle_on=False,
                        show_bending_plane=True,
                        show_delta_arc=True,
                        delta_arc_frac=0.30,
                        elev=20, azim=-50,
                        cell_size=5.0,
                        auto_view=False,
                        save_fig=None):
    if wR is None:
        wR = 1.0 / L

    for case_idx, q in enumerate(tension_cases, start=1):
        q = np.asarray(q, float)
        if grid_mode == "compass3":
            if not Fgrid_pairs:
                raise ValueError("compass3 mode needs Fgrid_pairs.")
            for (Fx_mag, Fz_mag) in Fgrid_pairs:
                grid = _force_grid_compass3(Fx_mag, Fz_mag)
                _plot_one_figure_3d(
                    L, E, r, Rp, q, grid,
                    NTRIALS, sig_x, sig_z, sig_th, wp, wR,
                    lock_delta, delta_user, arrow_scale,
                    style_pck_lw, gt_markers, gt_construction,
                    title_prefix, fs_title, fs_label, fs_tick,
                    suptitle_on,
                    show_bending_plane, show_delta_arc, delta_arc_frac,
                    elev, azim, cell_size, case_idx=case_idx,
                    auto_view=auto_view)
        elif grid_mode == "levels":
            if Fx_levels is None or Fz_levels is None:
                raise ValueError("levels mode needs Fx_levels and Fz_levels.")
            grid = _force_grid_levels(Fx_levels, Fz_levels)
            _plot_one_figure_3d(
                L, E, r, Rp, q, grid,
                NTRIALS, sig_x, sig_z, sig_th, wp, wR,
                lock_delta, delta_user, arrow_scale,
                style_pck_lw, gt_markers, gt_construction,
                title_prefix, fs_title, fs_label, fs_tick,
                suptitle_on,
                show_bending_plane, show_delta_arc, delta_arc_frac,
                elev, azim, cell_size, case_idx=case_idx,
                auto_view=auto_view)
        else:
            raise ValueError("grid-mode must be 'compass3' or 'levels'.")

    if save_fig:
        path = Path(save_fig)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig_nums = plt.get_fignums()
        for idx, num in enumerate(fig_nums, start=1):
            fig = plt.figure(num)
            out = path
            if len(fig_nums) > 1:
                out = path.with_name(f"{path.stem}_{idx}{path.suffix}")
            fig.savefig(out)
            print(f"[Figure] -> {out}")

    plt.show()

# ──────────────────────── CLI ────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description=f"Spatial PCK shape-estimation simulation demo. [{VERSION}]")

    # ── Robot params ──────────────────────────────────────────────────────────
    ap.add_argument("--L",        type=float, default=0.10)
    ap.add_argument("--E",        type=float, default=60e9)
    ap.add_argument("--r",        type=float, default=0.0005)
    ap.add_argument("--Rp",       type=float, default=0.008)
    ap.add_argument("--tensions", type=str,   default="[[2,0,0,2],[4,0,0,4]]")

    # ── Force grid ────────────────────────────────────────────────────────────
    ap.add_argument("--grid-mode", type=str, default="compass3",
                    choices=["compass3", "levels"])
    ap.add_argument("--Fgrid",    type=str, default="[[1.0,1.0]]",
                    help='JSON list of [Fx_mag, Fz_mag] pairs, e.g. "[[1.0,1.0]]"')
    ap.add_argument("--Fx_levels", type=str, default=None)
    ap.add_argument("--Fz_levels", type=str, default=None)

    # ── Estimation noise ──────────────────────────────────────────────────────
    ap.add_argument("--NTRIALS", type=int,   default=5)
    ap.add_argument("--sig_x",  type=float, default=0.0005)
    ap.add_argument("--sig_z",  type=float, default=0.0005)
    ap.add_argument("--sig_th", type=float, default=0.005)
    ap.add_argument("--wp",     type=float, default=2000)
    ap.add_argument("--wR",     type=float, default=None)
    ap.add_argument("--seed",   type=int,   default=None)

    # ── Bending-plane / delta ─────────────────────────────────────────────────
    ap.add_argument("--lock-delta",  action="store_true")
    ap.add_argument("--delta",       type=float, default=math.pi/4,
                    help="Fixed delta (rad) when --lock-delta is set.")
    ap.add_argument("--no-bending-plane", action="store_true",
                    help="Suppress the semi-transparent bending-plane highlight.")
    ap.add_argument("--no-delta-arc", action="store_true",
                    help="Suppress the delta arc/label in the XY plane.")
    ap.add_argument("--delta-arc-frac", type=float, default=0.30,
                    help="Arc radius as a fraction of L (default 0.30).")

    # ── Visuals ───────────────────────────────────────────────────────────────
    ap.add_argument("--arrow-scale",  type=float, default=0.08)
    ap.add_argument("--pck-lw",       type=float, default=2.0)
    ap.add_argument("--gt-markers",   type=int,   default=10)
    ap.add_argument("--gt-construction", action="store_true")
    ap.add_argument("--elev",         type=float, default=25.0,
                    help="3D view elevation angle (degrees, default 25).")
    ap.add_argument("--azim",         type=float, default=45.0,
                    help="3D view azimuth angle (degrees, default 45). "
                         "A fixed angle lets you see how delta rotates the bending plane.")
    ap.add_argument("--no-auto-view", action="store_true",
                    help="(no-op, auto-view is off by default) "
                         "Pass --auto-view to instead point the camera into each cell's "
                         "bending-plane normal.")
    ap.add_argument("--auto-view",    action="store_true",
                    help="Point the camera into the bending-plane normal for each cell "
                         "(azim = -delta_deg). Makes all planes look face-on; "
                         "use the fixed --azim default to compare across delta values.")
    ap.add_argument("--cell-size",    type=float, default=5.0,
                    help="Figure size per subplot (inches).")

    # ── Text sizes (defaults tuned for IEEE T-RO column width) ───────────────
    ap.add_argument("--title-prefix", type=str,   default="Config.")
    ap.add_argument("--fs-title",     type=float, default=8.0,
                    help="Subplot title font size (pt, default 8).")
    ap.add_argument("--fs-label",     type=float, default=8.0,
                    help="Axis label font size (pt, default 8).")
    ap.add_argument("--fs-tick",      type=float, default=7.0,
                    help="Tick / legend font size (pt, default 7).")
    ap.add_argument("--suptitle",     action="store_true")
    ap.add_argument("--save-fig",     type=str, default=None,
                    help="Optional output image path. If multiple figures are generated, an index is appended.")

    args = ap.parse_args()

    try:
        tension_cases = json.loads(args.tensions)
    except Exception as e:
        raise ValueError(f"Failed to parse --tensions JSON: {e}")

    if args.wR is None:
        args.wR = 1.0 / args.L
    if args.seed is not None:
        np.random.seed(args.seed)

    Fgrid_pairs = None
    Fx_levels   = None
    Fz_levels   = None

    if args.grid_mode == "compass3":
        try:
            Fgrid_pairs = json.loads(args.Fgrid)
            Fgrid_pairs = [list(map(float, p)) for p in Fgrid_pairs]
            for p in Fgrid_pairs:
                if len(p) != 2:
                    raise ValueError
        except Exception:
            raise ValueError('--Fgrid parse error. Use e.g. \'[[2.0,1.0]]\'')
    elif args.grid_mode == "levels":
        if args.Fx_levels is None or args.Fz_levels is None:
            raise ValueError("levels mode requires --Fx_levels and --Fz_levels.")
        try:
            Fx_levels = [float(v) for v in json.loads(args.Fx_levels)]
            Fz_levels = [float(v) for v in json.loads(args.Fz_levels)]
        except Exception:
            raise ValueError("--Fx_levels / --Fz_levels parse error.")

    plot_force_grids_3d(
        L=args.L, E=args.E, r=args.r, Rp=args.Rp,
        tension_cases=tension_cases,
        grid_mode=args.grid_mode,
        Fgrid_pairs=Fgrid_pairs,
        Fx_levels=Fx_levels, Fz_levels=Fz_levels,
        NTRIALS=args.NTRIALS,
        sig_x=args.sig_x, sig_z=args.sig_z, sig_th=args.sig_th,
        wp=args.wp, wR=args.wR,
        lock_delta=args.lock_delta, delta_user=args.delta,
        arrow_scale=args.arrow_scale,
        style_pck_lw=args.pck_lw,
        gt_markers=args.gt_markers, gt_construction=args.gt_construction,
        title_prefix=args.title_prefix,
        fs_title=args.fs_title, fs_label=args.fs_label, fs_tick=args.fs_tick,
        suptitle_on=args.suptitle,
        show_bending_plane=not args.no_bending_plane,
        show_delta_arc=not args.no_delta_arc,
        delta_arc_frac=args.delta_arc_frac,
        elev=args.elev, azim=args.azim,
        cell_size=args.cell_size,
        auto_view=args.auto_view,
        save_fig=args.save_fig,
    )


if __name__ == "__main__":
    main()
