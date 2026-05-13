# demo_planar_shape_force.py
# Planar polynomial-curvature shape estimation and virtual-work force estimation demo.
# Produces simulation plots and optional CSV error summaries.

import numpy as np
import math, json, argparse, csv
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.optimize import least_squares
from scipy.integrate import solve_ivp

VERSION = "demo_planar_shape_force"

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

# ──────────────────────── Planar elastica (GT) ───────────────────────────────

def integrate_planar_elastica(L, EI, Fx, Fz=0.0, kappa0=0.0, N=1500):
    s  = np.linspace(0.0, L, N)
    ds = s[1] - s[0]
    theta = np.zeros(N); kappa = np.zeros(N)
    x     = np.zeros(N); z     = np.zeros(N)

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

    guess  = float(kappaL_target)
    k0_a   = 0.7*guess if guess != 0 else 0.0
    k0_b   = 1.3*guess if guess != 0 else 1e-6

    fa, sola = res(k0_a); fb, solb = res(k0_b)
    if abs(fa) < tol: return k0_a, sola
    if abs(fb) < tol: return k0_b, solb

    k_scale    = max(abs(guess), 1e-4)
    step_limit = 50.0 * k_scale

    k_prev, f_prev = k0_a, fa
    k_curr, f_curr, sol_curr = k0_b, fb, solb
    for _ in range(max_iter):
        denom = f_curr - f_prev
        if abs(denom) < 1e-14:
            denom = 1e-14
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
    raise ValueError("order must be 0,1,2")

def integrate_shape_pck(S, order, L, s_eval=None, rtol=1e-10, atol=1e-12, method="DOP853"):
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

# ──────────────────────── Virtual-work force estimator ───────────────────────

def theta_poly_pw(S, s):
    s  = np.asarray(s)
    m0 = S[0]
    m1 = S[1] if len(S) > 1 else 0.0
    m2 = S[2] if len(S) > 2 else 0.0
    return m0*s + 0.5*m1*s**2 + (1.0/3.0)*m2*s**3

def grad_U(S, E, I, L):
    m0 = S[0]
    m1 = S[1] if len(S) > 1 else 0.0
    m2 = S[2] if len(S) > 2 else 0.0
    c0 = (m0              + 0.5*m1       + (1.0/3.0)*m2)
    c1 = (0.5*m0          + (1.0/3.0)*m1 + 0.25*m2)
    c2 = ((1.0/3.0)*m0    + 0.25*m1      + 0.2*m2)
    return (E*I/L) * np.array([c0, c1, c2, 0.0], dtype=float)

def build_JpS(S, L, delta, n_int=400):
    s      = np.linspace(0.0, 1.0, n_int)
    th     = theta_poly_pw(S, s)
    cos_th = np.cos(th); sin_th = np.sin(th)
    X      = L * np.trapz(sin_th, s)

    dth_dm0 = s; dth_dm1 = 0.5*s**2; dth_dm2 = (1.0/3.0)*s**3
    def col(dth):
        return L * np.array([np.trapz(cos_th*dth, s), 0.0,
                              np.trapz(-sin_th*dth, s)])
    R = Rz(-delta)
    c0 = R @ col(dth_dm0); c1 = R @ col(dth_dm1); c2 = R @ col(dth_dm2)
    cd = R @ np.array([0.0, -X, 0.0])
    return np.column_stack([c0, c1, c2, cd])

def build_JqS(S, Rp, delta):
    th_end = S[0] + 0.5*(S[1] if len(S) > 1 else 0.0) + (1.0/3.0)*(S[2] if len(S) > 2 else 0.0)
    phi    = np.array([0.0, 0.5*np.pi, np.pi, 1.5*np.pi], dtype=float)
    sig    = phi + delta
    c = np.cos(sig); s = np.sin(sig)
    J = np.zeros((4, 4), dtype=float)
    J[:, 0] = Rp * c;  J[:, 1] = 0.5*Rp*c
    J[:, 2] = (1.0/3.0)*Rp*c;  J[:, 3] = -Rp * th_end * s
    return J

def solve_wrench_vw_plane2(S, E, I, L, Rp, tau_4, delta, lam=0.0):
    S   = np.asarray(S, float).ravel()
    tau = np.asarray(tau_4, float).reshape(4,)
    JpS = build_JpS(S, L, delta); JqS = build_JqS(S, Rp, delta)
    gU  = grad_U(S, E, I, L).reshape(4,)
    Bx  = np.array([math.cos(-delta), math.sin(-delta), 0.0], dtype=float)
    Bz  = np.array([0.0, 0.0, 1.0], dtype=float)
    A   = np.column_stack([JpS.T @ Bx, JpS.T @ Bz])
    rhs = gU - (JqS.T @ tau)
    if lam > 0:
        A   = np.vstack([A, math.sqrt(lam)*np.eye(2)])
        rhs = np.hstack([rhs, np.zeros(2)])
    sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    return float(sol[0]), float(sol[1])

# ──────────────────────── Force grids ────────────────────────────────────────

def _force_grid_levels(Fx_levels, Fz_levels):
    Fx_levels = [float(v) for v in Fx_levels]
    Fz_levels = [float(v) for v in Fz_levels]
    grid = [[(Fx_col, Fz_row) for Fx_col in Fx_levels] for Fz_row in Fz_levels]
    return grid, Fx_levels, Fz_levels

def _force_grid_compass3(Fx_mag, Fz_mag):
    Fx = float(Fx_mag); Fz = float(Fz_mag)
    Fz_levels = [+Fz, 0.0, -Fz]
    Fx_levels = [-Fx, 0.0, +Fx]
    grid = [[(Fx_col, Fz_row) for Fx_col in Fx_levels] for Fz_row in Fz_levels]
    return grid, Fx_levels, Fz_levels

# ──────────────────────── Shape error helpers ────────────────────────────────

def ang_diff(a, b):
    return (a - b + math.pi) % (2*math.pi) - math.pi

def interp_gt_on_unit_s(sol_gt, L, s_eval_unit):
    s_norm = sol_gt["s"] / L
    x_gt   = np.interp(s_eval_unit, s_norm, sol_gt["x"])
    z_gt   = np.interp(s_eval_unit, s_norm, sol_gt["z"])
    th_gt  = np.interp(s_eval_unit, s_norm, sol_gt["theta"])
    return x_gt, z_gt, th_gt

def shape_metrics(S, order, L, sol_gt, Ns=200):
    _, x_tip_hat, z_tip_hat, th_hat = integrate_shape_pck(S, order, L, s_eval=np.array([0.0, 1.0]))
    x_tip_hat, z_tip_hat, th_tip_hat = x_tip_hat[-1], z_tip_hat[-1], th_hat[-1]
    x_tip_gt, z_tip_gt, th_tip_gt    = sol_gt["x"][-1], sol_gt["z"][-1], sol_gt["theta"][-1]

    tip_pos_mm  = 1e3 * math.hypot(x_tip_hat - x_tip_gt, z_tip_hat - z_tip_gt)
    tip_rot_deg = abs(ang_diff(th_tip_hat, th_tip_gt)) * 180.0 / math.pi

    s_eval = np.linspace(0.0, 1.0, Ns)
    _, xh, zh, thh = integrate_shape_pck(S, order, L, s_eval=s_eval)
    xg, zg, thg    = interp_gt_on_unit_s(sol_gt, L, s_eval)

    shape_pos_mm  = 1e3 * float(np.mean(np.hypot(xh - xg, zh - zg)))
    shape_rot_deg = float(np.mean(np.abs(ang_diff(thh, thg)))) * 180.0 / math.pi
    return tip_pos_mm, tip_rot_deg, shape_pos_mm, shape_rot_deg

# ──────────────────────── Plotting helpers ───────────────────────────────────

def _draw_arrow(ax, x0_mm, z0_mm, Fx, Fz, L_mm, arrow_scale,
                color=None):
    """Publication-style force arrow (data coords in mm)."""
    if color is None:
        color = _COLORS['force']
    nrm = math.hypot(Fx, Fz)
    if nrm == 0:
        return
    length = arrow_scale * L_mm * nrm
    xt = x0_mm + length * Fx / nrm
    zt = z0_mm + length * Fz / nrm
    ax.annotate(
        '', xy=(xt, zt), xytext=(x0_mm, z0_mm),
        arrowprops=dict(arrowstyle='-|>', lw=1.4, color=color,
                        mutation_scale=8),
        zorder=8,
        annotation_clip=False,
    )
    ax.plot([x0_mm, xt], [z0_mm, zt], alpha=0)   # help autoscaler

def _plot_one_cell(ax, L, E, r, Rp, q, Fx, Fz,
                   NTRIALS, sig_x, sig_z, sig_th, wp, wR,
                   lock_delta, delta_user, arrow_scale,
                   style_pck_lw,
                   gt_markers, gt_construction,
                   fs_label, fs_tick,
                   sig_tau, bias_tau, scale_tau, drift_tau,
                   shape_records, shape_N,
                   collect_forces=False, force_records=None,
                   case_idx=1, r_idx=0, c_idx=0,
                   title_prefix="Config.", fs_title=8.0):
    # ── GT shape ──────────────────────────────────────────────────────────────
    x_gt, z_gt, delta_gt, sol = gt_inplane_shape(
        L, E, r, Rp, q, Fx, Fz, lock_delta, delta_user)
    th_tip   = sol["theta"][-1]
    x_tip_gt = x_gt[-1]; z_tip_gt = z_gt[-1]

    # ── PCK estimation ────────────────────────────────────────────────────────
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

    # ── Reconstruct curves + convert m → mm ───────────────────────────────────
    mm   = 1000.0
    L_mm = L * mm

    x0, z0, _, _ = reconstruct_curve(S0m, 0, L)
    x1, z1, _, _ = reconstruct_curve(S1m, 1, L)
    x2, z2, _, _ = reconstruct_curve(S2m, 2, L)

    x0_mm = x0*mm; z0_mm = z0*mm
    x1_mm = x1*mm; z1_mm = z1*mm
    x2_mm = x2*mm; z2_mm = z2*mm
    x_gt_mm  = x_gt*mm;  z_gt_mm  = z_gt*mm
    x_tip_mm = x_tip_gt*mm; z_tip_mm = z_tip_gt*mm

    # ── PCK curves ────────────────────────────────────────────────────────────
    lw = style_pck_lw
    ax.plot(x0_mm, z0_mm, color=_COLORS['pck0'], ls=_LS['pck0'],
            lw=lw, label='PCK0', zorder=4)
    ax.plot(x1_mm, z1_mm, color=_COLORS['pck1'], ls=_LS['pck1'],
            lw=lw, label='PCK1', zorder=4)
    ax.plot(x2_mm, z2_mm, color=_COLORS['pck2'], ls=_LS['pck2'],
            lw=lw, label='PCK2', zorder=4)

    # ── GT markers ────────────────────────────────────────────────────────────
    if gt_markers > 0:
        N_gt = len(x_gt_mm)
        idx  = np.unique(np.linspace(0, N_gt-1, gt_markers, dtype=int))
        xm_mm = x_gt_mm[idx]; zm_mm = z_gt_mm[idx]
        if gt_construction and len(idx) > 1:
            ax.plot(xm_mm, zm_mm,
                    color=_COLORS['gt'], ls='--', lw=0.9, alpha=0.7,
                    label='GT', zorder=3)
        ax.plot(xm_mm, zm_mm, 'o',
                color=_COLORS['gt'], ms=3.0, mfc='white', mew=0.7,
                label='GT markers', zorder=5)
    else:
        ax.plot(x_gt_mm, z_gt_mm,
                color=_COLORS['gt'], ls='-', lw=1.8, label='GT', zorder=3)

    # ── Tip marker ────────────────────────────────────────────────────────────
    ax.plot(x_tip_mm, z_tip_mm, 'o',
            color=_COLORS['tip'], ms=4.5, mfc='white', mew=1.0, zorder=7)

    # ── Force arrow ───────────────────────────────────────────────────────────
    _draw_arrow(ax, x_tip_mm, z_tip_mm, Fx, Fz, L_mm, arrow_scale)

    # ── Shape metrics (per-subplot CSV) ───────────────────────────────────────
    if shape_records is not None:
        t0_pos, t0_rot, s0_pos, s0_rot = shape_metrics(S0m, 0, L, sol, Ns=shape_N)
        t1_pos, t1_rot, s1_pos, s1_rot = shape_metrics(S1m, 1, L, sol, Ns=shape_N)
        t2_pos, t2_rot, s2_pos, s2_rot = shape_metrics(S2m, 2, L, sol, Ns=shape_N)
        label = f"{title_prefix} {r_idx+1}-{c_idx+1}"
        shape_records.append({
            "case_idx": case_idx, "subplot": label,
            "Fx_gt": Fx, "Fz_gt": Fz,
            "P0_tip_pos_mm": t0_pos, "P0_tip_rot_deg": t0_rot,
            "P1_tip_pos_mm": t1_pos, "P1_tip_rot_deg": t1_rot,
            "P2_tip_pos_mm": t2_pos, "P2_tip_rot_deg": t2_rot,
            "P0_shape_pos_mm": s0_pos, "P0_shape_rot_deg": s0_rot,
            "P1_shape_pos_mm": s1_pos, "P1_shape_rot_deg": s1_rot,
            "P2_shape_pos_mm": s2_pos, "P2_shape_rot_deg": s2_rot,
        })

    # ── Force estimation (CSV) ─────────────────────────────────────────────────
    if collect_forces and (force_records is not None):
        I = math.pi * r**4 / 4.0
        tau_true = np.asarray(q, float).reshape(4,)

        if abs(bias_tau) > 1e-12: b = np.full(4, bias_tau, dtype=float)
        else:                     b = np.random.uniform(-0.05, 0.05, size=4)
        eps_scale = np.random.normal(0.0, scale_tau, size=4) if abs(scale_tau) > 0 else 0.0
        eta       = np.random.normal(0.0, sig_tau, size=4)
        tau_meas  = np.clip((1.0 + eps_scale)*tau_true + b + eta, 0.0, None)

        delta_used = delta_gt if lock_delta else delta_from_tensions(tau_meas)

        S0_ext = np.array([S0m[0], 0.0,    0.0,    delta_used], dtype=float)
        S1_ext = np.array([S1m[0], S1m[1], 0.0,    delta_used], dtype=float)
        S2_ext = np.array([S2m[0], S2m[1], S2m[2], delta_used], dtype=float)

        Fx0, Fz0 = solve_wrench_vw_plane2(S0_ext, E, I, L, Rp, tau_meas, delta_used)
        Fx1, Fz1 = solve_wrench_vw_plane2(S1_ext, E, I, L, Rp, tau_meas, delta_used)
        Fx2, Fz2 = solve_wrench_vw_plane2(S2_ext, E, I, L, Rp, tau_meas, delta_used)

        force_records.append({
            "case_idx": case_idx, "subplot": f"{title_prefix} {r_idx+1}-{c_idx+1}",
            "Fx_gt": Fx, "Fz_gt": Fz,
            "Fx_pck0": Fx0, "Fz_pck0": Fz0,
            "Fx_pck1": Fx1, "Fz_pck1": Fz1,
            "Fx_pck2": Fx2, "Fz_pck2": Fz2,
            "Fx_err_pck0": Fx0-Fx, "Fz_err_pck0": Fz0-Fz,
            "Fx_err_pck1": Fx1-Fx, "Fz_err_pck1": Fz1-Fz,
            "Fx_err_pck2": Fx2-Fx, "Fz_err_pck2": Fz2-Fz,
        })

    # ── Axes styling ──────────────────────────────────────────────────────────
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, linewidth=0.35, alpha=0.35)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.tick_params(axis='both', labelsize=fs_tick, width=0.6, length=2.5, pad=2)

    # Compact mathtext subplot title
    ax.set_title(
        f'$F_x$={Fx:.1f} N,  $F_z$={Fz:.1f} N',
        fontsize=fs_title, pad=3)

# ──────────────────────── Figure driver ──────────────────────────────────────

def _compute_limits_for_grid(L, E, r, Rp, q, grid, lock_delta, delta_user):
    """Pre-compute axis limits (metres) that cover all GT shapes in the grid."""
    xmin = +np.inf; xmax = -np.inf
    zmin = +np.inf; zmax = -np.inf
    for row in grid:
        for Fx, Fz in row:
            x_gt, z_gt, _, _ = gt_inplane_shape(L, E, r, Rp, q, Fx, Fz, lock_delta, delta_user)
            xmin = min(xmin, float(np.min(x_gt))); xmax = max(xmax, float(np.max(x_gt)))
            zmin = min(zmin, float(np.min(z_gt))); zmax = max(zmax, float(np.max(z_gt)))
    return xmin, xmax, zmin, zmax

def _plot_one_figure(L, E, r, Rp, q, grid,
                     NTRIALS, sig_x, sig_z, sig_th, wp, wR,
                     lock_delta, delta_user, arrow_scale,
                     axis_mode, xlim_manual, zlim_manual, axis_margin,
                     style_pck_lw,
                     gt_markers, gt_construction,
                     title_prefix, fs_title, fs_label, fs_tick,
                     suptitle_on,
                     sig_tau, bias_tau, scale_tau, drift_tau,
                     shape_records, shape_N,
                     collect_forces=False, force_records=None, case_idx=1):
    _apply_pub_style()

    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0
    mm   = 1000.0
    L_mm = L * mm

    maxF      = max(math.hypot(Fx, Fz) for row in grid for Fx, Fz in row)
    arrow_pad = arrow_scale * L_mm * maxF   # in mm

    xlim_fixed = zlim_fixed = None
    if axis_mode == "fixed":
        xmin, xmax, zmin, zmax = _compute_limits_for_grid(
            L, E, r, Rp, q, grid, lock_delta, delta_user)
        # convert m → mm + margin + arrow padding
        xmin, xmax, zmin, zmax = xmin*mm, xmax*mm, zmin*mm, zmax*mm
        dx = xmax - xmin; dz = zmax - zmin
        if dx == 0: dx = 1e-6
        if dz == 0: dz = 1e-6
        xmin -= axis_margin*dx + arrow_pad; xmax += axis_margin*dx + arrow_pad
        zmin -= axis_margin*dz + arrow_pad; zmax += axis_margin*dz + arrow_pad
        xlim_fixed = (xmin, xmax); zlim_fixed = (zmin, zmax)

    share_axes = axis_mode in ["fixed", "auto"]
    figsize    = (4.0*cols, 4.0*rows)
    fig, axes  = plt.subplots(rows, cols, figsize=figsize, squeeze=False,
                               sharex=share_axes, sharey=share_axes,
                               constrained_layout=True)

    if suptitle_on:
        delta_deg = math.degrees(delta_user if lock_delta else delta_from_tensions(q))
        fig.suptitle(
            rf"$\tau$=[{q[0]:.1f}, {q[1]:.1f}, {q[2]:.1f}, {q[3]:.1f}] N"
            rf"  —  $\delta$={delta_deg:.1f}$^\circ$",
            fontsize=fs_title + 1, fontweight='bold')

    for r_idx in range(rows):
        for c_idx in range(cols):
            Fx, Fz = grid[r_idx][c_idx]
            ax     = axes[r_idx, c_idx]
            _plot_one_cell(
                ax, L, E, r, Rp, q, Fx, Fz,
                NTRIALS, sig_x, sig_z, sig_th, wp, wR,
                lock_delta, delta_user, arrow_scale,
                style_pck_lw, gt_markers, gt_construction,
                fs_label, fs_tick,
                sig_tau, bias_tau, scale_tau, drift_tau,
                shape_records, shape_N,
                collect_forces=collect_forces, force_records=force_records,
                case_idx=case_idx, r_idx=r_idx, c_idx=c_idx,
                title_prefix=title_prefix, fs_title=fs_title)

            if axis_mode == "fixed" and xlim_fixed and zlim_fixed:
                ax.set_xlim(*xlim_fixed); ax.set_ylim(*zlim_fixed)
            elif axis_mode == "manual" and xlim_manual and zlim_manual:
                # manual limits already in mm (user provides mm values)
                ax.set_xlim(*xlim_manual); ax.set_ylim(*zlim_manual)
            elif axis_mode == "cell-tight":
                ax.set_aspect('equal', adjustable='datalim')
                ax.relim(); ax.autoscale_view()
                ax.margins(x=0.04, y=0.04)

            # Axis labels only on outer edges
            if r_idx < rows - 1:
                ax.set_xlabel("")
            else:
                ax.set_xlabel('$x$ (mm)', fontsize=fs_label)
            if c_idx > 0:
                ax.set_ylabel("")
            else:
                ax.set_ylabel('$z$ (mm)', fontsize=fs_label)

    # ── Figure-level legend ───────────────────────────────────────────────────
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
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
            handlelength=2.4,
            ncol=1,
        )

# ──────────────────────── Public API ─────────────────────────────────────────

def plot_force_grids(L, E, r, Rp, tension_cases,
                     grid_mode="compass3", Fgrid_pairs=None,
                     Fx_levels=None, Fz_levels=None,
                     NTRIALS=1, sig_x=0.01, sig_z=0.01, sig_th=0.01,
                     wp=None, wR=None, lock_delta=False, delta_user=math.pi/4,
                     arrow_scale=0.08, axis_mode="fixed",
                     xlim=None, zlim=None, axis_margin=0.05,
                     style_pck_lw=1.4,
                     gt_markers=10, gt_construction=True,
                     title_prefix="Config.",
                     fs_title=8.0, fs_label=8.0, fs_tick=7.0,
                     suptitle_on=False,
                     sig_tau=0.02, bias_tau=0.0, scale_tau=0.0, drift_tau=0.0,
                     shape_table=False, shape_table_path="shape_table.csv",
                     shape_overall_mae=False,
                     shape_overall_mae_path="shape_overall_mae.csv",
                     shape_N=200,
                     force_table=False, force_table_path="force_table.csv"):
    if wR is None:
        wR = 1.0 / L

    xlim_manual = zlim_manual = None
    if axis_mode == "manual":
        if xlim is None or zlim is None:
            raise ValueError("axis-mode=manual requires --xlim and --zlim.")
        xlim_manual = list(map(float, json.loads(xlim)))
        zlim_manual = list(map(float, json.loads(zlim)))
        if len(xlim_manual) != 2 or len(zlim_manual) != 2:
            raise ValueError("--xlim/--zlim must be 2-element lists.")

    force_records = [] if force_table  else None
    shape_records = [] if shape_table  else None

    for case_idx, q in enumerate(tension_cases, start=1):
        q = np.asarray(q, float)

        if grid_mode == "compass3":
            if not Fgrid_pairs:
                raise ValueError("compass3 mode needs --Fgrid pairs.")
            for (Fx_mag, Fz_mag) in Fgrid_pairs:
                grid, _, _ = _force_grid_compass3(Fx_mag, Fz_mag)
                _plot_one_figure(
                    L, E, r, Rp, q, grid,
                    NTRIALS, sig_x, sig_z, sig_th, wp, wR,
                    lock_delta, delta_user, arrow_scale,
                    axis_mode, xlim_manual, zlim_manual, axis_margin,
                    style_pck_lw, gt_markers, gt_construction,
                    title_prefix, fs_title, fs_label, fs_tick,
                    suptitle_on,
                    sig_tau, bias_tau, scale_tau, drift_tau,
                    shape_records, shape_N,
                    collect_forces=force_table, force_records=force_records,
                    case_idx=case_idx)
        elif grid_mode == "levels":
            if Fx_levels is None or Fz_levels is None:
                raise ValueError("levels mode needs --Fx_levels and --Fz_levels.")
            grid, _, _ = _force_grid_levels(Fx_levels, Fz_levels)
            _plot_one_figure(
                L, E, r, Rp, q, grid,
                NTRIALS, sig_x, sig_z, sig_th, wp, wR,
                lock_delta, delta_user, arrow_scale,
                axis_mode, xlim_manual, zlim_manual, axis_margin,
                style_pck_lw, gt_markers, gt_construction,
                title_prefix, fs_title, fs_label, fs_tick,
                suptitle_on,
                sig_tau, bias_tau, scale_tau, drift_tau,
                shape_records, shape_N,
                collect_forces=force_table, force_records=force_records,
                case_idx=case_idx)
        else:
            raise ValueError("grid-mode must be 'compass3' or 'levels'.")

    # ── Write CSV outputs ─────────────────────────────────────────────────────
    if shape_table and shape_records:
        fieldnames = [
            "case_idx", "subplot", "Fx_gt", "Fz_gt",
            "P0_tip_pos_mm", "P0_tip_rot_deg",
            "P1_tip_pos_mm", "P1_tip_rot_deg",
            "P2_tip_pos_mm", "P2_tip_rot_deg",
            "P0_shape_pos_mm", "P0_shape_rot_deg",
            "P1_shape_pos_mm", "P1_shape_rot_deg",
            "P2_shape_pos_mm", "P2_shape_rot_deg",
        ]
        with open(shape_table_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in shape_records:
                writer.writerow(row)

        arr = lambda k: np.array([rec[k] for rec in shape_records], dtype=float)
        mae = {k: float(np.mean(np.abs(arr(k)))) for k in fieldnames[4:]}

        print("\n=== Shape Error MAE over all configurations ===")
        for order, tag in enumerate(["P0", "P1", "P2"]):
            print(f"PCK{order}: tip_pos={mae[f'{tag}_tip_pos_mm']:.3f} mm, "
                  f"tip_rot={mae[f'{tag}_tip_rot_deg']:.3f} deg, "
                  f"shape_pos={mae[f'{tag}_shape_pos_mm']:.3f} mm, "
                  f"shape_rot={mae[f'{tag}_shape_rot_deg']:.3f} deg")

        if shape_overall_mae:
            with open(shape_overall_mae_path, "w", newline="") as f2:
                writer = csv.DictWriter(f2, fieldnames=[
                    "Method", "MAE_tip_pos_mm", "MAE_tip_rot_deg",
                    "MAE_shape_pos_mm", "MAE_shape_rot_deg"])
                writer.writeheader()
                for order, tag in enumerate(["P0", "P1", "P2"]):
                    writer.writerow({
                        "Method":           f"PCK{order}",
                        "MAE_tip_pos_mm":   mae[f"{tag}_tip_pos_mm"],
                        "MAE_tip_rot_deg":  mae[f"{tag}_tip_rot_deg"],
                        "MAE_shape_pos_mm": mae[f"{tag}_shape_pos_mm"],
                        "MAE_shape_rot_deg":mae[f"{tag}_shape_rot_deg"],
                    })

    if force_table and force_records:
        with open(force_table_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "case_idx", "subplot",
                "Fx_gt", "Fz_gt",
                "Fx_pck0", "Fz_pck0", "Fx_err_pck0", "Fz_err_pck0",
                "Fx_pck1", "Fz_pck1", "Fx_err_pck1", "Fz_err_pck1",
                "Fx_pck2", "Fz_pck2", "Fx_err_pck2", "Fz_err_pck2",
            ])
            writer.writeheader()
            for row in force_records:
                writer.writerow(row)

        err0 = np.array([[r["Fx_err_pck0"], r["Fz_err_pck0"]] for r in force_records])
        err1 = np.array([[r["Fx_err_pck1"], r["Fz_err_pck1"]] for r in force_records])
        err2 = np.array([[r["Fx_err_pck2"], r["Fz_err_pck2"]] for r in force_records])
        for i, (e, tag) in enumerate([(err0, "PCK0"), (err1, "PCK1"), (err2, "PCK2")]):
            mae_xy = np.nanmean(np.abs(e), axis=0)
            mae_n  = np.nanmean(np.linalg.norm(e, axis=1))
            print(f"{tag}: MAE(Fx)={mae_xy[0]:.4f}, MAE(Fz)={mae_xy[1]:.4f}, MAE(|e|)={mae_n:.4f}")

    plt.show()

# ──────────────────────── CLI ────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description=f"Planar PCK shape-force simulation demo. [{VERSION}]")

    # ── Robot params ──────────────────────────────────────────────────────────
    ap.add_argument("--L",   type=float, default=0.10)
    ap.add_argument("--E",   type=float, default=60e9)
    ap.add_argument("--r",   type=float, default=0.0005)
    ap.add_argument("--Rp",  type=float, default=0.008)
    ap.add_argument("--tensions", type=str, default="[[2,2,0,0],[4,4,0,0]]")

    # ── Force grid ────────────────────────────────────────────────────────────
    ap.add_argument("--grid-mode", type=str, default="compass3",
                    choices=["compass3", "levels"])
    ap.add_argument("--Fgrid",    type=str, default="[[1.0,1.0]]")
    ap.add_argument("--Fx_levels", type=str, default=None)
    ap.add_argument("--Fz_levels", type=str, default=None)

    # ── Estimation noise ──────────────────────────────────────────────────────
    ap.add_argument("--NTRIALS", type=int,   default=5)
    ap.add_argument("--sig_x",  type=float, default=0.0005)
    ap.add_argument("--sig_z",  type=float, default=0.0005)
    ap.add_argument("--sig_th", type=float, default=0.005)
    ap.add_argument("--wp",     type=float, default=2000)
    ap.add_argument("--wR",     type=float, default=200)
    ap.add_argument("--seed",   type=int,   default=None)

    # ── Delta / axis ──────────────────────────────────────────────────────────
    ap.add_argument("--lock-delta",  action="store_true")
    ap.add_argument("--delta",       type=float, default=math.pi/4)
    ap.add_argument("--arrow-scale", type=float, default=0.08)
    ap.add_argument("--axis-mode",   type=str,   default="fixed",
                    choices=["fixed", "auto", "manual", "cell-tight"])
    ap.add_argument("--xlim",        type=str,   default=None,
                    help="Manual x-axis limits in mm, e.g. '[-10, 50]'")
    ap.add_argument("--zlim",        type=str,   default=None,
                    help="Manual z-axis limits in mm, e.g. '[0, 120]'")
    ap.add_argument("--axis-margin", type=float, default=0.05)

    # ── Visuals ───────────────────────────────────────────────────────────────
    ap.add_argument("--pck-lw",        type=float, default=1.4)
    ap.add_argument("--gt-markers",    type=int,   default=10)
    ap.add_argument("--gt-construction", action="store_true")

    # ── Text sizes (IEEE T-RO defaults) ───────────────────────────────────────
    ap.add_argument("--title-prefix", type=str,   default="Config.")
    ap.add_argument("--fs-title",     type=float, default=8.0,
                    help="Subplot title font size (pt, default 8).")
    ap.add_argument("--fs-label",     type=float, default=8.0,
                    help="Axis label font size (pt, default 8).")
    ap.add_argument("--fs-tick",      type=float, default=7.0,
                    help="Tick / legend font size (pt, default 7).")
    ap.add_argument("--suptitle",     action="store_true")

    # ── Tension noise ─────────────────────────────────────────────────────────
    ap.add_argument("--sig_tau",   type=float, default=0.02)
    ap.add_argument("--bias_tau",  type=float, default=0.0)
    ap.add_argument("--drift_tau", type=float, default=0.0)
    ap.add_argument("--scale_tau", type=float, default=0.0)

    # ── Shape tables ──────────────────────────────────────────────────────────
    ap.add_argument("--shape-table",           action="store_true")
    ap.add_argument("--shape-table-path",      type=str, default="shape_table.csv")
    ap.add_argument("--shape-overall-mae",     action="store_true")
    ap.add_argument("--shape-overall-mae-path",type=str, default="shape_overall_mae.csv")
    ap.add_argument("--shape-N",               type=int, default=200)

    # ── Force table ───────────────────────────────────────────────────────────
    ap.add_argument("--force-table",      action="store_true")
    ap.add_argument("--force-table-path", type=str, default="force_table.csv")

    args = ap.parse_args()
    try:
        tension_cases = json.loads(args.tensions)
    except Exception as e:
        raise ValueError(f"Failed to parse --tensions JSON: {e}")

    if args.wR is None:
        args.wR = 1.0 / args.L
    if args.seed is not None:
        np.random.seed(args.seed)

    Fgrid_pairs = None; Fx_levels = None; Fz_levels = None
    if args.grid_mode == "compass3":
        try:
            Fgrid_pairs = [list(map(float, p)) for p in json.loads(args.Fgrid)]
            for p in Fgrid_pairs:
                if len(p) != 2: raise ValueError
        except Exception:
            raise ValueError('--Fgrid parse error. Use e.g. \'[[2.0,1.0]]\'')
    elif args.grid_mode == "levels":
        if args.Fx_levels is None or args.Fz_levels is None:
            raise ValueError("levels mode requires --Fx_levels and --Fz_levels.")
        try:
            Fx_levels = [float(v) for v in json.loads(args.Fx_levels)]
            Fz_levels = [float(v) for v in json.loads(args.Fz_levels)]
        except Exception:
            raise ValueError('--Fx_levels / --Fz_levels parse error.')

    plot_force_grids(
        L=args.L, E=args.E, r=args.r, Rp=args.Rp,
        tension_cases=tension_cases,
        grid_mode=args.grid_mode, Fgrid_pairs=Fgrid_pairs,
        Fx_levels=Fx_levels, Fz_levels=Fz_levels,
        NTRIALS=args.NTRIALS,
        sig_x=args.sig_x, sig_z=args.sig_z, sig_th=args.sig_th,
        wp=args.wp, wR=args.wR,
        lock_delta=args.lock_delta, delta_user=args.delta,
        arrow_scale=args.arrow_scale,
        axis_mode=args.axis_mode, xlim=args.xlim, zlim=args.zlim,
        axis_margin=args.axis_margin,
        style_pck_lw=args.pck_lw,
        gt_markers=args.gt_markers, gt_construction=args.gt_construction,
        title_prefix=args.title_prefix,
        fs_title=args.fs_title, fs_label=args.fs_label, fs_tick=args.fs_tick,
        suptitle_on=args.suptitle,
        sig_tau=args.sig_tau, bias_tau=args.bias_tau,
        scale_tau=args.scale_tau, drift_tau=args.drift_tau,
        shape_table=args.shape_table, shape_table_path=args.shape_table_path,
        shape_overall_mae=args.shape_overall_mae,
        shape_overall_mae_path=args.shape_overall_mae_path,
        shape_N=args.shape_N,
        force_table=args.force_table, force_table_path=args.force_table_path,
    )


if __name__ == "__main__":
    main()
