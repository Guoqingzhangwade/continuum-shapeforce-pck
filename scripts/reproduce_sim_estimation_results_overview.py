#!/usr/bin/env python3
"""
reproduce_sim_estimation_results_overview.py
============================================
Generate the public simulation overview figure associated with the manuscript.
The physics and estimation logic follow the 6D PCK shape-force estimator in
pck_shape_estimation_6D_joint.py.

Panel A  –  3 × 5 overview grid of all 15 loading configurations
Panel B  –  Aggregate shape-error bar charts (mean ± std over 15 configs)
Panel C  –  Force-estimation error bar charts
Panel D  –  Shape-force error correlation plots

Quick start
-----------
python scripts/reproduce_sim_estimation_results_overview.py \\
    --tensions "[5,0,0,5]" \\
    --Fx-levels "[-4.0,-2.0,0.0,2.0,4.0]" \\
    --Fz-levels "[-2.0,0.0,2.0]" \\
    --NTRIALS 5 --seed 42 \\
    --collect-forces --force-panel \\
    --save-fig sim_estimation_results_overview.pdf

CLI arguments
-------------
--Fx-levels       JSON list of Fx1 values  (columns of Panel A)
--Fz-levels       JSON list of Fz1 values  (rows    of Panel A)
--detail-case     retained compatibility option; not displayed in the A-D overview
--collect-forces  compatibility flag; force collection is enabled for this script
--force-panel     show the Panel C force-error bar charts
--jacobian        estimator Jacobian mode: semi-analytic (default), finite-difference, or none
--save-fig        output path (.pdf / .png / .svg)
--dpi             raster DPI (default 300)
--fig-width       total figure width in inches (default 7)
--save-csv        optional per-case metric CSV
--show            call plt.show() after saving
"""

import numpy as np
import math, json, argparse, csv
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import cm, colors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy.optimize import least_squares
from scipy.integrate import solve_ivp
import time

matplotlib.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         10,
    "axes.titlesize":    11,
    "axes.labelsize":    10,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "legend.fontsize":   9,
    "axes.linewidth":    1.0,
    "lines.linewidth":   1.8,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.major.size":  3.5,
    "ytick.major.size":  3.5,
    "grid.linewidth":    0.5,
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
})

VERSION = "reproduce_sim_estimation_results_overview"

# ─────────────────────────────────────────────────────────────────────────────
#  COLOUR / STYLE CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
C_GT    = "#9A9A9A"
C_PCK0  = "#B22222"
C_PCK1  = "#3C9D3C"
C_PCK2  = "#0F2DBD"
C_FORCE = "#7B2D8B"
C_GRID  = "#BFBFBF"
C_PANEL = "#111111"
C_ERRMAP = "turbo"

LW_GT   = 2.0
LW_PCK0 = 2.0
LW_PCK1 = 2.0
LW_PCK2 = 2.0

PCK_SOLVE_STATS = {
    0:    {"time_ms": [], "nfev": [], "success": 0, "fail": 0},
    1:    {"time_ms": [], "nfev": [], "success": 0, "fail": 0},
    2:    {"time_ms": [], "nfev": [], "success": 0, "fail": 0},
    "0B": {"time_ms": [], "nfev": [], "success": 0, "fail": 0},
    "1B": {"time_ms": [], "nfev": [], "success": 0, "fail": 0},
    "2B": {"time_ms": [], "nfev": [], "success": 0, "fail": 0},
}

# ODE call counter — incremented inside integrate_shape_pck for profiling
_ODE_CALL_COUNT = {"n": 0}

def reset_ode_counter():
    _ODE_CALL_COUNT["n"] = 0

def get_ode_count():
    return _ODE_CALL_COUNT["n"]

# ─────────────────────────────────────────────────────────────────────────────
#  PHYSICS / ESTIMATION CORE
# ─────────────────────────────────────────────────────────────────────────────

def Rz(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]], float)

def Ry(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]], float)

def blkdiag(A, B):
    Z1 = np.zeros((A.shape[0], B.shape[1]))
    Z2 = np.zeros((B.shape[0], A.shape[1]))
    return np.block([[A,Z1],[Z2,B]])

def delta_from_tensions(q):
    q = np.asarray(q, float).ravel()
    return -math.atan2(q[1]-q[3], q[0]-q[2])

def circular_mean(angles):
    angles = np.asarray(angles, float)
    return math.atan2(float(np.mean(np.sin(angles))),
                      float(np.mean(np.cos(angles))))

def circular_std(angles):
    angles = np.asarray(angles, float)
    R = np.clip(np.hypot(np.mean(np.cos(angles)),
                         np.mean(np.sin(angles))), 1e-12, 1.0)
    return np.sqrt(-2.0 * np.log(R))

def mean_states_with_delta(states, order):
    arr = np.vstack([np.asarray(s, float) for s in states])
    return np.append(np.mean(arr[:, :order+1], axis=0),
                     circular_mean(arr[:, order+1]))

def m0_from_tip_position(p_b, delta_init):
    p1 = Rz(delta_init) @ np.asarray(p_b, float)
    return 2.0 * math.atan2(float(p1[0]), float(p1[2]))

def tendon_offsets_Rp(Rp):
    phi = np.array([0., .5*np.pi, np.pi, 1.5*np.pi])
    return np.stack([Rp*np.cos(phi), Rp*np.sin(phi), np.zeros(4)], axis=1)

def tip_moment_from_tensions(q, Rp):
    r = tendon_offsets_Rp(Rp)
    M = np.zeros(3)
    for i in range(4):
        M += np.cross(r[i], q[i]*np.array([0.,0.,1.]))
    return M

def so3_log_vee(R):
    tr = np.clip((np.trace(R)-1.)/2., -1., 1.)
    th = math.acos(tr)
    if abs(th) < 1e-9:
        return np.zeros(3)
    return (th/(2.*math.sin(th))) * np.array([R[2,1]-R[1,2],
                                               R[0,2]-R[2,0],
                                               R[1,0]-R[0,1]])

def perturb_rotation(R, sig_rot):
    omega = sig_rot * np.random.randn(3)
    angle = np.linalg.norm(omega)
    if angle < 1e-14:
        return R.copy()
    ax = omega/angle
    K  = np.array([[0.,-ax[2],ax[1]],[ax[2],0.,-ax[0]],[-ax[1],ax[0],0.]])
    return (np.eye(3) + math.sin(angle)*K + (1.-math.cos(angle))*(K@K)) @ R

def integrate_planar_elastica(L, EI, Fx1, Fz1=0., kappa0=0., N=1500):
    s = np.linspace(0., L, N); ds = s[1]-s[0]
    th = np.zeros(N); kap = np.zeros(N)
    x  = np.zeros(N); z   = np.zeros(N)
    def deriv(y):
        t, k, xx, zz = y
        return np.array([k, (math.sin(t)*Fz1 - math.cos(t)*Fx1)/EI,
                         math.sin(t), math.cos(t)], float)
    y = np.array([0., kappa0, 0., 0.], float)
    for i in range(N-1):
        k1=deriv(y); k2=deriv(y+.5*ds*k1)
        k3=deriv(y+.5*ds*k2); k4=deriv(y+ds*k3)
        y += (ds/6.)*(k1+2*k2+2*k3+k4)
        th[i+1],kap[i+1],x[i+1],z[i+1] = y
    return {"s":s,"theta":th,"kappa":kap,"x":x,"z":z}

def shoot_kappa0_for_target_tip_kappa(L, EI, Fx1, Fz1, kappaL_target,
                                       N=1500, max_iter=60, tol=1e-10):
    def res(k0):
        sol = integrate_planar_elastica(L, EI, Fx1, Fz1, kappa0=k0, N=N)
        return sol["kappa"][-1] - kappaL_target, sol
    guess = float(kappaL_target)
    k0_a = 0.7*guess if guess else 0.
    k0_b = 1.3*guess if guess else 1e-6
    fa,sola = res(k0_a); fb,solb = res(k0_b)
    if abs(fa)<tol: return k0_a,sola
    if abs(fb)<tol: return k0_b,solb
    k_scale = max(abs(guess), 1e-4); step_limit = 50.*k_scale
    k_prev,f_prev = k0_a,fa
    k_curr,f_curr,sol_curr = k0_b,fb,solb
    for _ in range(max_iter):
        denom = f_curr-f_prev
        if abs(denom)<1e-14: denom=1e-14
        raw = f_curr*(k_curr-k_prev)/denom
        if not math.isfinite(raw): raw=step_limit
        raw = max(-step_limit, min(step_limit, raw))
        k_next = k_curr-raw
        f_next,sol_next = res(k_next)
        if abs(f_next)<tol: return k_next,sol_next
        k_prev,f_prev = k_curr,f_curr
        k_curr,f_curr,sol_curr = k_next,f_next,sol_next
    return k_curr,sol_curr

def gt_inplane_shape(L, E, r_bb, Rp, tensions, Fx1, Fz1,
                     lock_delta=False, delta_user=math.pi/4, N=1500):
    EI      = E * math.pi * r_bb**4 / 4.
    M_mag   = float(np.linalg.norm(tip_moment_from_tensions(tensions, Rp)[:2]))
    delta   = delta_user if lock_delta else delta_from_tensions(tensions)
    k0,sol  = shoot_kappa0_for_target_tip_kappa(L, EI, Fx1, Fz1, M_mag/EI, N=N)
    return sol["x"], sol["z"], delta, sol

def gt_tip_pose_base(sol, delta):
    R1b = Rz(-delta)
    return (R1b @ np.array([sol["x"][-1], 0., sol["z"][-1]]),
            R1b @ Ry(float(sol["theta"][-1])))

def kappa_poly(S, s, order):
    s = float(s)
    if order==0: return float(S[0])
    if order==1: return float(S[0]+S[1]*s)
    if order==2: return float(S[0]+S[1]*s+S[2]*s**2)
    raise ValueError("order must be 0,1,2")

def integrate_shape_pck(S, order, L, s_eval=None,
                        rtol=1e-10, atol=1e-12, method="DOP853"):
    _ODE_CALL_COUNT["n"] += 1
    def f(s, y):
        return [L*math.sin(y[2]), L*math.cos(y[2]), kappa_poly(S, s, order)]
    if s_eval is None: s_eval = np.linspace(0., 1., 600)
    sol = solve_ivp(f, (0.,1.), [0.,0.,0.], method=method,
                    t_eval=s_eval, rtol=rtol, atol=atol,
                    dense_output=False, max_step=1e-2)
    if not sol.success: raise RuntimeError(f"solve_ivp: {sol.message}")
    return sol.t, sol.y[0], sol.y[1], sol.y[2]

def predict_tip_pose_base(S_modal, delta, order, L):
    # The reduced estimator pose uses Rz(-delta) @ Ry(theta); reported
    # orientation metrics use the manuscript frame Rz(-delta) @ Ry(theta) @
    # Rz(delta). This is an axial roll/frame-convention difference and does
    # not affect the centerline or tangent in the planar shape-force simulation.
    _, x1, z1, th1 = integrate_shape_pck(S_modal, order, L,
                                          s_eval=np.array([0.,1.]))
    R1b = Rz(-delta)
    return (R1b @ np.array([float(x1[-1]), 0., float(z1[-1])]),
            R1b @ Ry(float(th1[-1])))

def reconstruct_curve_base(S_modal, delta, order, L, Nsamp=300):
    s_eval = np.linspace(0., 1., Nsamp)
    _, x1, z1, th1 = integrate_shape_pck(S_modal, order, L, s_eval=s_eval)
    R1b = Rz(-delta)
    pb  = R1b @ np.vstack([x1, np.zeros_like(x1), z1])
    return pb[0], pb[1], pb[2], th1, s_eval

def pack_state(S_modal, delta):
    return np.append(np.asarray(S_modal, float), float(delta))

def unpack_state(state, order):
    return state[:order+1], float(state[order+1])

def residual_tip_6d(state, order, p_meas, R_meas, L, wp, wR, reg=0.):
    S_modal, delta = unpack_state(state, order)
    p_pred, R_pred = predict_tip_pose_base(S_modal, delta, order, L)
    r = np.hstack([wp*(p_pred-p_meas), wR*so3_log_vee(R_pred.T@R_meas)])
    if reg>0. and order>=1:
        r = np.hstack([r, reg*S_modal[1:]])
    return r

# def estimate_pck_6d(order, state0, p_meas, R_meas, L, wp, wR,
#                     reg=0., delta_bounds=None):
#     rfun   = lambda st: residual_tip_6d(st,order,p_meas,R_meas,L,wp,wR,reg)
#     state0 = np.asarray(state0, float)
#     if delta_bounds is not None:
#         lo = np.full(len(state0), -np.inf)
#         hi = np.full(len(state0),  np.inf)
#         lo[-1]=delta_bounds[0]; hi[-1]=delta_bounds[1]
#         state0 = np.minimum(np.maximum(state0, lo), hi)
#         res = least_squares(rfun, state0, method='dogbox', bounds=(lo,hi),
#                             xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=1000)
#     else:
#         res = least_squares(rfun, state0, method='lm',
#                             xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=800)
#     return res.x, bool(res.success), float(np.linalg.norm(res.fun))
def estimate_pck_6d(order, state0, p_meas, R_meas, L, wp, wR,
                    reg=0., delta_bounds=None):
    rfun = lambda st: residual_tip_6d(st, order, p_meas, R_meas, L, wp, wR, reg)
    state0 = np.asarray(state0, float)

    t0 = time.perf_counter()

    if delta_bounds is not None:
        lo = np.full(len(state0), -np.inf)
        hi = np.full(len(state0),  np.inf)
        lo[-1] = delta_bounds[0]
        hi[-1] = delta_bounds[1]
        state0 = np.minimum(np.maximum(state0, lo), hi)

        res = least_squares(
            rfun, state0,
            method='dogbox',
            bounds=(lo, hi),
            xtol=1e-10, ftol=1e-10, gtol=1e-10,
            max_nfev=1000
        )
    else:
        res = least_squares(
            rfun, state0,
            method='lm',
            xtol=1e-12, ftol=1e-12, gtol=1e-12,
            max_nfev=800
        )

    dt_ms = 1e3 * (time.perf_counter() - t0)

    # accumulate timing stats by polynomial order
    if order in PCK_SOLVE_STATS:
        PCK_SOLVE_STATS[order]["time_ms"].append(float(dt_ms))
        PCK_SOLVE_STATS[order]["nfev"].append(int(res.nfev))
        if bool(res.success):
            PCK_SOLVE_STATS[order]["success"] += 1
        else:
            PCK_SOLVE_STATS[order]["fail"] += 1

    # preserve original API: return exactly 3 values
    return res.x, bool(res.success), float(np.linalg.norm(res.fun))

def print_pck_solve_timing_summary():
    print("\n=== Shape-estimation timing summary ===")
    keys = [0, 1, 2, "0B", "1B", "2B"]
    labels = {0:"PCK0 (no-jac)", 1:"PCK1 (no-jac)", 2:"PCK2 (no-jac)",
              "0B":"PCK0-jacB", "1B":"PCK1-jacB", "2B":"PCK2-jacB"}
    for key in keys:
        stats = PCK_SOLVE_STATS[key]
        if len(stats["time_ms"]) == 0:
            continue
        t = np.asarray(stats["time_ms"], dtype=float)
        n = np.asarray(stats["nfev"], dtype=float)
        print(
            f"{labels[key]:20s}: "
            f"N={len(t):3d}, "
            f"time = {t.mean():.3f} +/- {t.std(ddof=0):.3f} ms, "
            f"nfev = {n.mean():.2f} +/- {n.std(ddof=0):.2f}, "
            f"ok={stats['success']} fail={stats['fail']}"
        )


# ─────────────────────────────────────────────────────────────────────────────
#  RESIDUAL AND JACOBIAN FUNCTIONS FOR VARIANTS A AND B
# ─────────────────────────────────────────────────────────────────────────────

def _jac_B(state, order, p_meas, R_meas, L, wp, wR, reg=0.,
           _cache=None):
    """
    Analytic Jacobian for Version B (current SO(3) geodesic residual).

    Residual: r_omega = wR * Log(R_pred^T R_meas)^vee

    Chain-rule derivation:
      Let M = R_pred^T R_meas,  xi = Log(M)^vee
      dM/d(state_i)  = (dR_pred/d state_i)^T R_meas  =  -Omega_i^ M
      (M^T dM/d state_i)^vee  =  -M^T Omega_i  =  -R_meas^T R_pred Omega_i
      d xi / d state_i  =  J_r^{-1}(xi) * (-R_meas^T R_pred Omega_i)

    Full orientation Jacobian (3 × n_state):
      Jo = -wR * J_r^{-1}(xi) @ (R_meas^T @ R_pred) @ Omega

    Sign/convention notes:
      - Uses the RIGHT Jacobian J_r (body velocity, right-trivialized).
      - The leading minus sign comes from R_pred appearing inverted in M.
      - If you accidentally use J_l (left Jacobian) or drop the minus, the
        Jacobian will be wrong by a sign and/or a similarity transform.
    """
    S_modal, delta = unpack_state(state, order)

    if _cache is not None and _cache.get('theta_tip') is not None:
        theta_tip = _cache['theta_tip']
        R_pred    = _cache['R_pred']
    else:
        _, _, theta_tip = tip_state_fast(S_modal, order, L)
        R_pred = Rz(-delta) @ Ry(theta_tip)

    # Position Jacobian (3 × n_state) — uses same GL nodes, no extra trig
    Jp = wp * build_JpS_fast(S_modal, L, delta, order)

    # Orientation Jacobian (3 × n_state) — Version B
    xi     = so3_log_vee(R_pred.T @ R_meas)
    Jr_inv = so3_right_jac_inv(xi)
    Omega  = build_JomegaS_body(theta_tip, order)
    Jo = -wR * (Jr_inv @ (R_meas.T @ R_pred) @ Omega)

    J = np.vstack([Jp, Jo])
    if reg > 0. and order >= 1:
        J = np.vstack([J, reg * _reg_jac_rows(order)])
    return J


def estimate_pck_6d_jac(order, state0, p_meas, R_meas, L, wp, wR,
                        reg=0., delta_bounds=None):
    """
    Jacobian-B solver: SO(3) geodesic residual + analytic Jacobian.

    Residual (same formula as estimate_pck_6d):
        r = [wp*(p_pred - p_meas),  wR*Log(R_pred^T R_meas)^vee]

    The tip state is computed via GL quadrature (tip_state_fast) instead of
    solve_ivp, eliminating ~130× the RHS evaluations per residual call.
    The analytic Jacobian (_jac_B) is then free: it reuses theta_tip from the
    cache and costs only GL-quadrature arrays + O(1) linear algebra.

    Net effect vs estimate_pck_6d (no-jac):
        ODE calls:  ~28 × 5 = 140  →  ~6 × 0 = 0   (cache always hits)
        GL calls:   0               →  ~6              (microseconds each)
    """
    state0 = np.asarray(state0, float)
    cache  = {'theta_tip': None, 'R_pred': None, 'state': None}

    def rfun(st):
        S_modal, delta = unpack_state(st, order)
        x_tip, z_tip, theta_tip = tip_state_fast(S_modal, order, L)
        R1b    = Rz(-delta)
        p_pred = R1b @ np.array([x_tip, 0., z_tip])
        R_pred = R1b @ Ry(theta_tip)
        cache['theta_tip'] = theta_tip
        cache['R_pred']    = R_pred
        cache['state']     = st.copy()
        r = np.hstack([wp * (p_pred - p_meas),
                       wR * so3_log_vee(R_pred.T @ R_meas)])
        if reg > 0. and order >= 1:
            r = np.hstack([r, reg * S_modal[1:]])
        return r

    def jfun(st):
        if cache['state'] is None or not np.allclose(st, cache['state']):
            rfun(st)
        return _jac_B(st, order, p_meas, R_meas, L, wp, wR, reg,
                      _cache=cache)

    t0 = time.perf_counter()

    if delta_bounds is not None:
        lo = np.full(len(state0), -np.inf)
        hi = np.full(len(state0),  np.inf)
        lo[-1] = delta_bounds[0]; hi[-1] = delta_bounds[1]
        state0 = np.minimum(np.maximum(state0, lo), hi)
        res = least_squares(rfun, state0, jac=jfun,
                            method='dogbox', bounds=(lo, hi),
                            xtol=1e-10, ftol=1e-10, gtol=1e-10,
                            max_nfev=1000)
    else:
        res = least_squares(rfun, state0, jac=jfun,
                            method='lm',
                            xtol=1e-12, ftol=1e-12, gtol=1e-12,
                            max_nfev=800)

    dt_ms = 1e3 * (time.perf_counter() - t0)

    stat_key = f"{order}B"
    if stat_key in PCK_SOLVE_STATS:
        PCK_SOLVE_STATS[stat_key]["time_ms"].append(float(dt_ms))
        PCK_SOLVE_STATS[stat_key]["nfev"].append(int(res.nfev))
        if bool(res.success):
            PCK_SOLVE_STATS[stat_key]["success"] += 1
        else:
            PCK_SOLVE_STATS[stat_key]["fail"] += 1

    return res.x, bool(res.success), float(np.linalg.norm(res.fun))

def estimate_pck_6d_selected(order, state0, p_meas, R_meas, L, wp, wR,
                             reg=0., delta_bounds=None,
                             jacobian="semi-analytic"):
    """
    Select the shape-estimation backend.

    "semi-analytic" uses the fast quadrature forward model and analytic
    residual Jacobian. "finite-difference" and "none" both preserve the
    previous public-script behavior: SciPy least_squares receives no explicit
    Jacobian and computes its internal finite-difference approximation.
    """
    if jacobian == "semi-analytic":
        return estimate_pck_6d_jac(
            order, state0, p_meas, R_meas, L, wp, wR, reg, delta_bounds)
    if jacobian in ("finite-difference", "none"):
        return estimate_pck_6d(
            order, state0, p_meas, R_meas, L, wp, wR, reg, delta_bounds)
    raise ValueError(f"Unsupported jacobian mode: {jacobian}")

def theta_poly_pw(S, s):
    s = np.asarray(s)
    m0=S[0]; m1=(S[1] if len(S)>1 else 0.); m2=(S[2] if len(S)>2 else 0.)
    return m0*s + .5*m1*s**2 + (1./3.)*m2*s**3

def grad_U(S, E, I, L):
    m0=S[0]; m1=(S[1] if len(S)>1 else 0.); m2=(S[2] if len(S)>2 else 0.)
    return (E*I/L)*np.array([m0+.5*m1+(1./3.)*m2,
                              .5*m0+(1./3.)*m1+.25*m2,
                              (1./3.)*m0+.25*m1+.2*m2, 0.], float)

def build_JpS(S, L, delta, n_int=400):
    s=np.linspace(0.,1.,n_int); th=theta_poly_pw(S,s)
    ct,st=np.cos(th),np.sin(th)
    X=L*np.trapz(st,s)
    def col_p(dth):
        return L*np.array([np.trapz(ct*dth,s), 0.,
                            np.trapz(-st*dth,s)])
    R=Rz(-delta)
    return np.column_stack([R@col_p(s), R@col_p(.5*s**2),
                             R@col_p((1./3.)*s**3),
                             R@np.array([0.,-X,0.])])

def build_JqS(S, Rp, delta):
    th_end=(S[0]+.5*(S[1] if len(S)>1 else 0.)
            +(1./3.)*(S[2] if len(S)>2 else 0.))
    phi=np.array([0.,.5*np.pi,np.pi,1.5*np.pi],float)
    sig=phi+delta; c=np.cos(sig); s=np.sin(sig)
    J=np.zeros((4,4),float)
    J[:,0]=Rp*c; J[:,1]=.5*Rp*c; J[:,2]=(1./3.)*Rp*c; J[:,3]=-Rp*th_end*s
    return J

# ─────────────────────────────────────────────────────────────────────────────
#  FAST TIP-STATE  (Gauss-Legendre quadrature — replaces solve_ivp in estimator)
# ─────────────────────────────────────────────────────────────────────────────
#
#  The ODE for the estimator only ever needs the TIP values (s=1):
#    theta(s) = S[0]*s + S[1]/2*s^2 + S[2]/3*s^3   (analytic — no ODE needed)
#    x(1)     = L * integral_0^1  sin(theta(s)) ds
#    z(1)     = L * integral_0^1  cos(theta(s)) ds
#
#  Both integrals are computed with 20-point Gauss-Legendre quadrature on [0,1].
#  20 GL points achieve ~machine precision for smooth trig integrands, and the
#  entire computation costs ~20 trig evaluations instead of the ~1300 ODE RHS
#  evaluations that solve_ivp DOP853 uses at its default settings.
#
#  The same GL nodes are reused in build_JpS_fast for the position Jacobian,
#  so rfun and jfun at the same state share a single theta(s) evaluation.

_GL_N = 20
_gl_nodes_raw, _gl_weights_raw = np.polynomial.legendre.leggauss(_GL_N)
_GL_S = 0.5 * (_gl_nodes_raw + 1.0)   # transform nodes  [-1,1] → [0,1]
_GL_W = 0.5 * _gl_weights_raw          # scale weights accordingly


def tip_state_fast(S, order, L):
    """
    Compute tip state (x_tip, z_tip, theta_tip) using GL quadrature.
    Replaces integrate_shape_pck(…, s_eval=[0,1]) in the estimator hot path.
    No ODE call — entirely analytic + quadrature.
    """
    th   = theta_poly_pw(S, _GL_S)          # analytic theta at GL nodes
    x_tip = float(L * np.dot(_GL_W, np.sin(th)))
    z_tip = float(L * np.dot(_GL_W, np.cos(th)))
    # theta at s=1 is just the integral of kappa from 0 to 1:
    theta_tip = float(S[0]
                      + (S[1] if len(S) > 1 else 0.) * 0.5
                      + (S[2] if len(S) > 2 else 0.) / 3.0)
    return x_tip, z_tip, theta_tip


def build_JpS_fast(S, L, delta, order):
    """
    Position Jacobian w.r.t. state = [S[0], ..., S[order], delta].
    Shape: (3, order+2).

    Uses the same GL nodes as tip_state_fast — no extra trig evaluations
    when called right after tip_state_fast at the same S.

    Columns k=0..order:  dP/dS[k] = R @ [L*int(cos(th)*s^k/(k+1)), 0, -L*int(sin(th)*s^k/(k+1))]
    Last column:         dP/ddelta = R @ [0, -X, 0]   where X = L*int(sin(th))
    """
    th = theta_poly_pw(S, _GL_S)
    ct, st = np.cos(th), np.sin(th)
    X = float(L * np.dot(_GL_W, st))

    def col_p(dth_ds):
        return L * np.array([float(np.dot(_GL_W, ct * dth_ds)),
                              0.,
                              float(np.dot(_GL_W, -st * dth_ds))])

    R = Rz(-delta)
    # dtheta/dS[k] at arc s = s^(k+1)/(k+1) evaluated at GL nodes gives
    # the per-node sensitivity: [s, s^2/2, s^3/3] for k=0,1,2
    dth_cols = [_GL_S, 0.5 * _GL_S**2, (1./3.) * _GL_S**3]
    cols = [R @ col_p(dth_cols[k]) for k in range(order + 1)]
    cols.append(R @ np.array([0., -X, 0.]))
    return np.column_stack(cols)   # (3, order+2)


# ─────────────────────────────────────────────────────────────────────────────
#  ANALYTIC JACOBIAN HELPERS  (jac-B only)
# ─────────────────────────────────────────────────────────────────────────────

def skew(v):
    """3×3 skew-symmetric matrix for v ∈ ℝ³."""
    return np.array([[ 0.,   -v[2],  v[1]],
                     [ v[2],  0.,   -v[0]],
                     [-v[1],  v[0],  0.  ]])

def so3_right_jac_inv(xi):
    """
    Inverse right Jacobian of SO(3), 3×3.

    For a smooth R(t) on SO(3):
        d/dt Log(R(t))^vee = J_r^{-1}(Log(R)^vee) * (R^T dR/dt)^vee

    Closed form:
        J_r^{-1}(xi) = I + (1/2) xi^  + c2 * (xi^)^2
        c2 = 1/||xi||^2 - (1 + cos||xi||) / (2 * ||xi|| * sin||xi||)

    Falls back to  I + (1/2) xi^  for ||xi|| < 1e-8.
    """
    th = np.linalg.norm(xi)
    K = skew(xi)
    if th < 1e-8:
        return np.eye(3) + 0.5 * K
    c2 = 1.0/th**2 - (1.0 + math.cos(th)) / (2.0 * th * math.sin(th))
    return np.eye(3) + 0.5 * K + c2 * (K @ K)

def build_JpS_order(S_modal, L, delta, order, n_int=400):
    """
    Position Jacobian w.r.t. state = [S[0], ..., S[order], delta].
    Shape: (3, order+2).

    Reuses build_JpS (which always returns 4 cols: S[0..2] + delta),
    then selects the order+1 shape columns plus the delta column.
    """
    full = build_JpS(S_modal, L, delta, n_int)          # 3×4
    idx  = list(range(order + 1)) + [3]                  # e.g. [0,3] / [0,1,3] / [0,1,2,3]
    return full[:, idx]                                   # 3×(order+2)

def build_JomegaS_body(theta_tip, order):
    """
    Body angular velocity matrix Omega, shape (3, order+2).

    Definition:
        Omega[:, k] = (R_pred^T  dR_pred / d(state_k))^vee

    where R_pred = Rz(-delta) @ Ry(theta_tip).

    For S[k]  (k = 0..order):
        dR_pred/dS[k] = R_pred @ e_y^  *  dtheta_tip/dS[k]
        => Omega[:, k] = e_y * (1/(k+1))          [0, 1/(k+1), 0]^T

        (because theta_tip = S[0] + S[1]/2 + S[2]/3  over s in [0,1])

    For delta:
        dRz(-delta)/ddelta = -Rz(-delta) @ e_z^
        => (R_pred^T dR_pred/ddelta)^vee = [sin(theta_tip), 0, -cos(theta_tip)]^T

    Sign check:
        Ry(-theta) @ e_z = [-sin(theta), 0, cos(theta)]^T
        so -(Ry(-theta) e_z) = [sin(theta), 0, -cos(theta)]^T  ✓
    """
    n = order + 2
    Omega = np.zeros((3, n))
    for k in range(order + 1):
        Omega[1, k] = 1.0 / (k + 1)
    Omega[:, order + 1] = np.array([math.sin(theta_tip), 0.0, -math.cos(theta_tip)])
    return Omega

def _reg_jac_rows(order):
    """
    Jacobian of the regularization residual  reg * S_modal[1:]  w.r.t. state.
    Shape: (order, order+2).  The factor 'reg' is applied by the caller.
    Only non-trivial for order >= 1.
    """
    n_state = order + 2
    Jr = np.zeros((order, n_state))
    for i in range(order):
        Jr[i, i + 1] = 1.0
    return Jr

def pinv_svd(A, rtol=1e-5):
    U,s,Vt=np.linalg.svd(A, full_matrices=False)
    if s.size==0: return np.zeros_like(A.T),(U,s,Vt,0.)
    tol=rtol*(s[0] if s.size>0 else 1.)
    inv_s = np.zeros_like(s)
    keep = s > tol
    inv_s[keep] = 1.0 / s[keep]
    return (Vt.T*inv_s)@U.T,(U,s,Vt,tol)

def build_WB_F0B(delta, eps_inplane=1e-6, lam_perp=1e6, lam_M=1e6):
    R=Rz(-delta); T=blkdiag(R,R); Tt=blkdiag(R.T,R.T)
    W1=np.diag([eps_inplane,lam_perp,eps_inplane,lam_M,lam_M,lam_M])
    return Tt@W1@T, T@np.zeros(6)

def solve_wrench_vw_6d(S, E, I, L, Rp, tau_4, delta,
                        eps_inplane=1e-6, lam_perp=1e6, lam_M=1e6,
                        rtol_pinv=1e-5):
    S=np.asarray(S,float).ravel(); tau=np.asarray(tau_4,float).reshape(4,)
    JpS=build_JpS(S,L,delta); JqS=build_JqS(S,Rp,delta)
    gU=grad_U(S,E,I,L).reshape(4,)
    JxS6=np.vstack([JpS,np.zeros((3,4))])
    A=JxS6.T; b=gU-(JqS.T@tau)
    al=1./L
    S6=np.diag([1,1,1,al,al,al]); Sinv=np.diag([1,1,1,1/al,1/al,1/al])
    W_B,F0_B=build_WB_F0B(delta,eps_inplane,lam_perp,lam_M)
    A_s=A@np.linalg.inv(S6); F0_t=S6@F0_B
    W_t=np.linalg.inv(S6).T@W_B@np.linalg.inv(S6)
    Aplus,(U,s,Vt,tol)=pinv_svd(A_s,rtol=rtol_pinv)
    Fp_t=Aplus@b; r=int(np.sum(s>tol))
    N_ns=Vt.T[:,r:] if r<Vt.T.shape[0] else np.zeros((6,0))
    if N_ns.shape[1]>0:
        Om=N_ns.T@W_t@N_ns; Omp,_=pinv_svd(Om,rtol=rtol_pinv)
        F_t=Fp_t+N_ns@(Omp@(N_ns.T@W_t@(F0_t-Fp_t)))
    else:
        F_t=Fp_t
    return Sinv@F_t

def solve_wrench_vw_plane2(S, E, I, L, Rp, tau_4, delta, lam=0.):
    S=np.asarray(S,float).ravel(); tau=np.asarray(tau_4,float).reshape(4,)
    JpS=build_JpS(S,L,delta); JqS=build_JqS(S,Rp,delta)
    gU=grad_U(S,E,I,L).reshape(4,)
    Bx=np.array([math.cos(-delta),math.sin(-delta),0.],float)
    Bz=np.array([0.,0.,1.],float)
    A=np.column_stack([JpS.T@Bx,JpS.T@Bz])
    rhs=gU-(JqS.T@tau)
    if lam>0:
        sol,*_=np.linalg.lstsq(
            np.vstack([A,math.sqrt(lam)*np.eye(2)]),
            np.hstack([rhs,np.zeros(2)]),rcond=None)
    else:
        sol,*_=np.linalg.lstsq(A,rhs,rcond=None)
    return float(sol[0]),float(sol[1])

def _sample_noisy_tension(tau_true, sig_tau, bias_tau, scale_tau):
    tau_true=np.asarray(tau_true,float).reshape(4,)
    b_t=(np.full(4,bias_tau,float) if abs(bias_tau)>1e-12
         else np.random.uniform(-.05,.05,size=4))
    eps=np.random.normal(0.,scale_tau,size=4) if abs(scale_tau)>0 else 0.
    return np.clip((1.+eps)*tau_true+b_t
                   +np.random.normal(0.,sig_tau,size=4), 0., None)

def interp_gt_on_unit_s(sol_gt, L, s_eval_unit):
    sn=sol_gt["s"]/L
    return (np.interp(s_eval_unit,sn,sol_gt["x"]),
            np.interp(s_eval_unit,sn,sol_gt["z"]),
            np.interp(s_eval_unit,sn,sol_gt["theta"]))

# def shape_metrics_base(S_modal, delta_est, order, L, sol_gt, delta_gt, Ns=200):
#     """
#     Returns (tip_pos_mm, tip_rot_deg, shape_pos_mm, shape_rot_deg).
#     Orientation errors use the SO(3) geodesic distance on R = Rz(-delta)@Ry(theta).
#     All orientation outputs are in DEGREES (×180/π applied here; do NOT convert again).
#     """
#     s_eval=np.linspace(0.,1.,Ns)
#     _,xh,zh,thh=integrate_shape_pck(S_modal,order,L,s_eval=s_eval)
#     Re=Rz(-delta_est); Rg=Rz(-delta_gt)
#     pe=Re@np.vstack([xh,np.zeros_like(xh),zh])
#     xg,zg,thg=interp_gt_on_unit_s(sol_gt,L,s_eval)
#     pg=Rg@np.vstack([xg,np.zeros_like(xg),zg])
#     tip_pos_mm=1e3*float(np.linalg.norm(pe[:,-1]-pg[:,-1]))
#     # SO(3) geodesic at tip — result is in degrees
#     tip_rot_deg=float(np.linalg.norm(
#         so3_log_vee((Re@Ry(float(thh[-1]))).T@(Rg@Ry(float(thg[-1]))))))*180./math.pi
#     shape_pos_mm=1e3*float(np.mean(np.linalg.norm(pe-pg,axis=0)))
#     # SO(3) geodesic averaged along arc — result is in degrees
#     rot_errs=[np.linalg.norm(so3_log_vee(
#                   (Re@Ry(float(thh[i]))).T@(Rg@Ry(float(thg[i])))))
#               for i in range(Ns)]
#     shape_rot_deg=float(np.mean(rot_errs))*180./math.pi
#     return tip_pos_mm, tip_rot_deg, shape_pos_mm, shape_rot_deg
def R_bg(delta, theta):
    """
    Orientation of frame {g} with respect to frame {b}:
    R_bg = Rz(-delta) @ Ry(theta) @ Rz(delta)
    """
    return Rz(float(-delta)) @ Ry(float(theta)) @ Rz(float(delta))

def shape_metrics_base(S_modal, delta_est, order, L, sol_gt, delta_gt, Ns=200):
    """
    Returns (tip_pos_mm, tip_rot_deg, shape_pos_mm, shape_rot_deg).
    Orientation errors use the SO(3) geodesic distance on
    R_bg(s) = Rz(-delta) @ Ry(theta(s)) @ Rz(delta).
    All orientation outputs are in DEGREES.
    """
    s_eval = np.linspace(0., 1., Ns)

    # estimated planar shape in frame {1}
    _, xh, zh, thh = integrate_shape_pck(S_modal, order, L, s_eval=s_eval)

    # ground truth planar shape in frame {1}
    xg, zg, thg = interp_gt_on_unit_s(sol_gt, L, s_eval)

    # positions in frame {b}  (unchanged)
    Re = Rz(-delta_est)
    Rg = Rz(-delta_gt)
    pe = Re @ np.vstack([xh, np.zeros_like(xh), zh])
    pg = Rg @ np.vstack([xg, np.zeros_like(xg), zg])

    tip_pos_mm = 1e3 * float(np.linalg.norm(pe[:, -1] - pg[:, -1]))
    shape_pos_mm = 1e3 * float(np.mean(np.linalg.norm(pe - pg, axis=0)))

    # full orientation of frame {g} w.r.t. {b}
    R_tip_est = R_bg(delta_est, thh[-1])
    R_tip_gt  = R_bg(delta_gt,  thg[-1])

    tip_rot_deg = np.degrees(float(np.linalg.norm(
        so3_log_vee(R_tip_gt.T @ R_tip_est)
    )))

    rot_errs = []
    for i in range(Ns):
        R_est_i = R_bg(delta_est, thh[i])
        R_gt_i  = R_bg(delta_gt,  thg[i])
        rot_errs.append(np.linalg.norm(
            so3_log_vee(R_gt_i.T @ R_est_i)
        ))

    shape_rot_deg = np.degrees(float(np.mean(rot_errs)))

    return tip_pos_mm, tip_rot_deg, shape_pos_mm, shape_rot_deg

# ─────────────────────────────────────────────────────────────────────────────
#  JACOBIAN BENCHMARK — standalone comparison of no-jac vs A vs B
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_jacobian_variants(order, p_meas, R_meas, L, wp, wR,
                                 reg=0., delta_bounds=None,
                                 state0=None, NRUNS=20):
    """
    Benchmark no-jac vs jac-B on a single fixed problem.

    Returns dict with keys 'no_jac' and 'jac_B', each containing
    {'times_ms', 'nfevs', 'mean_ms', 'std_ms', 'mean_nfev'}.
    """
    if state0 is None:
        th_guess = m0_from_tip_position(p_meas,
                       delta_from_tensions(np.zeros(4)) if order > 0 else 0.)
        S0 = [th_guess] + [0.] * order
        state0 = pack_state(S0, 0.)
    state0 = np.asarray(state0, float)

    results = {}

    for label, solver_fn in [
        ('no_jac', lambda st: estimate_pck_6d(
            order, st, p_meas, R_meas, L, wp, wR, reg, delta_bounds)),
        ('jac_B',  lambda st: estimate_pck_6d_jac(
            order, st, p_meas, R_meas, L, wp, wR, reg, delta_bounds)),
    ]:
        times = []
        for _ in range(NRUNS):
            reset_ode_counter()
            t0 = time.perf_counter()
            solver_fn(state0.copy())
            times.append(1e3 * (time.perf_counter() - t0))
        stat_key = order if label == 'no_jac' else f"{order}B"
        nfevs = PCK_SOLVE_STATS[stat_key]["nfev"][-NRUNS:]
        t_arr = np.asarray(times, float)
        n_arr = np.asarray(nfevs, float)
        results[label] = dict(
            times_ms=t_arr, nfevs=n_arr,
            mean_ms=float(t_arr.mean()), std_ms=float(t_arr.std()),
            mean_nfev=float(n_arr.mean()),
        )

    print(f"\n=== benchmark  order={order}  NRUNS={NRUNS} ===")
    for lbl, d in results.items():
        print(f"  {lbl:8s}: {d['mean_ms']:7.2f} +/- {d['std_ms']:6.2f} ms, "
              f"nfev = {d['mean_nfev']:.1f}")
    speedup = results['no_jac']['mean_ms'] / max(results['jac_B']['mean_ms'], 1e-9)
    print(f"  speedup jac_B vs no_jac: {speedup:.2f}x")

    return results


# ─────────────────────────────────────────────────────────────────────────────
#  SIMULATION RUNNER  — returns data dict, does NOT plot
# ─────────────────────────────────────────────────────────────────────────────

def run_one_case(Fx1, Fz1, L, E, r_bb, Rp, tensions,
                 NTRIALS, sig_x, sig_z, sig_th, sig_y,
                 wp, wR, reg, delta_bounds,
                 lock_delta, delta_user,
                 sig_tau, bias_tau, scale_tau,
                 shape_N=200, collect_forces=True, solver="full6d",
                 eps_inplane=1e-6, lam_perp=1e6, lam_M=1e6, rtol_pinv=1e-5,
                 jac_compare=False, jacobian="semi-analytic"):
    """
    Simulate NTRIALS noisy observations for one (Fx1, Fz1) configuration.
    Returns a rich result dict consumed by all three panel-drawing helpers.
    """
    x_gt1, z_gt1, delta_gt, sol = gt_inplane_shape(
        L, E, r_bb, Rp, tensions, Fx1, Fz1, lock_delta, delta_user)
    p_b_gt, R_b_gt = gt_tip_pose_base(sol, delta_gt)

    R1b    = Rz(-delta_gt)
    p_gt_b = R1b @ np.vstack([x_gt1, np.zeros_like(x_gt1), z_gt1])
    Fgt_B  = np.hstack([R1b @ np.array([Fx1,0.,Fz1]), np.zeros(3)])

    delta_init = delta_gt if lock_delta else delta_from_tensions(tensions)
    I_bb = math.pi * r_bb**4 / 4.

    ts0,ts1,ts2 = [],[],[]
    ok0,ok1,ok2 = [],[],[]
    rn0,rn1,rn2 = [],[],[]
    tF0,tF1,tF2 = [],[],[]

    for _ in range(NTRIALS):
        p_n = p_b_gt + np.array([sig_x*np.random.randn(),
                                  sig_y*np.random.randn(),
                                  sig_z*np.random.randn()])
        R_n = perturb_rotation(R_b_gt, sig_th)

        th0 = m0_from_tip_position(p_n, delta_init)
        s0,o0,r0 = estimate_pck_6d_selected(
            0, pack_state([th0],delta_init),
            p_n,R_n,L,wp,wR,reg,delta_bounds,jacobian)
        ts0.append(s0); ok0.append(o0); rn0.append(r0)

        Sm0w,d0w = unpack_state(s0,0)
        s1,o1,r1 = estimate_pck_6d_selected(
            1, pack_state([Sm0w[0],0.],d0w),
            p_n,R_n,L,wp,wR,reg,delta_bounds,jacobian)
        ts1.append(s1); ok1.append(o1); rn1.append(r1)

        Sm1w,d1w = unpack_state(s1,1)
        s2,o2,r2 = estimate_pck_6d_selected(
            2, pack_state([Sm1w[0],Sm1w[1],0.],d1w),
            p_n,R_n,L,wp,wR,reg,delta_bounds,jacobian)
        ts2.append(s2); ok2.append(o2); rn2.append(r2)

        if jac_compare:
            # Run the alternate PCK2 backend using the same warm-start.
            alt_mode = "none" if jacobian == "semi-analytic" else "semi-analytic"
            estimate_pck_6d_selected(
                2, pack_state([Sm1w[0],Sm1w[1],0.],d1w),
                p_n,R_n,L,wp,wR,reg,delta_bounds,alt_mode)

        if collect_forces:
            tau_m = _sample_noisy_tension(tensions, sig_tau, bias_tau, scale_tau)
            Sm0t,d0t = unpack_state(s0,0)
            Sm1t,d1t = unpack_state(s1,1)
            Sm2t,d2t = unpack_state(s2,2)
            S0e = np.array([Sm0t[0],0.,0.,d0t],float)
            S1e = np.array([Sm1t[0],Sm1t[1],0.,d1t],float)
            S2e = np.array([Sm2t[0],Sm2t[1],Sm2t[2],d2t],float)
            if solver=="plane2":
                fx0,fz0=solve_wrench_vw_plane2(S0e,E,I_bb,L,Rp,tau_m,d0t)
                fx1,fz1=solve_wrench_vw_plane2(S1e,E,I_bb,L,Rp,tau_m,d1t)
                fx2,fz2=solve_wrench_vw_plane2(S2e,E,I_bb,L,Rp,tau_m,d2t)
                tF0.append(np.hstack([Rz(-d0t)@np.array([fx0,0.,fz0]),np.zeros(3)]))
                tF1.append(np.hstack([Rz(-d1t)@np.array([fx1,0.,fz1]),np.zeros(3)]))
                tF2.append(np.hstack([Rz(-d2t)@np.array([fx2,0.,fz2]),np.zeros(3)]))
            else:
                tF0.append(solve_wrench_vw_6d(S0e,E,I_bb,L,Rp,tau_m,d0t,
                                               eps_inplane,lam_perp,lam_M,rtol_pinv))
                tF1.append(solve_wrench_vw_6d(S1e,E,I_bb,L,Rp,tau_m,d1t,
                                               eps_inplane,lam_perp,lam_M,rtol_pinv))
                tF2.append(solve_wrench_vw_6d(S2e,E,I_bb,L,Rp,tau_m,d2t,
                                               eps_inplane,lam_perp,lam_M,rtol_pinv))

    S0m=mean_states_with_delta(ts0,0)
    S1m=mean_states_with_delta(ts1,1)
    S2m=mean_states_with_delta(ts2,2)
    Sm0,de0=unpack_state(S0m,0)
    Sm1,de1=unpack_state(S1m,1)
    Sm2,de2=unpack_state(S2m,2)

    t0p,t0r,s0p,s0r=shape_metrics_base(Sm0,de0,0,L,sol,delta_gt,Ns=shape_N)
    t1p,t1r,s1p,s1r=shape_metrics_base(Sm1,de1,1,L,sol,delta_gt,Ns=shape_N)
    t2p,t2r,s2p,s2r=shape_metrics_base(Sm2,de2,2,L,sol,delta_gt,Ns=shape_N)

    sn = np.linspace(0.,1.,200)
    kgt  = np.interp(sn, sol["s"]/L, sol["kappa"])
    kp0  = np.array([kappa_poly(Sm0,s,0) for s in sn])
    kp1  = np.array([kappa_poly(Sm1,s,1) for s in sn])
    kp2  = np.array([kappa_poly(Sm2,s,2) for s in sn])

    F_results = {}
    if collect_forces and tF0:
        F0a=np.vstack(tF0); F1a=np.vstack(tF1); F2a=np.vstack(tF2)
        F_results = {
            "F0_mu":np.mean(F0a,axis=0),"F0_sd":np.std(F0a,axis=0),
            "F1_mu":np.mean(F1a,axis=0),"F1_sd":np.std(F1a,axis=0),
            "F2_mu":np.mean(F2a,axis=0),"F2_sd":np.std(F2a,axis=0),
        }

    return dict(
        Fx1=Fx1, Fz1=Fz1, L=L,
        delta_gt=delta_gt, sol_gt=sol,
        p_b_gt=p_b_gt, R_b_gt=R_b_gt,
        p_gt_b=p_gt_b,
        Fgt_B=Fgt_B,
        Sm0=Sm0, de0=de0, S0m=S0m,
        Sm1=Sm1, de1=de1, S1m=S1m,
        Sm2=Sm2, de2=de2, S2m=S2m,
        t0p=t0p, t1p=t1p, t2p=t2p,
        t0r=t0r, t1r=t1r, t2r=t2r,
        s0p=s0p, s1p=s1p, s2p=s2p,
        s0r=s0r, s1r=s1r, s2r=s2r,
        s_norm=sn,
        kappa_gt=kgt, kappa_pck0=kp0, kappa_pck1=kp1, kappa_pck2=kp2,
        all_ok=all(ok0) and all(ok1) and all(ok2),
        **F_results,
    )

# ─────────────────────────────────────────────────────────────────────────────
#  AGGREGATE METRICS
# ─────────────────────────────────────────────────────────────────────────────

def compute_aggregate_metrics(results_flat):
    """Return nested dict {PCK0,PCK1,PCK2} → per-config arrays + mean/std."""
    def col(k): return np.array([r[k] for r in results_flat], float)
    out = {}
    for tag, sp, tp, sr, tr in [("PCK0", "s0p", "t0p", "s0r", "t0r"),
                                  ("PCK1", "s1p", "t1p", "s1r", "t1r"),
                                  ("PCK2", "s2p", "t2p", "s2r", "t2r")]:
        # t*r / s*r are tip/shape orientation errors already in DEGREES
        # (converted inside shape_metrics_base). Do NOT call np.degrees() here.
        sp_arr = col(sp)
        tp_arr = col(tp)
        sr_arr = col(sr)   # shape orient error [deg] — stored as deg
        tr_arr = col(tr)   # tip   orient error [deg] — stored as deg
        out[tag] = dict(
            shape_pos      = sp_arr,
            tip_pos        = tp_arr,
            shape_orient   = sr_arr,
            tip_orient     = tr_arr,
            # legacy scalars kept for backward-compat
            shape_pos_mean = float(np.mean(sp_arr)),
            shape_pos_std  = float(np.std(sp_arr)),
            tip_pos_mean   = float(np.mean(tp_arr)),
            tip_pos_std    = float(np.std(tp_arr)),
            shape_rot_mean = float(np.mean(sr_arr)),
            shape_rot_std  = float(np.std(sr_arr)),
        )
    if "F2_mu" in results_flat[0]:
        for tag, fmu in [("PCK0","F0_mu"),("PCK1","F1_mu"),("PCK2","F2_mu")]:
            rows = [r for r in results_flat if fmu in r]
            if rows:
                eF  = np.array([np.linalg.norm(r[fmu][:3] - r["Fgt_B"][:3]) for r in rows])
                eFx = np.array([r[fmu][0] - r["Fgt_B"][0] for r in rows])
                eFz = np.array([r[fmu][2] - r["Fgt_B"][2] for r in rows])
                out[tag].update(
                    force_mag    = eF,           # ||F_est - F_gt||_2  [N]
                    force_Fx     = eFx,          # signed x-component error [N]
                    force_Fz     = eFz,          # signed z-component error [N]
                    force_err_mean = float(np.mean(eF)),
                    force_err_std  = float(np.std(eF)),
                )
    return out

# ─────────────────────────────────────────────────────────────────────────────
#  PLOTTING GEOMETRY HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def reconstruct_gt_curve_base(sol, delta, Nsamp=260):
    s_ref = sol["s"] / sol["s"][-1]
    s_new = np.linspace(0.0, 1.0, Nsamp)
    x1 = np.interp(s_new, s_ref, sol["x"])
    z1 = np.interp(s_new, s_ref, sol["z"])
    R1b = Rz(-delta)
    pb = R1b @ np.vstack([x1, np.zeros_like(x1), z1])
    return pb[0], pb[1], pb[2], s_new


def _set_equal_3d(ax, xs, ys, zs, pad=0.08):
    xs = np.asarray(xs, float); ys = np.asarray(ys, float); zs = np.asarray(zs, float)
    xmin, xmax = float(np.min(xs)), float(np.max(xs))
    ymin, ymax = float(np.min(ys)), float(np.max(ys))
    zmin, zmax = float(np.min(zs)), float(np.max(zs))
    cx, cy, cz = (xmin+xmax)/2.0, (ymin+ymax)/2.0, (zmin+zmax)/2.0
    span = max(xmax-xmin, ymax-ymin, zmax-zmin, 1e-9)
    half = 0.5 * span * (1.0 + pad)
    ax.set_xlim(cx-half, cx+half)
    ax.set_ylim(cy-half, cy+half)
    ax.set_zlim(cz-half, cz+half)
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass


def _style_3d_axes(ax):
    ax.grid(True, alpha=0.42, linestyle='--', color=C_GRID)
    ax.xaxis.pane.set_facecolor((0.96, 0.96, 0.96, 1.0))
    ax.yaxis.pane.set_facecolor((0.96, 0.96, 0.96, 1.0))
    ax.zaxis.pane.set_facecolor((0.98, 0.98, 0.98, 1.0))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        try:
            axis.line.set_linewidth(0.8)
        except Exception:
            pass
    ax.tick_params(pad=0, length=2.5)


def _draw_curves_3d(ax, res, show_force=False, add_labels=False, err_colored=False):
    xg, yg, zg, sref = reconstruct_gt_curve_base(res["sol_gt"], res["delta_gt"], Nsamp=260)
    ax.plot(1e3*xg, 1e3*yg, 1e3*zg, color=C_GT, lw=LW_GT, alpha=0.95,
            label='Ground Truth (GT)' if add_labels else None, zorder=3)
    ax.scatter([1e3*xg[-1]], [1e3*yg[-1]], [1e3*zg[-1]],
               facecolors='none', edgecolors='black', s=30, linewidths=1.2,
               zorder=5, depthshade=False)

    cfg = [
        (0, res['Sm0'], res['de0'], C_PCK0, LW_PCK0, (0, (3, 3)), 'Baseline (PCK0)'),
        (1, res['Sm1'], res['de1'], C_PCK1, LW_PCK1, '-', 'Intermediate (PCK1)'),
        (2, res['Sm2'], res['de2'], C_PCK2, LW_PCK2, '-', 'Proposed (PCK2)'),
    ]

    err_mm = None
    for order, Sm, de, col, lw, ls, lbl in cfg:
        xb, yb, zb, _, _ = reconstruct_curve_base(Sm, de, order, res['L'], Nsamp=260)
        X, Y, Z = 1e3*xb, 1e3*yb, 1e3*zb
        if err_colored and order == 2:
            pts = np.column_stack([X, Y, Z])
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            gt_i = np.column_stack([
                np.interp(np.linspace(0,1,len(X)), sref, 1e3*xg),
                np.interp(np.linspace(0,1,len(X)), sref, 1e3*yg),
                np.interp(np.linspace(0,1,len(X)), sref, 1e3*zg),
            ])
            p2_i = np.column_stack([1e3*xb, 1e3*yb, 1e3*zb])
            err_mm = np.linalg.norm(p2_i - gt_i, axis=1)
            lc = Line3DCollection(segs, cmap=C_ERRMAP,
                                  norm=colors.Normalize(vmin=0.0, vmax=max(1.0, float(np.max(err_mm)))))
            lc.set_array(err_mm[:-1])
            lc.set_linewidth(lw + 1.2)
            ax.add_collection3d(lc)
        else:
            ax.plot(X, Y, Z, color=col, lw=lw, ls=ls, alpha=0.98,
                    label=lbl if add_labels else None, zorder=4+order)

    if show_force:
        tip = np.array([1e3*res['p_b_gt'][0], 1e3*res['p_b_gt'][1], 1e3*res['p_b_gt'][2]])
        F = np.array([res['Fgt_B'][0], res['Fgt_B'][1], res['Fgt_B'][2]], float)
        nrm = np.linalg.norm(F)
        if nrm > 1e-12:
            vec = F / nrm * (0.28 * max(np.ptp(1e3*xg), np.ptp(1e3*yg), np.ptp(1e3*zg), 1.0))
            ax.quiver(tip[0], tip[1], tip[2], vec[0], vec[1], vec[2],
                      color=C_FORCE, linewidth=1.4, arrow_length_ratio=0.25)
    return err_mm


def _add_zoom_inset_2d(fig, parent_ax, res, box, label, corner='tip'):
    inset = fig.add_axes(box)
    xg, _, zg, sref = reconstruct_gt_curve_base(res['sol_gt'], res['delta_gt'], Nsamp=260)
    inset.plot(1e3*xg, 1e3*zg, color=C_GT, lw=2.0)
    curves = [
        (0, res['Sm0'], res['de0'], C_PCK0, 1.5, (0, (3, 3))),
        (1, res['Sm1'], res['de1'], C_PCK1, 1.5, '-'),
        (2, res['Sm2'], res['de2'], C_PCK2, 2.2, '-'),
    ]
    data = []
    for order, Sm, de, col, lw, ls in curves:
        xb, _, zb, _, _ = reconstruct_curve_base(Sm, de, order, res['L'], Nsamp=260)
        inset.plot(1e3*xb, 1e3*zb, color=col, lw=lw, ls=ls)
        data.append((1e3*xb, 1e3*zb))

    if corner == 'tip':
        cx, cz = 1e3*xg[-1], 1e3*zg[-1]
    else:
        idx = int(0.75*len(xg))
        cx, cz = 1e3*xg[idx], 1e3*zg[idx]
    xr = max(9.0, 0.10 * max(np.ptp(1e3*xg), 1.0))
    zr = max(9.0, 0.10 * max(np.ptp(1e3*zg), 1.0))
    inset.set_xlim(cx-xr, cx+xr)
    inset.set_ylim(cz-zr, cz+zr)
    inset.set_xticks([]); inset.set_yticks([])
    inset.set_facecolor('white')
    for sp in inset.spines.values():
        sp.set_linewidth(1.3); sp.set_edgecolor('#333333')
    inset.text(0.95, 0.06, label, transform=inset.transAxes, ha='right', va='bottom',
               fontsize=13, fontweight='bold')
    return inset

# ─────────────────────────────────────────────────────────────────────────────
#  REPRESENTATIVE CASE SELECTOR
# ─────────────────────────────────────────────────────────────────────────────

def select_representative_case(results_flat, prefer_row=None, prefer_col=None,
                                ncols=5):
    """Return flat index.  prefer_row/col are 0-indexed."""
    if prefer_row is not None and prefer_col is not None:
        return prefer_row * ncols + prefer_col
    best_idx, best_val = 0, -1.
    for i,r in enumerate(results_flat):
        val = abs(float(r["sol_gt"]["theta"][-1]))
        if val > best_val:
            best_val, best_idx = val, i
    return best_idx

# ─────────────────────────────────────────────────────────────────────────────
#  DRAWING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def draw_panel_A(fig, gs_slot, results_grid, Fx_levels, Fz_levels):
    nrows, ncols = len(Fz_levels), len(Fx_levels)
    inner = gridspec.GridSpecFromSubplotSpec(
        nrows, ncols, subplot_spec=gs_slot, hspace=0.20, wspace=-0.10)

    axes_grid = []
    xyz_per_cell = []
    for ri in range(nrows):
        row_axes = []
        row_xyz = []
        for ci in range(ncols):
            ax = fig.add_subplot(inner[ri, ci], projection='3d')
            res = results_grid[ri][ci]
            _draw_curves_3d(ax, res, show_force=True, add_labels=False, err_colored=False)
            xg, yg, zg, _ = reconstruct_gt_curve_base(res['sol_gt'], res['delta_gt'], Nsamp=220)
            row_xyz.append(np.column_stack([1e3*xg, 1e3*yg, 1e3*zg]))
            _style_3d_axes(ax)
            ax.view_init(elev=28, azim=-126)
            # ax.set_title(f'Config {ri+1}-{ci+1}', fontweight='bold', fontsize=8.5, pad=-15)
            ax.text2D(0.5, 1,   
                    f'Config {ri+1}-{ci+1}',
                    transform=ax.transAxes,
                    ha='center',
                    va='top',
                    fontsize=8.5,
                    fontweight='bold'
                )
            # x/y labels only on bottom row
            if ri == nrows - 1:
                ax.set_xlabel('x [mm]', labelpad=2)
                ax.xaxis.label.set_rotation(180)   # match direction of 2D x-axis labels
                ax.set_ylabel('y [mm]', labelpad=2)
            else:
                ax.set_xlabel(''); ax.set_ylabel('')
            # z label only on first column
            if ci == 0:
                ax.set_zlabel('z [mm]', labelpad=-6)
            else:
                ax.set_zlabel('')

            row_axes.append(ax)
        axes_grid.append(row_axes)
        xyz_per_cell.append(row_xyz)

    for ri, row_axes in enumerate(axes_grid):
        for ci, ax in enumerate(row_axes):
            xyz = xyz_per_cell[ri][ci]
            _set_equal_3d(ax, xyz[:,0], xyz[:,1], xyz[:,2], pad=0.10)

    # Panel label centred above the middle column
    mid_ax = axes_grid[0][ncols // 2]
    cx = (mid_ax.get_position().x0 + mid_ax.get_position().x1) / 2.0
    top = axes_grid[0][0].get_position().y1
    fig.text(cx, top + 0.095, '(A): Shape Estimation Overview',
             ha='center', va='bottom', fontsize=13, fontweight='bold')

    # Shared legend in the bottom margin, spanning Panel A width
    left_ax  = axes_grid[-1][0]
    right_ax = axes_grid[-1][-1]
    leg_x    = (left_ax.get_position().x0 + right_ax.get_position().x1) / 2.0
    leg_handles = [
        Line2D([], [], color=C_GT,    lw=LW_GT,   label='Ground Truth (GT)'),
        Line2D([], [], color='none',  lw=0, marker='o', markerfacecolor='none',
               markeredgecolor='black', markersize=5, label='GT Tip'),
        Line2D([], [], color=C_PCK0,  lw=LW_PCK0, ls=(0, (3, 3)),
               label='Baseline (PCK0)'),
        Line2D([], [], color=C_PCK1,  lw=LW_PCK1, label='Intermediate (PCK1)'),
        Line2D([], [], color=C_PCK2,  lw=LW_PCK2, label='Proposed (PCK2)'),
        Line2D([], [], color=C_FORCE, lw=1.4, marker='>', markersize=5,
               label='Tip Force'),
    ]
    fig.legend(handles=leg_handles, ncol=len(leg_handles),
               loc='upper center', bbox_to_anchor=(leg_x, 0.06),
               fontsize=9, frameon=False,
               handlelength=2.0, handletextpad=0.4, columnspacing=1.0)

    return axes_grid


_B_METRICS = [
    dict(key='tip_pos',      ylabel=r'$e_{\rm tip.pos}$  [mm]',    ri=0, ci=0),
    dict(key='tip_orient',   ylabel=r'$e_{\rm tip.rot}$  [deg]',   ri=0, ci=1),
    dict(key='shape_pos',    ylabel=r'$e_{\rm shape.pos}$  [mm]',  ri=1, ci=0),
    dict(key='shape_orient', ylabel=r'$e_{\rm shape.rot}$  [deg]', ri=1, ci=1),
]

def draw_panel_B(fig, gs_slot, agg):
    """2×2 metrics dashboard: one subplot per metric, bars + error bars."""
    methods       = ['PCK0', 'PCK1', 'PCK2']
    method_labels = ['PCK0', 'PCK1', 'PCK2']   # short, no parenthetical
    bar_colors    = [C_PCK0, C_PCK1, C_PCK2]
    n_m           = len(methods)

    inner = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=gs_slot, hspace=0.68, wspace=0.50)

    axes = {}

    for minfo in _B_METRICS:
        ri, ci = minfo['ri'], minfo['ci']
        ax  = fig.add_subplot(inner[ri, ci])
        axes[(ri, ci)] = ax

        key = minfo['key']

        vals_all = [np.asarray(agg[m][key], float) for m in methods]
        means    = [float(v.mean()) for v in vals_all]
        stds     = [float(v.std(ddof=1)) if len(v) > 1 else 0.0
                    for v in vals_all]
        x        = np.arange(n_m)

        # ── bars ─────────────────────────────────────────────────────────────
        ax.bar(x, means, width=0.52,
               yerr=stds, color=bar_colors, alpha=0.82,
               error_kw=dict(ecolor='#2a2a2a', elinewidth=0.85,
                             capsize=2.8, capthick=0.85),
               zorder=2)

        # ── mean value label above bar (lighter, smaller) ─────────────────────
        ymax_bar = max(m + s for m, s in zip(means, stds)) * 1.35 + 1e-9
        for xi, (m, s) in enumerate(zip(means, stds)):
            ax.text(xi, m + s + 0.07 * ymax_bar,
                    f'{m:.2f}', ha='center', va='bottom',
                    fontsize=8, fontweight='bold', color='#555555')

        # ── axes style ────────────────────────────────────────────────────────
        ax.set_xticks(x)
        ax.set_xticklabels(method_labels, fontsize=9)
        ax.set_ylabel(minfo['ylabel'], fontsize=10, labelpad=3)
        ax.tick_params(axis='y', labelsize=9)
        ax.tick_params(axis='x', length=0)
        ax.set_xlim(-0.55, n_m - 0.45)
        ax.set_ylim(bottom=0, top=ymax_bar)
        ax.yaxis.grid(True, linewidth=0.35, color='#d0d0d0', zorder=0)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines['left'].set_linewidth(0.55)
        ax.spines['bottom'].set_linewidth(0.55)

    # ── panel letter "(B)" centred above the 2×2 grid ────────────────────────
    ax_tl = axes[(0, 0)]
    ax_tr = axes[(0, 1)]
    fig.canvas.draw()           # needed to resolve positions before text
    bbox_l = ax_tl.get_position()
    bbox_r = ax_tr.get_position()
    mid_x  = (bbox_l.x0 + bbox_r.x1) / 2.0
    top_y  = bbox_l.y1 + 0.032
    fig.text(mid_x, top_y, '(B): Shape Estimation Errors',
             ha='center', va='bottom', fontsize=13, fontweight='bold')


# ─────────────────────────────────────────────────────────────────────────────
#  PANEL C / D HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _pearson_r(x, y):
    """Pearson r. Returns nan if fewer than 2 finite points or zero variance."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    if x.size < 2 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _add_log_trend(ax, x, y, color, eps=1e-9, lw=1.2):
    """Fit log10(y+eps) ~ a*x + b and plot the trend back in linear scale."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y) & (y >= 0)
    if mask.sum() < 2 or np.std(x[mask]) == 0.0:
        return
    yl = np.log10(y[mask] + eps)
    a, b = np.polyfit(x[mask], yl, 1)
    xx = np.linspace(x[mask].min(), x[mask].max(), 200)
    yy = 10.0 ** (a * xx + b) - eps
    ax.plot(xx, np.maximum(yy, eps), color=color, linewidth=lw,
            linestyle='--', zorder=2, alpha=0.85)


def _force_bar_ax(ax, methods, method_labels, bar_colors,
                  means, stds, ylabel):
    """Shared bar-chart styling (matches Panel B style)."""
    n_m = len(methods)
    x   = np.arange(n_m)
    ax.bar(x, means, width=0.52,
           yerr=stds, color=bar_colors, alpha=0.82,
           error_kw=dict(ecolor='#2a2a2a', elinewidth=0.85,
                         capsize=2.8, capthick=0.85),
           zorder=2)
    # numeric labels above bars
    all_tops = [m + s for m, s in zip(means, stds)]
    ymax = max(all_tops) * 1.30 + 1e-9 if any(t > 0 for t in all_tops) else 0.1
    for xi, (m, s) in enumerate(zip(means, stds)):
        ax.text(xi, m + s + 0.04 * abs(ymax),
                f'{m:.3f}', ha='center', va='bottom',
                fontsize=8.5, fontweight='bold', color='#555555')
    ax.set_xticks(x)
    ax.set_xticklabels(method_labels, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=10, labelpad=2)
    ax.tick_params(axis='y', labelsize=9)
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.55, n_m - 0.45)
    ax.yaxis.grid(True, linewidth=0.35, color='#d0d0d0', zorder=0)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines['left'].set_linewidth(0.55)
    ax.spines['bottom'].set_linewidth(0.55)


def draw_panel_C(fig, gs_slot, agg):
    """
    Force estimation summary — 1×2 bar-chart panel.

    LEFT : force magnitude error  e_F = ||F_est - F_gt||_2  [N]  (mean ± std)
    RIGHT: signed component errors  e_Fx, e_Fz  [N]  (mean ± std, grouped bars)

    Data used: agg[method]['force_mag'], 'force_Fx', 'force_Fz']
    Shows a placeholder if force data are absent.
    """
    methods       = ['PCK0', 'PCK1', 'PCK2']
    method_labels = ['PCK0', 'PCK1', 'PCK2']
    bar_colors    = [C_PCK0, C_PCK1, C_PCK2]
    n_m           = len(methods)
    has_force     = all('force_mag' in agg[m] for m in methods)

    inner = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_slot, wspace=0.46)

    # ── LEFT: e_F magnitude ──────────────────────────────────────────────────
    ax_l = fig.add_subplot(inner[0])
    if not has_force:
        ax_l.text(0.5, 0.5, 'No force data',
                  ha='center', va='center', transform=ax_l.transAxes,
                  fontsize=6.5, color='#888888', style='italic')
        ax_l.set_axis_off()
    else:
        means = [float(np.mean(agg[m]['force_mag'])) for m in methods]
        stds  = [float(np.std(agg[m]['force_mag'], ddof=1))
                 if len(agg[m]['force_mag']) > 1 else 0.0 for m in methods]
        _force_bar_ax(ax_l, methods, method_labels, bar_colors,
                      means, stds, r'$e_F$  [N]')
        ax_l.set_ylim(bottom=0)

    # ── RIGHT: e_Fx and e_Fz (signed, grouped) ──────────────────────────────
    ax_r = fig.add_subplot(inner[1])
    if not has_force:
        ax_r.set_axis_off()
    else:
        width = 0.24
        x     = np.arange(n_m)

        fx_m = [float(np.mean(agg[m]['force_Fx'])) for m in methods]
        fx_s = [float(np.std(agg[m]['force_Fx'], ddof=1))
                if len(agg[m]['force_Fx']) > 1 else 0.0 for m in methods]
        fz_m = [float(np.mean(agg[m]['force_Fz'])) for m in methods]
        fz_s = [float(np.std(agg[m]['force_Fz'], ddof=1))
                if len(agg[m]['force_Fz']) > 1 else 0.0 for m in methods]

        ax_r.bar(x - width / 2, fx_m, width=width, yerr=fx_s,
                 color=bar_colors, alpha=0.85,
                 error_kw=dict(ecolor='#2a2a2a', elinewidth=0.85,
                               capsize=2.2, capthick=0.85),
                 zorder=2)
        ax_r.bar(x + width / 2, fz_m, width=width, yerr=fz_s,
                 color=bar_colors, alpha=0.40,
                 error_kw=dict(ecolor='#2a2a2a', elinewidth=0.85,
                               capsize=2.2, capthick=0.85),
                 zorder=2)
        ax_r.axhline(0, color='#555555', linewidth=0.55, zorder=1)
        ax_r.set_xticks(x)
        ax_r.set_xticklabels(method_labels, fontsize=9)
        ax_r.set_ylabel(r'$e_{F_x},\ e_{F_z}$  [N]', fontsize=10, labelpad=2)
        ax_r.tick_params(axis='y', labelsize=9)
        ax_r.tick_params(axis='x', length=0)
        ax_r.set_xlim(-0.55, n_m - 0.45)
        ax_r.yaxis.grid(True, linewidth=0.35, color='#d0d0d0', zorder=0)
        ax_r.set_axisbelow(True)
        ax_r.spines[['top', 'right']].set_visible(False)
        ax_r.spines['left'].set_linewidth(0.55)
        ax_r.spines['bottom'].set_linewidth(0.55)
        leg = ax_r.legend(
            handles=[Patch(facecolor='#555555', alpha=0.85,
                           label=r'$e_{F_x}$'),
                     Patch(facecolor='#555555', alpha=0.40,
                           label=r'$e_{F_z}$')],
            fontsize=9, frameon=False, loc='upper right')

    # ── panel letter "(C)" centred above the 1×2 grid ───────────────────────
    fig.canvas.draw()
    bbox_l = ax_l.get_position()
    bbox_r = ax_r.get_position()
    fig.text((bbox_l.x0 + bbox_r.x1) / 2.0, bbox_l.y1 + 0.032, '(C): Force Estimation Errors',
             ha='center', va='bottom', fontsize=13, fontweight='bold')


def draw_panel_D(fig, gs_slot, results_flat):
    """
    Shape–force correlation panel (1×2).

    LEFT : e_shape,pos [mm]  vs  e_F [N]   (log scale)
    RIGHT: e_shape,rot [deg] vs  e_F [N]   (log scale, shared y limits)

    For each method: scatter + dashed log-space trend line + ρ in legend.
    Data: results_flat[i]['s*p'/'s*r'], results_flat[i]['F*_mu'], ['Fgt_B']
    """
    meth_disp      = ['PCK0', 'PCK1', 'PCK2']
    bar_colors     = [C_PCK0, C_PCK1, C_PCK2]
    force_keys     = ['F0_mu', 'F1_mu', 'F2_mu']
    shape_pos_keys = ['s0p', 's1p', 's2p']
    shape_rot_keys = ['s0r', 's1r', 's2r']
    eps = 1e-9

    inner = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_slot, wspace=0.38)
    ax_l = fig.add_subplot(inner[0])
    ax_r = fig.add_subplot(inner[1])

    has_force = 'F2_mu' in results_flat[0]
    if not has_force:
        for ax in (ax_l, ax_r):
            ax.text(0.5, 0.5, 'No force data',
                    ha='center', va='center', transform=ax.transAxes,
                    fontsize=8, color='#888888', style='italic')
            ax.set_axis_off()
    else:
        def _fill_ax(ax, sk_list, xlabel, show_ylabel):
            y_vals = []
            for sk, fk, color, disp in zip(sk_list, force_keys,
                                           bar_colors, meth_disp):
                rows = [r for r in results_flat if fk in r]
                if not rows:
                    continue
                x = np.array([r[sk] for r in rows], float)
                y = np.array([np.linalg.norm(r[fk][:3] - r['Fgt_B'][:3])
                               for r in rows], float)
                y_plot = y + eps
                rho   = _pearson_r(x, np.log10(y_plot))
                rho_s = f'{rho:.2f}' if np.isfinite(rho) else 'NA'
                ax.scatter(x, y_plot, color=color, s=12, alpha=0.80,
                           zorder=3, label=f'{disp}  (ρ={rho_s})')
                _add_log_trend(ax, x, y, color=color, eps=eps, lw=1.4)
                y_vals.extend(y[np.isfinite(y)].tolist())
            ax.set_yscale('log')
            ax.set_xlabel(xlabel, fontsize=10, labelpad=2)
            if show_ylabel:
                ax.set_ylabel(r'$e_F$  [N]', fontsize=10, labelpad=2)
            ax.tick_params(labelsize=9)
            ax.yaxis.grid(True, linewidth=0.35, color='#d0d0d0',
                          zorder=0, which='both')
            ax.xaxis.grid(True, linewidth=0.35, color='#d0d0d0', zorder=0)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
            ax.spines['left'].set_linewidth(0.55)
            ax.spines['bottom'].set_linewidth(0.55)
            ax.legend(fontsize=8.5, frameon=False, loc='lower right',
                      handletextpad=0.3, borderpad=0.2)
            return y_vals

        yv_l = _fill_ax(ax_l, shape_pos_keys,
                        r'$e_{\rm shape.pos}$  [mm]', show_ylabel=True)
        yv_r = _fill_ax(ax_r, shape_rot_keys,
                        r'$e_{\rm shape.rot}$  [deg]', show_ylabel=False)

        # Shared y-axis limits
        all_y = [v for v in yv_l + yv_r if v > 0]
        if all_y:
            lo = 10 ** (np.floor(np.log10(np.min(all_y))) - 0.1)
            hi = 10 ** (np.ceil(np.log10(np.max(all_y)))  + 0.2)
            ax_l.set_ylim(lo, hi)
            ax_r.set_ylim(lo, hi)
            ax_r.set_yticklabels([])

    # ── panel letter "(D)" centred above the 1×2 grid ────────────────────────
    fig.canvas.draw()
    pos_l = ax_l.get_position()
    pos_r = ax_r.get_position()
    mid_x = (pos_l.x0 + pos_r.x1) / 2.0
    fig.text(mid_x, pos_l.y1 + 0.015, '(D): Shape–Force Correlation',
             ha='center', va='bottom', fontsize=13, fontweight='bold')


def _legend_handles():
    return [
        Line2D([], [], color=C_PCK2, lw=LW_PCK2, label='Proposed (PCK2)'),
        Line2D([], [], color=C_GT, lw=LW_GT, label='Ground Truth (GT)'),
        Line2D([], [], color=C_PCK0, lw=LW_PCK0, ls=(0, (3, 3)), label='Baseline (PCK0)'),
        Line2D([], [], color=C_PCK1, lw=LW_PCK1, label='Intermediate (PCK1)'),
    ]


def _write_csv(results_flat, path):
    fields = ['case_idx','Fx1','Fz1','delta_gt_deg',
              't0p','t1p','t2p','t0r','t1r','t2r',
              's0p','s1p','s2p','s0r','s1r','s2r','all_ok']
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, r in enumerate(results_flat):
            w.writerow(dict(case_idx=i+1, Fx1=r['Fx1'], Fz1=r['Fz1'],
                            delta_gt_deg=math.degrees(r['delta_gt']),
                            t0p=r['t0p'], t1p=r['t1p'], t2p=r['t2p'],
                            t0r=r['t0r'], t1r=r['t1r'], t2r=r['t2r'],
                            s0p=r['s0p'], s1p=r['s1p'], s2p=r['s2p'],
                            s0r=r['s0r'], s1r=r['s1r'], s2r=r['s2r'],
                            all_ok=r['all_ok']))


def build_summary_figure(
        L, E, r_backbone, Rp, tensions,
        Fx_levels, Fz_levels,
        NTRIALS=10,
        sig_x=5e-4, sig_z=5e-4, sig_th=5e-3, sig_y=None,
        wp=2000., wR=None, reg=0., delta_bounds=None,
        lock_delta=False, delta_user=math.pi/4,
        sig_tau=0.02, bias_tau=0., scale_tau=0.,
        collect_forces=True, solver='full6d',
        eps_inplane=1e-6, lam_perp=1e6, lam_M=1e6, rtol_pinv=1e-5,
        shape_N=200,
        detail_row=None, detail_col=None,
        fig_width=7., include_force_panel=False,
        save_fig=None, dpi=300, save_csv=None,
        jac_compare=False, jacobian="semi-analytic"):

    if wR is None:    wR    = 1. / L
    if sig_y is None: sig_y = sig_x
    tensions = np.asarray(tensions, float)

    nrows_g = len(Fz_levels)
    ncols_g = len(Fx_levels)
    total   = nrows_g * ncols_g
    print(f'[{VERSION}] Running {total} configs x {NTRIALS} trials...')

    results_grid = []
    results_flat = []
    for ri, Fz1 in enumerate(Fz_levels):
        row = []
        for ci, Fx1 in enumerate(Fx_levels):
            print(f'  [{ri+1},{ci+1}] Fx1={Fx1:+.2f}  Fz1={Fz1:+.2f} ... ', end='', flush=True)
            res = run_one_case(
                Fx1, Fz1, L, E, r_backbone, Rp, tensions,
                NTRIALS, sig_x, sig_z, sig_th, sig_y,
                wp, wR, reg, delta_bounds, lock_delta, delta_user,
                sig_tau, bias_tau, scale_tau,
                shape_N=shape_N, collect_forces=collect_forces, solver=solver,
                eps_inplane=eps_inplane, lam_perp=lam_perp,
                lam_M=lam_M, rtol_pinv=rtol_pinv,
                jac_compare=jac_compare, jacobian=jacobian)
            print(f"PCK2 tip={res['t2p']:.2f} mm  ok={res['all_ok']}")
            row.append(res)
            results_flat.append(res)
        results_grid.append(row)

    agg = compute_aggregate_metrics(results_flat)
    det_idx = select_representative_case(results_flat, detail_row, detail_col, ncols=ncols_g)
    det_res = results_flat[det_idx]

    if save_csv:
        _write_csv(results_flat, save_csv)
        print(f'[CSV] -> {save_csv}')

    fig_h = fig_width * 1.15          # taller to accommodate 3 right-column panels
    fig = plt.figure(figsize=(fig_width, fig_h))
    fig.patch.set_facecolor('white')

    outer = gridspec.GridSpec(
        1, 2, figure=fig, width_ratios=[3.85, 1.65], wspace=0.08,
        left=0.035, right=0.985, top=0.92, bottom=0.12)
    right = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=outer[1],
        height_ratios=[1.05, 0.72, 0.72], hspace=0.55)

    draw_panel_A(fig, outer[0], results_grid, Fx_levels, Fz_levels)
    draw_panel_B(fig, right[0], agg)
    draw_panel_C(fig, right[1], agg)
    draw_panel_D(fig, right[2], results_flat)

    if save_fig:
        fig.savefig(save_fig, dpi=dpi, bbox_inches='tight')
        print(f'[Figure] -> {save_fig}')
    return fig


def main():
    ap = argparse.ArgumentParser(
        description=f"Generate the manuscript simulation overview figure. [{VERSION}]",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Robot parameters
    ap.add_argument("--L",  type=float, default=0.10, help="Rod length (m)")
    ap.add_argument("--E",  type=float, default=60e9, help="Young's modulus (Pa)")
    ap.add_argument("--r",  type=float, default=5e-4, help="Backbone radius (m)")
    ap.add_argument("--Rp", type=float, default=8e-3, help="Tendon radius (m)")
    ap.add_argument("--tensions", type=str, default="[5,0,0,5]",
                    help="4-element tension vector JSON")

    # Force grid
    ap.add_argument("--Fx-levels", type=str,
                    default="[-4.0,-2.0,0.0,2.0,4.0]",
                    help="JSON list of Fx1 values in frame {1}; columns of Panel A")
    ap.add_argument("--Fz-levels", type=str,
                    default="[-2.0,0.0,2.0]",
                    help="JSON list of Fz1 values in frame {1}; rows of Panel A")

    # Estimation
    ap.add_argument("--NTRIALS",  type=int,   default=5,
                    help="Number of noisy trials per loading configuration")
    ap.add_argument("--jac-compare", action="store_true",
                    help="For every PCK2 trial also run the alternate Jacobian backend "
                         "and include its timing in the summary table.")
    ap.add_argument("--benchmark-jac", type=int, default=0, metavar="NRUNS",
                    help="If > 0: run benchmark_jacobian_variants on a single "
                         "PCK2 problem before the main figure (NRUNS repeats). "
                         "Includes Jacobian FD check. e.g. --benchmark-jac 30")
    ap.add_argument("--sig_x",    type=float, default=5e-4, help="Pos noise x (m)")
    ap.add_argument("--sig_z",    type=float, default=5e-4, help="Pos noise z (m)")
    ap.add_argument("--sig_y",    type=float, default=None, help="Pos noise y (m)")
    ap.add_argument("--sig_th",   type=float, default=5e-3, help="Rot noise (rad)")
    ap.add_argument("--wp",       type=float, default=2000.)
    ap.add_argument("--wR",       type=float, default=None)
    ap.add_argument("--reg",      type=float, default=0.)
    ap.add_argument("--seed",     type=int,   default=42,
                    help="Random seed for reproducible synthetic measurement noise")
    ap.add_argument("--lock-delta",   action="store_true")
    ap.add_argument("--delta",        type=float, default=math.pi/4)
    ap.add_argument("--delta-bounds", type=str,   default=None,
                    help='JSON "[lo_deg, hi_deg]"')

    # Tension noise
    ap.add_argument("--sig_tau",   type=float, default=0.02)
    ap.add_argument("--bias_tau",  type=float, default=0.)
    ap.add_argument("--scale_tau", type=float, default=0.)

    # Force estimation
    ap.add_argument("--jacobian", type=str, default="semi-analytic",
                    choices=["semi-analytic", "finite-difference", "none"],
                    help="Shape-estimator Jacobian backend. 'none' preserves the previous public-script fallback.")
    ap.add_argument("--collect-forces", action="store_true",
                    help="Compatibility flag; force collection is enabled for this reproduction script")
    ap.add_argument("--force-panel", dest="force_panel", action="store_true", default=True,
                    help="Show Panel C force-error bar charts")
    ap.add_argument("--no-force-panel", dest="force_panel", action="store_false",
                    help=argparse.SUPPRESS)
    ap.add_argument("--solver",    type=str, default="full6d",
                    choices=["full6d","plane2"])
    ap.add_argument("--w_inplane", type=float, default=1e-6)
    ap.add_argument("--w_perp",    type=float, default=1e6)
    ap.add_argument("--w_torque",  type=float, default=1e6)
    ap.add_argument("--rtol_pinv", type=float, default=1e-5)

    # Compatibility option retained from earlier figure variants
    ap.add_argument("--detail-case", type=str, default=None,
                    help='Retained for compatibility; current A-D overview does not display a detail-case panel')

    # Output
    ap.add_argument("--save-fig",  type=str, default=None,
                    help="Output path (.pdf / .png / .svg)")
    ap.add_argument("--dpi",       type=int, default=300)
    ap.add_argument("--fig-width", type=float, default=7.)
    ap.add_argument("--save-csv",  type=str, default=None,
                    help="CSV path for per-case metrics")
    ap.add_argument("--shape-N",   type=int, default=200)
    ap.add_argument("--show",      action="store_true",
                    help="Call plt.show() (always true if --save-fig not given)")
    ap.add_argument("--verbose",   action="store_true",
                    help="Print timing and ODE profiling diagnostics.")

    args = ap.parse_args()

    if args.seed is not None:
        np.random.seed(args.seed)

    tensions   = np.asarray(json.loads(args.tensions), float)
    Fx_levels  = [float(v) for v in json.loads(args.Fx_levels)]
    Fz_levels  = [float(v) for v in json.loads(args.Fz_levels)]

    delta_bounds = None
    if args.delta_bounds:
        lo_d, hi_d   = json.loads(args.delta_bounds)
        delta_bounds = (math.radians(lo_d), math.radians(hi_d))

    detail_row = detail_col = None
    if args.detail_case:
        parts = args.detail_case.strip().split(",")
        detail_row, detail_col = int(parts[0])-1, int(parts[1])-1

    if args.benchmark_jac > 0:
        # Build a representative measured pose from the first config
        tensions_arr = np.asarray(json.loads(args.tensions), float)
        Fx_bm  = json.loads(args.Fx_levels)[len(json.loads(args.Fx_levels))//2]
        Fz_bm  = json.loads(args.Fz_levels)[0]
        EI_bm  = args.E * math.pi * args.r**4 / 4.
        _,sol_bm  = shoot_kappa0_for_target_tip_kappa(
            args.L, EI_bm, Fx_bm, Fz_bm,
            float(np.linalg.norm(tip_moment_from_tensions(tensions_arr, args.Rp)[:2]))/EI_bm)
        delta_bm  = delta_from_tensions(tensions_arr)
        p_bm, R_bm = gt_tip_pose_base(sol_bm, delta_bm)
        wR_bm = (1./args.L) if args.wR is None else args.wR
        th0_bm = m0_from_tip_position(p_bm, delta_bm)
        state0_bm = pack_state([th0_bm, 0., 0.], delta_bm)
        reset_ode_counter()
        benchmark_jacobian_variants(
            order=2, p_meas=p_bm, R_meas=R_bm,
            L=args.L, wp=args.wp, wR=wR_bm,
            reg=args.reg, delta_bounds=None,
            state0=state0_bm, NRUNS=args.benchmark_jac)
        print(f"\n[ODE profiling] total integrate_shape_pck calls during benchmark: "
              f"{get_ode_count()}")

    reset_ode_counter()
    fig = build_summary_figure(
        L=args.L, E=args.E, r_backbone=args.r, Rp=args.Rp,
        tensions=tensions,
        Fx_levels=Fx_levels, Fz_levels=Fz_levels,
        NTRIALS=args.NTRIALS,
        sig_x=args.sig_x, sig_z=args.sig_z,
        sig_th=args.sig_th, sig_y=args.sig_y,
        wp=args.wp, wR=args.wR, reg=args.reg,
        delta_bounds=delta_bounds,
        lock_delta=args.lock_delta, delta_user=args.delta,
        sig_tau=args.sig_tau, bias_tau=args.bias_tau, scale_tau=args.scale_tau,
        collect_forces=True,
        solver=args.solver,
        eps_inplane=args.w_inplane, lam_perp=args.w_perp,
        lam_M=args.w_torque, rtol_pinv=args.rtol_pinv,
        shape_N=args.shape_N,
        detail_row=detail_row, detail_col=detail_col,
        fig_width=args.fig_width,
        include_force_panel=args.force_panel,
        save_fig=args.save_fig, dpi=args.dpi,
        save_csv=args.save_csv,
        jac_compare=args.jac_compare,
        jacobian=args.jacobian)

    if args.show or args.save_fig is None:
        plt.show()
    if args.verbose:
        print_pck_solve_timing_summary()
        print(f"\n[ODE profiling] total integrate_shape_pck calls (figure run): "
              f"{get_ode_count()}")


if __name__ == "__main__":
    main()
