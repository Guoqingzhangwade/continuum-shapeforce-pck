# pck_shape_estimation_6D_joint.py
#
# Frame conventions (used consistently throughout):
#   {b}  : fixed base frame
#   {1}  : bending-plane frame; related to {b} by  p_b = Rz(-delta) @ p_1
#   The rod bends in the x–z plane of frame {1}.
#   External tip force is defined IN FRAME {1}: [Fx1, 0, Fz1]
#       (no out-of-plane force, no external torque).
#   GT tip pose is expressed IN BASE FRAME {b} for the observation residual.

import numpy as np
import math, json, argparse, csv
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.integrate import solve_ivp

VERSION = "pck_shape_estimation_6D_joint"

# =====================================================================
#  Utilities
# =====================================================================

def Rz(angle):
    """Rotation matrix about z-axis."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[ c, -s, 0.0],
                     [ s,  c, 0.0],
                     [0.0, 0.0, 1.0]], dtype=float)

def Ry(angle):
    """
    Rotation matrix about y-axis.
    Tip frame in frame {1}: z-body = tangent = [sin(theta),0,cos(theta)]_1
    => R1_tip = Ry(theta_tip).
    """
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[ c, 0.0, s],
                     [0.0, 1.0, 0.0],
                     [-s, 0.0, c]], dtype=float)

def blkdiag(A, B):
    Z1 = np.zeros((A.shape[0], B.shape[1]))
    Z2 = np.zeros((B.shape[0], A.shape[1]))
    return np.block([[A, Z1], [Z2, B]])

def delta_from_tensions(q):
    """Estimate bending-plane angle from tendon tensions (used as init guess only)."""
    q = np.asarray(q, float).ravel()
    return -math.atan2(q[1] - q[3], q[0] - q[2])

def circular_mean(angles):
    """
    [Fix 1] Circular mean of a list/array of angles (radians).
    Uses the unit-vector averaging trick; always returns a value in (-pi, pi].
    """
    angles = np.asarray(angles, float)
    return math.atan2(float(np.mean(np.sin(angles))),
                      float(np.mean(np.cos(angles))))

def mean_states_with_delta(states, order):
    """
    [Fix 1] Compute the mean state vector over multiple trials correctly:
      - Modal coefficients [m0, ...]: arithmetic mean.
      - delta (last element):         circular mean.
    states: list/array of state vectors, each of length (order+2).
    """
    arr = np.vstack([np.asarray(s, float) for s in states])   # (N, order+2)
    mean_modal = np.mean(arr[:, :order+1], axis=0)
    mean_delta = circular_mean(arr[:, order+1])
    return np.append(mean_modal, mean_delta)

# =====================================================================
#  Position-based m0 initialization  [Fix 6]
# =====================================================================

def m0_from_tip_position(p_b, delta_init):
    """
    Estimate the PCK0 initial modal coefficient m0 from the observed tip
    POSITION — not from the rotation matrix.

    WHY THIS IS THE RIGHT FIX (and why 2D estimators have no branch problem):
      The rotation matrix Ry(theta) is 2*pi-periodic: Ry(theta) == Ry(theta+2*pi*k)
      for any integer k, so the rotation measurement cannot select the branch.
      Tip POSITION, however, is Euclidean and non-periodic. For |m0| < 2*pi the
      mapping from m0 to (x1, z1) is injective, so there is no branch ambiguity.
      This is exactly why 2D shape estimators (fitting position along the rod)
      never suffer from the branch problem: position data directly encodes the
      integrated curvature state without periodicity.

    DERIVATION for constant-curvature (PCK0) arc:
      x1 = L * (1 - cos(m0)) / m0
      z1 = L * sin(m0) / m0

      => atan2(x1, z1) = atan2(1-cos(m0), sin(m0))
                       = atan2(2*sin^2(m0/2), 2*sin(m0/2)*cos(m0/2))
                       = atan2(sin(m0/2), cos(m0/2))
                       = m0 / 2

      => m0 = 2 * atan2(x1, z1)       [exact for PCK0 circular arc]

    This covers |m0| < 2*pi with no unwrapping and no multi-start.
    For PCK1/PCK2, this is a consistent starting point for the cascade.
    """
    p1 = Rz(delta_init) @ np.asarray(p_b, float)
    x1, z1 = float(p1[0]), float(p1[2])
    return 2.0 * math.atan2(x1, z1)


def tendon_offsets_Rp(Rp):
    phi = np.array([0.0, 0.5*np.pi, np.pi, 1.5*np.pi])
    r = np.stack([Rp*np.cos(phi), Rp*np.sin(phi), np.zeros_like(phi)], axis=1)
    return r

def tip_moment_from_tensions(q, Rp):
    """Compute tip moment from tendon tensions (result is in base frame {b})."""
    r = tendon_offsets_Rp(Rp)
    ez = np.array([0, 0, 1.0])
    M = np.zeros(3)
    for i in range(4):
        M += np.cross(r[i], q[i]*ez)
    return M   # (Mx, My, 0) in {b}

# =====================================================================
#  SO(3) helpers
# =====================================================================

def so3_log_vee(R):
    """
    SO(3) logarithmic map -> axis-angle vector (3,).
    Typically called with R = R_pred.T @ R_meas (error rotation).
    Returns omega s.t.  expm(hat(omega)) = R.
    """
    trace_R = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = math.acos(trace_R)
    if abs(theta) < 1e-9:
        return np.zeros(3)
    return (theta / (2.0 * math.sin(theta))) * np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1]
    ])

def perturb_rotation(R, sig_rot):
    """
    Apply a small random SO(3) perturbation to rotation matrix R.
    sig_rot (rad): std-dev of the rotation-vector components.
    """
    omega = sig_rot * np.random.randn(3)
    angle = np.linalg.norm(omega)
    if angle < 1e-14:
        return R.copy()
    axis = omega / angle
    K = np.array([[0.0, -axis[2], axis[1]],
                  [axis[2], 0.0, -axis[0]],
                  [-axis[1], axis[0], 0.0]])
    dR = np.eye(3) + math.sin(angle)*K + (1.0 - math.cos(angle))*(K @ K)
    return dR @ R

# =====================================================================
#  Planar elastica — ground-truth model (inextensible, in-plane)
# =====================================================================
# All positions/angles live in frame {1} (the bending-plane frame).
# Loads: Fx1, Fz1 — force components in frame {1} (no out-of-plane force).
# The model is the classical INEXTENSIBLE Euler elastica:
#   dx/ds = sin(theta),  dz/ds = cos(theta)  =>  |tangent| = 1 everywhere.

def integrate_planar_elastica(L, EI, Fx1, Fz1=0.0, kappa0=0.0, N=1500):
    """
    Integrate the planar Euler elastica (inextensible) in frame {1}.
    Fx1, Fz1: external tip-force components in frame {1}.
    Returns dict {s, theta, kappa, x, z} — all in frame {1}, SI units.
    """
    s  = np.linspace(0.0, L, N)
    ds = s[1] - s[0]
    theta = np.zeros(N); kappa = np.zeros(N)
    x     = np.zeros(N); z     = np.zeros(N)

    def deriv(y):
        th, kap, xx, zz = y
        tx = math.sin(th); tz = math.cos(th)
        return np.array([kap,
                         (tx*Fz1 - tz*Fx1) / EI,
                         tx, tz], dtype=float)

    y = np.array([0.0, kappa0, 0.0, 0.0], dtype=float)
    for i in range(N - 1):
        k1 = deriv(y);            k2 = deriv(y + 0.5*ds*k1)
        k3 = deriv(y + 0.5*ds*k2); k4 = deriv(y + ds*k3)
        y = y + (ds/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        theta[i+1], kappa[i+1], x[i+1], z[i+1] = y

    return {"s": s, "theta": theta, "kappa": kappa, "x": x, "z": z}


def shoot_kappa0_for_target_tip_kappa(L, EI, Fx1, Fz1, kappaL_target,
                                       N=1500, max_iter=60, tol=1e-10):
    """
    Secant-method BVP: find kappa(0) such that kappa(L) = kappaL_target.
    [Fix 7] Safer secant update: step_limit prevents runaway steps, isfinite
    guard protects against NaN/Inf from degenerate secant denominators.
    """
    def res(k0):
        sol = integrate_planar_elastica(L, EI, Fx1, Fz1, kappa0=k0, N=N)
        return sol["kappa"][-1] - kappaL_target, sol

    guess = float(kappaL_target)
    k0_a = 0.7*guess if guess != 0 else 0.0
    k0_b = 1.3*guess if guess != 0 else 1e-6

    fa, sola = res(k0_a); fb, solb = res(k0_b)
    if abs(fa) < tol: return k0_a, sola
    if abs(fb) < tol: return k0_b, solb

    # Step limit: cap each secant step to 50× the scale of the target curvature
    # to avoid runaway corrections when the secant denominator is near zero.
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


def gt_inplane_shape(L, E, r_backbone, Rp, tensions, Fx1, Fz1,
                     lock_delta=False, delta_user=-math.pi/4, N=1500):
    """
    Compute GT in-plane shape in frame {1}.
    Fx1, Fz1: tip-force components IN FRAME {1}.
    Returns (x1, z1, delta_gt, sol) — x1, z1 in frame {1}.
    """
    I       = math.pi * r_backbone**4 / 4.0
    EI      = E * I
    M_tip   = tip_moment_from_tensions(tensions, Rp)
    M_mag   = float(np.linalg.norm(M_tip[:2]))
    delta_gt = delta_user if lock_delta else delta_from_tensions(tensions)
    k0, sol = shoot_kappa0_for_target_tip_kappa(
        L, EI, Fx1, Fz1, M_mag/EI, N=N)
    return sol["x"], sol["z"], delta_gt, sol


def gt_tip_pose_base(sol, delta):
    """
    Convert GT planar solution (frame {1}) to 6D tip pose in base frame {b}.
      p_b = Rz(-delta) @ [x_tip, 0, z_tip]
      R_b = Rz(-delta) @ Ry(theta_tip)
    Returns (p_b, R_b).
    """
    R_1b = Rz(-delta)
    p_b  = R_1b @ np.array([sol["x"][-1], 0.0, sol["z"][-1]])
    R_b  = R_1b @ Ry(float(sol["theta"][-1]))
    return p_b, R_b

# =====================================================================
#  PCK integration (frame {1}, normalised arc-length s in [0,1])
# =====================================================================

def kappa_poly(S, s, order):
    s = float(s)
    if order == 0: return S[0]
    if order == 1: return S[0] + S[1]*s
    if order == 2: return S[0] + S[1]*s + S[2]*(s**2)
    raise ValueError("order must be 0, 1, or 2")


def integrate_shape_pck(S, order, L, s_eval=None,
                        rtol=1e-10, atol=1e-12, method="DOP853"):
    """
    Integrate PCK shape in frame {1} (normalised arc-length s in [0,1]).
    Returns (s_norm, x_m, z_m, theta_rad) — positions in metres, angles in rad.
    """
    def f(s, y):
        x, z, th = y
        return [L*math.sin(th), L*math.cos(th), kappa_poly(S, s, order)]
    if s_eval is None: s_eval = np.linspace(0.0, 1.0, 600)
    sol = solve_ivp(f, (0.0, 1.0), [0.0, 0.0, 0.0], method=method,
                    t_eval=s_eval, rtol=rtol, atol=atol,
                    dense_output=False, max_step=1e-2)
    if not sol.success:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")
    return sol.t, sol.y[0], sol.y[1], sol.y[2]


def predict_tip_pose_base(S_modal, delta, order, L):
    """
    Predict 6D tip pose in base frame {b} from PCK modal params + delta.
    Returns (p_b, R_b).
    """
    _, x1, z1, th1 = integrate_shape_pck(S_modal, order, L,
                                          s_eval=np.array([0.0, 1.0]))
    R_1b = Rz(-delta)
    p_b  = R_1b @ np.array([float(x1[-1]), 0.0, float(z1[-1])])
    R_b  = R_1b @ Ry(float(th1[-1]))
    return p_b, R_b


def reconstruct_curve_base(S_modal, delta, order, L, Nsamp=300):
    """
    Reconstruct full curve in base frame {b}.
    Returns (xb, yb, zb, theta_1, s_norm) — positions in base, angles in {1}.
    """
    s_eval = np.linspace(0.0, 1.0, Nsamp)
    _, x1, z1, th1 = integrate_shape_pck(S_modal, order, L, s_eval=s_eval)
    R_1b = Rz(-delta)
    pb   = R_1b @ np.vstack([x1, np.zeros_like(x1), z1])   # 3 x Nsamp
    return pb[0], pb[1], pb[2], th1, s_eval

# =====================================================================
#  PCK state packing / unpacking
# =====================================================================

def circular_std(angles):
    """Circular standard deviation (Mardia & Jupp) for an array of angles in radians."""
    angles = np.asarray(angles, float)
    R = np.clip(np.hypot(np.mean(np.cos(angles)), np.mean(np.sin(angles))), 1e-12, 1.0)
    return np.sqrt(-2.0 * np.log(R))


def pack_state(S_modal, delta):
    """Pack [m0,..., delta] into a 1D state vector."""
    return np.append(np.asarray(S_modal, float), float(delta))

def unpack_state(state, order):
    """
    Unpack state of length (order+2) into (S_modal, delta).
    S_modal has length (order+1); delta is the last element.
    """
    return state[:order+1], float(state[order+1])

# =====================================================================
#  6-D PCK residual and joint estimator
# =====================================================================

def residual_tip_6d(state, order, p_meas, R_meas, L, wp, wR, reg=0.0):
    """
    6D residual in base frame {b}:
      [wp*(p_pred - p_meas),  wR*log_vee(R_pred.T @ R_meas)]  — shape (6,)
    Plus optional L2 regularisation on higher-order modal coefficients:
      [reg * m1,  (reg * m2)]                                  — shape (order,)
    m1, m2 are penalised (not m0) to bias toward physically simple shapes.
    reg = 0 disables regularisation.
    """
    S_modal, delta = unpack_state(state, order)
    p_pred, R_pred = predict_tip_pose_base(S_modal, delta, order, L)
    dp = p_pred - p_meas
    dR = so3_log_vee(R_pred.T @ R_meas)
    r  = np.hstack([wp * dp, wR * dR])
    if reg > 0.0 and order >= 1:
        r = np.hstack([r, reg * S_modal[1:]])
    return r


def estimate_pck_6d(order, state0, p_meas, R_meas, L, wp, wR,
                    reg=0.0, delta_bounds=None):
    """
    [Fix 5] Jointly estimate [m0, (m1, m2,) delta] from 6D tip pose in {b}.
    state0:       initial guess, length (order+2).
    reg:          L2 regularisation weight on m1, m2 (0 = off).
    delta_bounds: if (lo, hi) tuple, adds bounds on delta only via 'dogbox';
                  if None, uses unconstrained 'lm'.
    Returns (state, success: bool, resnorm: float).
    """
    rfun = lambda st: residual_tip_6d(st, order, p_meas, R_meas, L, wp, wR, reg)
    state0 = np.asarray(state0, float)

    if delta_bounds is not None:
        # Build full bounds vectors: modal coefficients unbounded, delta bounded
        lo = np.full(len(state0), -np.inf)
        hi = np.full(len(state0),  np.inf)
        lo[-1] = delta_bounds[0]
        hi[-1] = delta_bounds[1]
        state0 = np.minimum(np.maximum(state0, lo), hi)  # clamp to bounds (Fix 8)
        res = least_squares(rfun, state0, method='dogbox',
                            bounds=(lo, hi),
                            xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=1000)
    else:
        res = least_squares(rfun, state0, method='lm',
                            xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=800)

    resnorm = float(np.linalg.norm(res.fun))
    return res.x, bool(res.success), resnorm

# =====================================================================
#  Virtual-work Jacobians (used for force estimation)
# =====================================================================

def theta_poly_pw(S, s):
    """Integrated curvature -> angle theta(s) in frame {1}."""
    s  = np.asarray(s)
    m0 = S[0]
    m1 = S[1] if len(S) > 1 else 0.0
    m2 = S[2] if len(S) > 2 else 0.0
    return m0*s + 0.5*m1*s**2 + (1.0/3.0)*m2*s**3


def grad_U(S, E, I, L):
    """Gradient of elastic potential energy w.r.t. [m0, m1, m2, delta]."""
    m0 = S[0]
    m1 = S[1] if len(S) > 1 else 0.0
    m2 = S[2] if len(S) > 2 else 0.0
    c0 = (m0           + 0.5*m1          + (1.0/3.0)*m2)
    c1 = (0.5*m0        + (1.0/3.0)*m1   + 0.25*m2)
    c2 = ((1.0/3.0)*m0  + 0.25*m1        + 0.2*m2)
    return (E*I/L) * np.array([c0, c1, c2, 0.0], dtype=float)


def build_JpS(S, L, delta, n_int=400):
    """3x4 Jacobian: d(tip_pos_{b}) / d[m0, m1, m2, delta]."""
    s      = np.linspace(0.0, 1.0, n_int)
    th     = theta_poly_pw(S, s)
    cos_th, sin_th = np.cos(th), np.sin(th)
    X      = L * np.trapz(sin_th, s)   # tip x in frame {1}

    def col_plane(dth_dm):
        return L * np.array([np.trapz(cos_th*dth_dm, s),
                              0.0,
                              np.trapz(-sin_th*dth_dm, s)])

    R    = Rz(-delta)
    col0 = R @ col_plane(s)
    col1 = R @ col_plane(0.5*s**2)
    col2 = R @ col_plane((1.0/3.0)*s**3)
    cold = R @ np.array([0.0, -X, 0.0])   # d p_tip_b / d delta

    return np.column_stack([col0, col1, col2, cold])   # 3x4


def build_JqS(S, Rp, delta):
    """4x4 Jacobian: d(tendon_displacements) / d[m0, m1, m2, delta]."""
    th_end = (S[0]
              + 0.5*(S[1] if len(S) > 1 else 0.0)
              + (1.0/3.0)*(S[2] if len(S) > 2 else 0.0))
    phi = np.array([0.0, 0.5*np.pi, np.pi, 1.5*np.pi], dtype=float)
    sig = phi + delta
    c = np.cos(sig); s = np.sin(sig)
    J = np.zeros((4, 4), dtype=float)
    J[:, 0] =  Rp * c
    J[:, 1] =  0.5 * Rp * c
    J[:, 2] =  (1.0/3.0) * Rp * c
    J[:, 3] = -Rp * th_end * s
    return J

# =====================================================================
#  2D wrench solver — returns force IN FRAME {1}
# =====================================================================

def solve_wrench_vw_plane2(S, E, I, L, Rp, tau_4, delta, lam=0.0):
    """
    Virtual-work 2D solver using translational sensitivity only.
    S: 4-element vector [m0, m1, m2, delta].
    Returns (Fx1_est, Fz1_est) — estimated force IN FRAME {1}.
    NOTE: This solver assumes the external load has no out-of-plane component
    and no torques, consistent with the GT model assumptions.
    """
    S   = np.asarray(S, float).ravel()
    tau = np.asarray(tau_4, float).reshape(4,)
    JpS = build_JpS(S, L, delta)
    JqS = build_JqS(S, Rp, delta)
    gU  = grad_U(S, E, I, L).reshape(4,)
    # Direction vectors of Fx1 and Fz1 expressed in base frame {b}:
    Bx  = np.array([math.cos(-delta), math.sin(-delta), 0.0], dtype=float)
    Bz  = np.array([0.0, 0.0, 1.0], dtype=float)
    A   = np.column_stack([JpS.T @ Bx, JpS.T @ Bz])   # 4x2
    rhs = gU - (JqS.T @ tau)
    if lam > 0:
        A_aug   = np.vstack([A,   math.sqrt(lam)*np.eye(2)])
        rhs_aug = np.hstack([rhs, np.zeros(2)])
        sol, *_ = np.linalg.lstsq(A_aug, rhs_aug, rcond=None)
    else:
        sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    return float(sol[0]), float(sol[1])

# =====================================================================
#  6D wrench solver — base frame, with rotated prior / weights
# =====================================================================

def pinv_svd(A, rtol=1e-5):
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    if s.size == 0:
        return np.zeros_like(A.T), (U, s, Vt, 0.0)
    tol   = rtol * (s[0] if s.size > 0 else 1.0)
    s_inv = np.where(s > tol, 1.0/s, 0.0)
    return (Vt.T * s_inv) @ U.T, (U, s, Vt, tol)


def build_WB_F0B(delta, Fx1_prev=0.0, Fz1_prev=0.0,
                 eps_inplane=1e-6, lam_perp=1e6, lam_M=1e6):
    """Build prior wrench F0 and weight matrix W in base frame {b}."""
    R  = Rz(-delta)
    T  = blkdiag(R, R)
    Tt = blkdiag(R.T, R.T)
    W1 = np.diag([eps_inplane, lam_perp, eps_inplane, lam_M, lam_M, lam_M])
    F0_1 = np.array([Fx1_prev, 0.0, Fz1_prev, 0.0, 0.0, 0.0], dtype=float)
    return Tt @ W1 @ T, T @ F0_1


def solve_wrench_vw_6d(S, E, I, L, Rp, tau_4, delta,
                       eps_inplane=1e-6, lam_perp=1e6, lam_M=1e6,
                       rtol_pinv=1e-5):
    """
    [Fix 3] Virtual-work wrench solver in base frame {b}.
    S: 4-element vector [m0, m1, m2, delta].
    Returns F_B: [FxB, FyB, FzB, MxB, MyB, MzB] in {b}.

    IMPORTANT LIMITATION:
      The rotational virtual-work rows of JxS6 are set to ZERO:
          JxS6 = vstack([JpS, zeros(3,4)])
      This means the system A = JxS6.T has rank <= 3, so the 4 equilibrium
      equations constrain at most 3 force DOFs.  The 3 moment components
      (MxB, MyB, MzB) and the out-of-plane force FyB lie in the nullspace and
      are NOT independently observable from the tendon tensions alone.
      They are filled by the weighted prior (lam_M, lam_perp), which simply
      regularises them toward zero in frame {1}.  Do NOT interpret the returned
      moment values as independent reconstructions.
      The force components (FxB, FyB, FzB) in the bending plane ARE
      observable (rank 2 from the two in-plane translational DOFs), and FyB
      is soft-constrained to zero via lam_perp.
    """
    S   = np.asarray(S, float).ravel()
    tau = np.asarray(tau_4, float).reshape(4,)

    JpS  = build_JpS(S, L, delta)
    JqS  = build_JqS(S, Rp, delta)
    gU   = grad_U(S, E, I, L).reshape(4,)
    # Rotational rows are zero — translational VW only (see docstring above)
    JxS6 = np.vstack([JpS, np.zeros((3, 4))])   # 6x4
    A    = JxS6.T                                 # 4x6
    b    = gU - (JqS.T @ tau)

    alpha = 1.0 / L   # moment scale for numerical balance
    S6    = np.diag([1, 1, 1, alpha, alpha, alpha])
    Sinv  = np.diag([1, 1, 1, 1/alpha, 1/alpha, 1/alpha])

    W_B, F0_B = build_WB_F0B(delta, eps_inplane=eps_inplane,
                              lam_perp=lam_perp, lam_M=lam_M)
    A_s  = A   @ np.linalg.inv(S6)
    F0_t = S6  @ F0_B
    W_t  = np.linalg.inv(S6).T @ W_B @ np.linalg.inv(S6)

    Aplus, (U, s, Vt, tol) = pinv_svd(A_s, rtol=rtol_pinv)
    Fp_t = Aplus @ b

    r    = int(np.sum(s > tol))
    N_ns = Vt.T[:, r:] if r < Vt.T.shape[0] else np.zeros((6, 0))

    if N_ns.shape[1] > 0:
        Omega      = N_ns.T @ W_t @ N_ns
        Omegaplus, _ = pinv_svd(Omega, rtol=rtol_pinv)
        eta        = Omegaplus @ (N_ns.T @ W_t @ (F0_t - Fp_t))
        F_t        = Fp_t + N_ns @ eta
    else:
        F_t = Fp_t

    return Sinv @ F_t   # [FxB, FyB, FzB, MxB, MyB, MzB] in {b}

# =====================================================================
#  Tension noise helper
# =====================================================================

def _sample_noisy_tension(tau_true, sig_tau, bias_tau, scale_tau):
    """
    Generate one noisy tension sample.
    If bias_tau == 0, a small random bias in [-0.05, 0.05] N is added per tendon.
    """
    tau_true = np.asarray(tau_true, float).reshape(4,)
    b_t = (np.full(4, bias_tau, float) if abs(bias_tau) > 1e-12
           else np.random.uniform(-0.05, 0.05, size=4))
    eps = np.random.normal(0.0, scale_tau, size=4) if abs(scale_tau) > 0 else 0.0
    return np.clip((1.0 + eps)*tau_true + b_t
                   + np.random.normal(0.0, sig_tau, size=4), 0.0, None)

# =====================================================================
#  Shape error helpers (base frame)
# =====================================================================

def interp_gt_on_unit_s(sol_gt, L, s_eval_unit):
    s_norm = sol_gt["s"] / L
    x_gt   = np.interp(s_eval_unit, s_norm, sol_gt["x"])
    z_gt   = np.interp(s_eval_unit, s_norm, sol_gt["z"])
    th_gt  = np.interp(s_eval_unit, s_norm, sol_gt["theta"])
    return x_gt, z_gt, th_gt


def shape_metrics_base(S_modal, delta_est, order, L, sol_gt, delta_gt, Ns=200):
    """
    Compare estimated and GT shapes in base frame {b}.
    Returns (tip_pos_mm, tip_rot_deg, shape_pos_mm, shape_rot_deg).
    """
    s_eval = np.linspace(0.0, 1.0, Ns)
    _, xh, zh, thh = integrate_shape_pck(S_modal, order, L, s_eval=s_eval)
    R_est = Rz(-delta_est)
    p_est = R_est @ np.vstack([xh, np.zeros_like(xh), zh])   # 3 x Ns

    xg, zg, thg = interp_gt_on_unit_s(sol_gt, L, s_eval)
    R_gt  = Rz(-delta_gt)
    p_gt  = R_gt  @ np.vstack([xg, np.zeros_like(xg), zg])   # 3 x Ns

    tip_pos_mm  = 1e3 * float(np.linalg.norm(p_est[:, -1] - p_gt[:, -1]))

    R_tip_est = R_est @ Ry(float(thh[-1]))
    R_tip_gt  = R_gt  @ Ry(float(thg[-1]))
    tip_rot_deg = float(np.linalg.norm(so3_log_vee(R_tip_est.T @ R_tip_gt))) * 180.0/math.pi

    shape_pos_mm  = 1e3 * float(np.mean(np.linalg.norm(p_est - p_gt, axis=0)))
    rot_errs = [np.linalg.norm(so3_log_vee(
                    (R_est @ Ry(float(thh[i]))).T @ (R_gt @ Ry(float(thg[i])))))
                for i in range(Ns)]
    shape_rot_deg = float(np.mean(rot_errs)) * 180.0/math.pi

    return tip_pos_mm, tip_rot_deg, shape_pos_mm, shape_rot_deg

# =====================================================================
#  Plotting helpers
# =====================================================================

def _draw_arrow(ax, x0, z0, Fx, Fz, L, arrow_scale, color='purple'):
    nrm = math.hypot(Fx, Fz)
    if nrm == 0: return
    length = arrow_scale * L * nrm
    xt = x0 + length * Fx / nrm
    zt = z0 + length * Fz / nrm
    ax.annotate('', xy=(xt, zt), xytext=(x0, z0),
                arrowprops=dict(arrowstyle='-|>', lw=2.0, color=color),
                zorder=8, annotation_clip=False)
    ax.plot([x0, xt], [z0, zt], alpha=0)


def _plot_one_cell(ax, L, E, r, Rp, q, Fx1, Fz1,
                   NTRIALS, sig_x, sig_z, sig_th, sig_y,
                   wp, wR, reg,
                   lock_delta, delta_user, delta_bounds,
                   arrow_scale, style_pck_lw,
                   gt_markers, gt_construction,
                   fs_label, fs_tick,
                   sig_tau, bias_tau, scale_tau,
                   shape_records, shape_N,
                   collect_forces=False, force_records=None,
                   case_idx=1, r_idx=0, c_idx=0,
                   title_prefix="Config.", fs_title=12.0,
                   solver="full6d",
                   eps_inplane=1e-6, lam_perp=1e6, lam_M=1e6,
                   rtol_pinv=1e-5):
    """
    Plot one sub-panel.
    Fx1, Fz1: GT tip-force components IN FRAME {1}.
    Curves plotted in x–z projection of base frame {b}.
    """
    # ----------------------------------------------------------------
    # 1. GT shape (frame {1}) and GT tip pose (base frame {b})
    # ----------------------------------------------------------------
    x_gt1, z_gt1, delta_gt, sol = gt_inplane_shape(
        L, E, r, Rp, q, Fx1, Fz1, lock_delta, delta_user)
    p_b_gt, R_b_gt = gt_tip_pose_base(sol, delta_gt)

    # GT shape projected to base frame x–z for 2D plotting
    R_1b   = Rz(-delta_gt)
    p_gt_b = R_1b @ np.vstack([x_gt1, np.zeros_like(x_gt1), z_gt1])
    x_gt_b, z_gt_b = p_gt_b[0], p_gt_b[2]

    # GT wrench rotated to base frame for arrow display and CSV
    Fgt_1 = np.array([Fx1, 0.0, Fz1])
    Fgt_B = np.hstack([R_1b @ Fgt_1, np.zeros(3)])  # [FxB,FyB,FzB, 0,0,0]

    # Tension-based delta (warm-start only — never used as final estimate)
    delta_init = delta_gt if lock_delta else delta_from_tensions(q)

    I_bb = math.pi * r**4 / 4.0

    # ----------------------------------------------------------------
    # [Fix 2] Per-trial loop: estimate shape + force for every trial
    # ----------------------------------------------------------------
    trial_states0, trial_states1, trial_states2 = [], [], []
    trial_resnorms0, trial_resnorms1, trial_resnorms2 = [], [], []
    trial_ok0, trial_ok1, trial_ok2 = [], [], []
    # Force collections (only filled if collect_forces)
    trial_F0, trial_F1, trial_F2 = [], [], []   # each entry: 6-vector in {b}

    for _ in range(NTRIALS):
        # ---- noisy 6D tip pose in base frame ----
        p_noisy = p_b_gt + np.array([sig_x * np.random.randn(),
                                      sig_y * np.random.randn(),
                                      sig_z * np.random.randn()])
        R_noisy = perturb_rotation(R_b_gt, sig_th)

        # ---- [Fix 6] Position-based branch-safe initialization ----
        # Use tip POSITION (not rotation) to seed m0 for PCK0.
        # Position is non-periodic: m0 = 2*atan2(x1,z1) covers |m0| < 2*pi
        # without any unwrapping.  This is the same reason the 2D estimator
        # (which fits position along the rod) never encounters branch ambiguity.
        # The cascade then propagates the correct branch into PCK1 and PCK2.
        theta0 = m0_from_tip_position(p_noisy, delta_init)
        s0, ok0, rn0 = estimate_pck_6d(
            0, pack_state([theta0], delta_init),
            p_noisy, R_noisy, L, wp, wR, reg, delta_bounds)
        trial_states0.append(s0); trial_ok0.append(ok0); trial_resnorms0.append(rn0)

        # PCK1: cascade from PCK0 — already on the correct branch.
        Sm0_w, d0_w = unpack_state(s0, 0)
        s1, ok1, rn1 = estimate_pck_6d(
            1, pack_state([Sm0_w[0], 0.0], d0_w),
            p_noisy, R_noisy, L, wp, wR, reg, delta_bounds)
        trial_states1.append(s1); trial_ok1.append(ok1); trial_resnorms1.append(rn1)

        # PCK2: cascade from PCK1 — already on the correct branch.
        Sm1_w, d1_w = unpack_state(s1, 1)
        s2, ok2, rn2 = estimate_pck_6d(
            2, pack_state([Sm1_w[0], Sm1_w[1], 0.0], d1_w),
            p_noisy, R_noisy, L, wp, wR, reg, delta_bounds)
        trial_states2.append(s2); trial_ok2.append(ok2); trial_resnorms2.append(rn2)

        # ---- per-trial force estimation ----
        if collect_forces and force_records is not None:
            tau_meas = _sample_noisy_tension(q, sig_tau, bias_tau, scale_tau)

            Sm0_t, d0_t = unpack_state(s0, 0)
            Sm1_t, d1_t = unpack_state(s1, 1)
            Sm2_t, d2_t = unpack_state(s2, 2)

            S0_ext = np.array([Sm0_t[0], 0.0,    0.0,    d0_t], float)
            S1_ext = np.array([Sm1_t[0], Sm1_t[1], 0.0,  d1_t], float)
            S2_ext = np.array([Sm2_t[0], Sm2_t[1], Sm2_t[2], d2_t], float)

            if solver == "plane2":
                Fx0_1, Fz0_1 = solve_wrench_vw_plane2(S0_ext, E, I_bb, L, Rp, tau_meas, d0_t)
                Fx1_1, Fz1_1 = solve_wrench_vw_plane2(S1_ext, E, I_bb, L, Rp, tau_meas, d1_t)
                Fx2_1, Fz2_1 = solve_wrench_vw_plane2(S2_ext, E, I_bb, L, Rp, tau_meas, d2_t)
                # Convert frame-{1} forces to base frame for comparison
                trial_F0.append(np.hstack([Rz(-d0_t) @ np.array([Fx0_1, 0.0, Fz0_1]), np.zeros(3)]))
                trial_F1.append(np.hstack([Rz(-d1_t) @ np.array([Fx1_1, 0.0, Fz1_1]), np.zeros(3)]))
                trial_F2.append(np.hstack([Rz(-d2_t) @ np.array([Fx2_1, 0.0, Fz2_1]), np.zeros(3)]))
            else:
                trial_F0.append(solve_wrench_vw_6d(S0_ext, E, I_bb, L, Rp, tau_meas, d0_t,
                                                    eps_inplane, lam_perp, lam_M, rtol_pinv))
                trial_F1.append(solve_wrench_vw_6d(S1_ext, E, I_bb, L, Rp, tau_meas, d1_t,
                                                    eps_inplane, lam_perp, lam_M, rtol_pinv))
                trial_F2.append(solve_wrench_vw_6d(S2_ext, E, I_bb, L, Rp, tau_meas, d2_t,
                                                    eps_inplane, lam_perp, lam_M, rtol_pinv))

    # ----------------------------------------------------------------
    # [Fix 1] Aggregate shape states: circular mean for delta
    # ----------------------------------------------------------------
    S0m = mean_states_with_delta(trial_states0, 0)
    S1m = mean_states_with_delta(trial_states1, 1)
    S2m = mean_states_with_delta(trial_states2, 2)

    Sm0, delta0_est = unpack_state(S0m, 0)
    Sm1, delta1_est = unpack_state(S1m, 1)
    Sm2, delta2_est = unpack_state(S2m, 2)

    # ----------------------------------------------------------------
    # 4. Reconstruct curves in base frame and plot (x–z projection)
    # ----------------------------------------------------------------
    xb0, _, zb0, _, _ = reconstruct_curve_base(Sm0, delta0_est, 0, L)
    xb1, _, zb1, _, _ = reconstruct_curve_base(Sm1, delta1_est, 1, L)
    xb2, _, zb2, _, _ = reconstruct_curve_base(Sm2, delta2_est, 2, L)

    ax.plot(xb0, zb0, 'r-', lw=style_pck_lw, label='PCK0')
    ax.plot(xb1, zb1, 'g-', lw=style_pck_lw, label='PCK1')
    ax.plot(xb2, zb2, 'b-', lw=style_pck_lw, label='PCK2')

    if gt_markers > 0:
        idx = np.unique(np.linspace(0, len(x_gt_b)-1, gt_markers, dtype=int))
        if gt_construction and len(idx) > 1:
            ax.plot(x_gt_b[idx], z_gt_b[idx], color='#666', ls='--',
                    lw=1.0, alpha=0.9, label='GT (shape)')
        ax.plot(x_gt_b[idx], z_gt_b[idx], 'ko', ms=3.8, mfc='w',
                mew=0.9, label='GT markers')
    else:
        ax.plot(x_gt_b, z_gt_b, 'k-', lw=2.6, label='GT')

    ax.plot(p_b_gt[0], p_b_gt[2], 'ko', ms=6, mfc='w', mew=1.4)
    # GT force arrow: F is in frame {1}, rotate to base for display
    _draw_arrow(ax, p_b_gt[0], p_b_gt[2],
                Fgt_B[0], Fgt_B[2], L, arrow_scale, color='purple')

    # ----------------------------------------------------------------
    # 5. Shape metrics (base frame) — always computed and printed
    # ----------------------------------------------------------------
    t0p, t0r, s0p, s0r = shape_metrics_base(Sm0, delta0_est, 0, L, sol, delta_gt, Ns=shape_N)
    t1p, t1r, s1p, s1r = shape_metrics_base(Sm1, delta1_est, 1, L, sol, delta_gt, Ns=shape_N)
    t2p, t2r, s2p, s2r = shape_metrics_base(Sm2, delta2_est, 2, L, sol, delta_gt, Ns=shape_N)

    # [Fix 5] Diagnostic summary
    lbl = f"{title_prefix} {r_idx+1}-{c_idx+1}"
    all_d = ([unpack_state(s, 0)[1] for s in trial_states0]
             + [unpack_state(s, 1)[1] for s in trial_states1]
             + [unpack_state(s, 2)[1] for s in trial_states2])
    delta_spread_deg = float(np.degrees(circular_std(all_d)))
    rn_mean = [np.mean(trial_resnorms0), np.mean(trial_resnorms1), np.mean(trial_resnorms2)]
    all_ok  = all(trial_ok0) and all(trial_ok1) and all(trial_ok2)

    print(f"\n[{lbl}]  Fx1={Fx1:.2f} N  Fz1={Fz1:.2f} N  "
          f"delta_gt={math.degrees(delta_gt):.1f}°")
    print(f"  delta_est (mean): PCK0={math.degrees(delta0_est):.1f}°  "
          f"PCK1={math.degrees(delta1_est):.1f}°  "
          f"PCK2={math.degrees(delta2_est):.1f}°  "
          f"[spread across all={delta_spread_deg:.1f}°]")
    print(f"  Tip pos err (mm): PCK0={t0p:.3f}  PCK1={t1p:.3f}  PCK2={t2p:.3f}")
    print(f"  Tip rot err (deg):PCK0={t0r:.3f}  PCK1={t1r:.3f}  PCK2={t2r:.3f}")
    print(f"  Resnorm (mean):   PCK0={rn_mean[0]:.2e}  "
          f"PCK1={rn_mean[1]:.2e}  PCK2={rn_mean[2]:.2e}  "
          f"opt_ok={all_ok}")
    if delta_spread_deg > 5.0:
        print(f"  WARNING: large delta spread ({delta_spread_deg:.1f}°) — "
              f"optimizer may be finding different local minima across trials.")

    if shape_records is not None:
        shape_records.append({
            "case_idx": case_idx, "subplot": lbl,
            "Fx1_gt": Fx1, "Fz1_gt": Fz1,
            "delta_gt_deg":   math.degrees(delta_gt),
            "delta0_est_deg": math.degrees(delta0_est),
            "delta1_est_deg": math.degrees(delta1_est),
            "delta2_est_deg": math.degrees(delta2_est),
            "delta_spread_deg": delta_spread_deg,
            "P0_opt_ok": all(trial_ok0), "P1_opt_ok": all(trial_ok1), "P2_opt_ok": all(trial_ok2),
            "P0_resnorm": rn_mean[0],    "P1_resnorm": rn_mean[1],    "P2_resnorm": rn_mean[2],
            "P0_tip_pos_mm":  t0p, "P0_tip_rot_deg":  t0r,
            "P1_tip_pos_mm":  t1p, "P1_tip_rot_deg":  t1r,
            "P2_tip_pos_mm":  t2p, "P2_tip_rot_deg":  t2r,
            "P0_shape_pos_mm": s0p, "P0_shape_rot_deg": s0r,
            "P1_shape_pos_mm": s1p, "P1_shape_rot_deg": s1r,
            "P2_shape_pos_mm": s2p, "P2_shape_rot_deg": s2r,
        })

    # ----------------------------------------------------------------
    # [Fix 2] Force records: mean ± std over per-trial estimates
    # ----------------------------------------------------------------
    if collect_forces and force_records is not None and len(trial_F0) > 0:
        F0_arr = np.vstack(trial_F0)   # (NTRIALS, 6)
        F1_arr = np.vstack(trial_F1)
        F2_arr = np.vstack(trial_F2)
        F0_mu = np.mean(F0_arr, axis=0); F0_sd = np.std(F0_arr, axis=0)
        F1_mu = np.mean(F1_arr, axis=0); F1_sd = np.std(F1_arr, axis=0)
        F2_mu = np.mean(F2_arr, axis=0); F2_sd = np.std(F2_arr, axis=0)

        rec = {
            "case_idx": case_idx, "subplot": lbl,
            # GT in frame {1} and base frame
            "Fx1_gt": Fx1, "Fz1_gt": Fz1,
            "FxB_gt": Fgt_B[0], "FyB_gt": Fgt_B[1], "FzB_gt": Fgt_B[2],
            "delta_gt_deg":   math.degrees(delta_gt),
            "delta0_est_deg": math.degrees(delta0_est),
            "delta1_est_deg": math.degrees(delta1_est),
            "delta2_est_deg": math.degrees(delta2_est),
        }
        for tag, mu, sd in [("pck0", F0_mu, F0_sd),
                             ("pck1", F1_mu, F1_sd),
                             ("pck2", F2_mu, F2_sd)]:
            rec.update({
                f"FxB_{tag}":     mu[0], f"FyB_{tag}":     mu[1], f"FzB_{tag}":     mu[2],
                f"MxB_{tag}":     mu[3], f"MyB_{tag}":     mu[4], f"MzB_{tag}":     mu[5],
                f"FxB_{tag}_std": sd[0], f"FyB_{tag}_std": sd[1], f"FzB_{tag}_std": sd[2],
                f"FxB_err_{tag}": mu[0]-Fgt_B[0],
                f"FyB_err_{tag}": mu[1]-Fgt_B[1],
                f"FzB_err_{tag}": mu[2]-Fgt_B[2],
            })
        force_records.append(rec)

    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='both', labelsize=fs_tick)
    ax.set_title(
        f"{title_prefix} {r_idx+1}-{c_idx+1}: "
        f"Fx1={Fx1:.2f}, Fz1={Fz1:.2f} N [frame{{1}}]",
        fontsize=fs_title)

# =====================================================================
#  Figure driver
# =====================================================================

def _force_grid_levels(Fx1_levels, Fz1_levels):
    grid = [[(float(Fx1), float(Fz1)) for Fx1 in Fx1_levels]
            for Fz1 in Fz1_levels]
    return grid, list(map(float, Fx1_levels)), list(map(float, Fz1_levels))


def _force_grid_compass3(Fx1_mag, Fz1_mag):
    Fx = float(Fx1_mag); Fz = float(Fz1_mag)
    grid = [[(-Fx, +Fz), (0.0, +Fz), (+Fx, +Fz)],
            [(-Fx,  0.0), (0.0,  0.0), (+Fx,  0.0)],
            [(-Fx, -Fz), (0.0, -Fz), (+Fx, -Fz)]]
    return grid, [-Fx, 0.0, +Fx], [+Fz, 0.0, -Fz]


def _compute_limits_for_grid(L, E, r, Rp, q, grid, lock_delta, delta_user):
    xmin, xmax, zmin, zmax = +np.inf, -np.inf, +np.inf, -np.inf
    for row in grid:
        for Fx1, Fz1 in row:
            x1, z1, dgt, _ = gt_inplane_shape(
                L, E, r, Rp, q, Fx1, Fz1, lock_delta, delta_user)
            pb = Rz(-dgt) @ np.vstack([x1, np.zeros_like(x1), z1])
            xmin = min(xmin, float(np.min(pb[0]))); xmax = max(xmax, float(np.max(pb[0])))
            zmin = min(zmin, float(np.min(pb[2]))); zmax = max(zmax, float(np.max(pb[2])))
    return xmin, xmax, zmin, zmax


def _plot_one_figure(L, E, r, Rp, q, grid,
                     NTRIALS, sig_x, sig_z, sig_th, sig_y, wp, wR, reg,
                     lock_delta, delta_user, delta_bounds, arrow_scale,
                     axis_mode, xlim_manual, zlim_manual, axis_margin,
                     style_pck_lw, gt_markers, gt_construction,
                     title_prefix, fs_title, fs_label, fs_tick, suptitle_on,
                     sig_tau, bias_tau, scale_tau,
                     shape_records, shape_N,
                     collect_forces=False, force_records=None, case_idx=1,
                     solver="full6d",
                     eps_inplane=1e-6, lam_perp=1e6, lam_M=1e6, rtol_pinv=1e-5):
    rows = len(grid)
    cols = len(grid[0]) if rows > 0 else 0

    maxF      = max(math.hypot(Fx1, Fz1) for row in grid for Fx1, Fz1 in row)
    arrow_pad = arrow_scale * L * maxF

    xlim_fixed = zlim_fixed = None
    if axis_mode == "fixed":
        xmn, xmx, zmn, zmx = _compute_limits_for_grid(
            L, E, r, Rp, q, grid, lock_delta, delta_user)
        dx = max(xmx - xmn, 1e-6); dz = max(zmx - zmn, 1e-6)
        xlim_fixed = (xmn - axis_margin*dx - arrow_pad,
                      xmx + axis_margin*dx + arrow_pad)
        zlim_fixed = (zmn - axis_margin*dz - arrow_pad,
                      zmx + axis_margin*dz + arrow_pad)

    share_axes = axis_mode in ["fixed", "auto"]
    fig, axes = plt.subplots(rows, cols,
                             figsize=(4.4*cols, 4.4*rows),
                             squeeze=False,
                             sharex=share_axes, sharey=share_axes,
                             constrained_layout=True)

    if suptitle_on:
        delta_deg = math.degrees(delta_user if lock_delta
                                 else delta_from_tensions(q))
        fig.suptitle(
            f"tau=[{q[0]:.1f},{q[1]:.1f},{q[2]:.1f},{q[3]:.1f}] N  |  "
            f"δ={delta_deg:.1f}°  |  {VERSION}",
            fontsize=fs_title)

    for r_idx in range(rows):
        for c_idx in range(cols):
            Fx1, Fz1 = grid[r_idx][c_idx]
            _plot_one_cell(
                axes[r_idx, c_idx], L, E, r, Rp, q, Fx1, Fz1,
                NTRIALS, sig_x, sig_z, sig_th, sig_y, wp, wR, reg,
                lock_delta, delta_user, delta_bounds, arrow_scale, style_pck_lw,
                gt_markers, gt_construction, fs_label, fs_tick,
                sig_tau, bias_tau, scale_tau,
                shape_records, shape_N,
                collect_forces=collect_forces, force_records=force_records,
                case_idx=case_idx, r_idx=r_idx, c_idx=c_idx,
                title_prefix=title_prefix, fs_title=fs_title,
                solver=solver, eps_inplane=eps_inplane,
                lam_perp=lam_perp, lam_M=lam_M, rtol_pinv=rtol_pinv)

            ax = axes[r_idx, c_idx]
            if axis_mode == "fixed" and xlim_fixed and zlim_fixed:
                ax.set_xlim(*xlim_fixed); ax.set_ylim(*zlim_fixed)
            elif axis_mode == "manual":
                ax.set_xlim(*xlim_manual); ax.set_ylim(*zlim_manual)
            elif axis_mode == "cell-tight":
                ax.set_aspect('equal', adjustable='datalim')
                ax.relim(); ax.autoscale_view(); ax.margins(x=0.02, y=0.02)

            ax.set_xlabel("" if r_idx < rows-1 else "x_b (m)", fontsize=fs_label)
            ax.set_ylabel("" if c_idx > 0   else "z_b (m)", fontsize=fs_label)

    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        axes[0][0].legend(handles, labels, loc='best', fontsize=fs_tick)

# =====================================================================
#  Public API
# =====================================================================

def plot_force_grids(L, E, r, Rp, tension_cases,
                     grid_mode="compass3", Fgrid_pairs=None,
                     Fx_levels=None, Fz_levels=None,
                     NTRIALS=1, sig_x=0.01, sig_z=0.01, sig_th=0.01, sig_y=None,
                     wp=None, wR=None, lock_delta=False, delta_user=math.pi/4,
                     arrow_scale=0.08, axis_mode="fixed",
                     xlim=None, zlim=None, axis_margin=0.05,
                     style_pck_lw=2.0, gt_markers=10, gt_construction=True,
                     title_prefix="Config.", fs_title=12.0,
                     fs_label=12.0, fs_tick=10.0, suptitle_on=False,
                     sig_tau=0.02, bias_tau=0.0, scale_tau=0.0,
                     shape_table=False, shape_table_path="shape_table.csv",
                     shape_overall_mae=False,
                     shape_overall_mae_path="shape_overall_mae.csv",
                     shape_N=200,
                     force_table=False, force_table_path="force_table.csv",
                     solver="full6d",
                     eps_inplane=1e-6, lam_perp=1e6, lam_M=1e6, rtol_pinv=1e-5,
                     reg=0.0, delta_bounds=None):

    if wR is None:    wR    = 1.0 / L
    if sig_y is None: sig_y = sig_x

    if axis_mode == "manual":
        if xlim is None or zlim is None:
            raise ValueError("axis-mode=manual requires --xlim and --zlim.")
        xlim_manual = list(map(float, json.loads(xlim)))
        zlim_manual = list(map(float, json.loads(zlim)))
        assert len(xlim_manual) == 2 and len(zlim_manual) == 2
    else:
        xlim_manual = zlim_manual = None

    force_records = [] if force_table  else None
    shape_records = [] if shape_table  else None

    for case_idx, q in enumerate(tension_cases, start=1):
        q = np.asarray(q, float)
        if grid_mode == "compass3":
            if not Fgrid_pairs:
                raise ValueError("compass3 mode needs --Fgrid pairs.")
            for (Fx1_mag, Fz1_mag) in Fgrid_pairs:
                grid, _, _ = _force_grid_compass3(Fx1_mag, Fz1_mag)
                _plot_one_figure(
                    L, E, r, Rp, q, grid,
                    NTRIALS, sig_x, sig_z, sig_th, sig_y, wp, wR, reg,
                    lock_delta, delta_user, delta_bounds, arrow_scale,
                    axis_mode, xlim_manual, zlim_manual, axis_margin,
                    style_pck_lw, gt_markers, gt_construction,
                    title_prefix, fs_title, fs_label, fs_tick, suptitle_on,
                    sig_tau, bias_tau, scale_tau,
                    shape_records, shape_N,
                    collect_forces=force_table, force_records=force_records,
                    case_idx=case_idx,
                    solver=solver, eps_inplane=eps_inplane,
                    lam_perp=lam_perp, lam_M=lam_M, rtol_pinv=rtol_pinv)
        elif grid_mode == "levels":
            if Fx_levels is None or Fz_levels is None:
                raise ValueError("levels mode needs --Fx_levels and --Fz_levels.")
            grid, _, _ = _force_grid_levels(Fx_levels, Fz_levels)
            _plot_one_figure(
                L, E, r, Rp, q, grid,
                NTRIALS, sig_x, sig_z, sig_th, sig_y, wp, wR, reg,
                lock_delta, delta_user, delta_bounds, arrow_scale,
                axis_mode, xlim_manual, zlim_manual, axis_margin,
                style_pck_lw, gt_markers, gt_construction,
                title_prefix, fs_title, fs_label, fs_tick, suptitle_on,
                sig_tau, bias_tau, scale_tau,
                shape_records, shape_N,
                collect_forces=force_table, force_records=force_records,
                case_idx=case_idx,
                solver=solver, eps_inplane=eps_inplane,
                lam_perp=lam_perp, lam_M=lam_M, rtol_pinv=rtol_pinv)
        else:
            raise ValueError("grid-mode must be 'compass3' or 'levels'.")

    # ----------------------------------------------------------------
    # CSV: shape table
    # ----------------------------------------------------------------
    if shape_table and shape_records:
        fieldnames = [
            "case_idx", "subplot", "Fx1_gt", "Fz1_gt",
            "delta_gt_deg", "delta0_est_deg", "delta1_est_deg", "delta2_est_deg",
            "delta_spread_deg",
            "P0_opt_ok", "P1_opt_ok", "P2_opt_ok",
            "P0_resnorm", "P1_resnorm", "P2_resnorm",
            "P0_tip_pos_mm",  "P0_tip_rot_deg",
            "P1_tip_pos_mm",  "P1_tip_rot_deg",
            "P2_tip_pos_mm",  "P2_tip_rot_deg",
            "P0_shape_pos_mm", "P0_shape_rot_deg",
            "P1_shape_pos_mm", "P1_shape_rot_deg",
            "P2_shape_pos_mm", "P2_shape_rot_deg",
        ]
        with open(shape_table_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for row in shape_records: w.writerow(row)

        arr = lambda k: np.array([row[k] for row in shape_records], float)
        mae = {k: float(np.mean(np.abs(arr(k)))) for k in [
            "P0_tip_pos_mm",  "P1_tip_pos_mm",  "P2_tip_pos_mm",
            "P0_tip_rot_deg", "P1_tip_rot_deg", "P2_tip_rot_deg",
            "P0_shape_pos_mm","P1_shape_pos_mm","P2_shape_pos_mm",
            "P0_shape_rot_deg","P1_shape_rot_deg","P2_shape_rot_deg",
        ]}
        print("\n=== Shape Error MAE over all configurations (base frame) ===")
        for tag, pre in [("PCK0","P0"), ("PCK1","P1"), ("PCK2","P2")]:
            print(f"  {tag}: tip_pos={mae[f'{pre}_tip_pos_mm']:.3f} mm, "
                  f"tip_rot={mae[f'{pre}_tip_rot_deg']:.3f} deg, "
                  f"shape_pos={mae[f'{pre}_shape_pos_mm']:.3f} mm, "
                  f"shape_rot={mae[f'{pre}_shape_rot_deg']:.3f} deg")

        if shape_overall_mae:
            with open(shape_overall_mae_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=[
                    "Method","MAE_tip_pos_mm","MAE_tip_rot_deg",
                    "MAE_shape_pos_mm","MAE_shape_rot_deg"])
                w.writeheader()
                for tag, pre in [("PCK0","P0"),("PCK1","P1"),("PCK2","P2")]:
                    w.writerow({"Method": tag,
                                "MAE_tip_pos_mm":    mae[f"{pre}_tip_pos_mm"],
                                "MAE_tip_rot_deg":   mae[f"{pre}_tip_rot_deg"],
                                "MAE_shape_pos_mm":  mae[f"{pre}_shape_pos_mm"],
                                "MAE_shape_rot_deg": mae[f"{pre}_shape_rot_deg"]})

    # ----------------------------------------------------------------
    # CSV: force table
    # ----------------------------------------------------------------
    if force_table and force_records:
        base_cols = [
            "case_idx","subplot","Fx1_gt","Fz1_gt",
            "FxB_gt","FyB_gt","FzB_gt",
            "delta_gt_deg","delta0_est_deg","delta1_est_deg","delta2_est_deg",
        ]
        force_cols = []
        for tag in ["pck0","pck1","pck2"]:
            force_cols += [
                f"FxB_{tag}", f"FyB_{tag}", f"FzB_{tag}",
                f"MxB_{tag}", f"MyB_{tag}", f"MzB_{tag}",
                f"FxB_{tag}_std", f"FyB_{tag}_std", f"FzB_{tag}_std",
                f"FxB_err_{tag}", f"FyB_err_{tag}", f"FzB_err_{tag}",
            ]
        headers = base_cols + force_cols
        with open(force_table_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=headers)
            w.writeheader()
            for row in force_records:
                w.writerow({k: row.get(k, "") for k in headers})

        def farr(k): return np.array([row.get(k, float('nan'))
                                       for row in force_records], float)
        print("\n=== Base-frame Force Error MAE (N) ===")
        for tag in ["pck0","pck1","pck2"]:
            ex = farr(f"FxB_err_{tag}"); ey = farr(f"FyB_err_{tag}"); ez = farr(f"FzB_err_{tag}")
            print(f"  {tag.upper()}: MAE(Fx)={np.nanmean(np.abs(ex)):.4f}  "
                  f"MAE(Fy)={np.nanmean(np.abs(ey)):.4f}  "
                  f"MAE(Fz)={np.nanmean(np.abs(ez)):.4f}")

    plt.show()

# =====================================================================
#  CLI
# =====================================================================

def main():
    ap = argparse.ArgumentParser(
        description=f"PCK vs GT — joint delta+modal estimation from 6D base-frame pose. [{VERSION}]")

    ap.add_argument("--L",  type=float, default=0.10)
    ap.add_argument("--E",  type=float, default=60e9)
    ap.add_argument("--r",  type=float, default=0.0005)
    ap.add_argument("--Rp", type=float, default=0.008)
    ap.add_argument("--tensions", type=str, default="[[2,2,0,0],[4,4,0,0]]")

    ap.add_argument("--grid-mode", type=str, default="compass3",
                    choices=["compass3","levels"])
    ap.add_argument("--Fgrid",    type=str, default="[[1.0,1.0]]",
                    help="[[Fx1_mag, Fz1_mag],...] — forces in frame {1}.")
    ap.add_argument("--Fx_levels", type=str, default=None)
    ap.add_argument("--Fz_levels", type=str, default=None)

    ap.add_argument("--NTRIALS", type=int,   default=5)
    ap.add_argument("--sig_x",   type=float, default=0.0005)
    ap.add_argument("--sig_z",   type=float, default=0.0005)
    ap.add_argument("--sig_y",   type=float, default=None,
                    help="Out-of-plane position noise (m). Defaults to sig_x.")
    ap.add_argument("--sig_th",  type=float, default=0.005,
                    help="SO(3) rotation noise std (rad).")
    ap.add_argument("--wp",  type=float, default=2000)
    ap.add_argument("--wR",  type=float, default=200)
    ap.add_argument("--seed",type=int,   default=None)

    ap.add_argument("--lock-delta", action="store_true",
                    help="Fix delta to --delta in GT only; estimator still solves for delta.")
    ap.add_argument("--delta", type=float, default=math.pi/4)
    ap.add_argument("--delta-bounds", type=str, default=None,
                    help='Optional delta bounds as JSON "[lo_deg, hi_deg]" e.g. "[-180,180]".')

    ap.add_argument("--arrow-scale", type=float, default=0.08)
    ap.add_argument("--axis-mode",   type=str,   default="fixed",
                    choices=["fixed","auto","manual","cell-tight"])
    ap.add_argument("--xlim",  type=str, default=None)
    ap.add_argument("--zlim",  type=str, default=None)
    ap.add_argument("--axis-margin", type=float, default=0.05)
    ap.add_argument("--pck-lw",      type=float, default=2.0)
    ap.add_argument("--gt-markers",     type=int, default=10)
    ap.add_argument("--gt-construction", action="store_true")
    ap.add_argument("--title-prefix", type=str,   default="Config.")
    ap.add_argument("--fs-title",  type=float, default=12.0)
    ap.add_argument("--fs-label",  type=float, default=12.0)
    ap.add_argument("--fs-tick",   type=float, default=10.0)
    ap.add_argument("--suptitle",  action="store_true")

    ap.add_argument("--sig_tau",   type=float, default=0.02)
    ap.add_argument("--bias_tau",  type=float, default=0.0)
    ap.add_argument("--scale_tau", type=float, default=0.0)
    # NOTE: drift_tau has been removed — it was never implemented.

    ap.add_argument("--shape-table",        action="store_true")
    ap.add_argument("--shape-table-path",   type=str, default="shape_table.csv")
    ap.add_argument("--shape-overall-mae",  action="store_true")
    ap.add_argument("--shape-overall-mae-path", type=str, default="shape_overall_mae.csv")
    ap.add_argument("--shape-N", type=int, default=200)

    ap.add_argument("--force-table",      action="store_true")
    ap.add_argument("--force-table-path", type=str, default="force_table.csv")

    ap.add_argument("--solver", type=str, default="full6d",
                    choices=["full6d","plane2"])
    ap.add_argument("--w_inplane", type=float, default=1e-6)
    ap.add_argument("--w_perp",    type=float, default=1e6)
    ap.add_argument("--w_torque",  type=float, default=1e6)
    ap.add_argument("--rtol_pinv", type=float, default=1e-5)
    ap.add_argument("--reg", type=float, default=0.0,
                    help="L2 regularisation on m1,m2. Try wR/10 to wR (e.g. 20).")

    args = ap.parse_args()

    try:
        tension_cases = json.loads(args.tensions)
    except Exception as e:
        raise ValueError(f"Failed to parse --tensions JSON: {e}")

    if args.wR is None:   args.wR   = 1.0 / args.L
    if args.sig_y is None: args.sig_y = args.sig_x
    if args.seed is not None: np.random.seed(args.seed)

    delta_bounds = None
    if args.delta_bounds is not None:
        lo_deg, hi_deg = json.loads(args.delta_bounds)
        delta_bounds = (math.radians(lo_deg), math.radians(hi_deg))

    Fgrid_pairs = Fx_levels = Fz_levels = None
    if args.grid_mode == "compass3":
        try:
            Fgrid_pairs = [list(map(float, p)) for p in json.loads(args.Fgrid)]
            assert all(len(p) == 2 for p in Fgrid_pairs)
        except Exception:
            raise ValueError('--Fgrid must be a JSON list of [Fx1_mag, Fz1_mag] pairs.')
    elif args.grid_mode == "levels":
        if args.Fx_levels is None or args.Fz_levels is None:
            raise ValueError("levels mode requires --Fx_levels and --Fz_levels.")
        Fx_levels = [float(v) for v in json.loads(args.Fx_levels)]
        Fz_levels = [float(v) for v in json.loads(args.Fz_levels)]

    plot_force_grids(
        L=args.L, E=args.E, r=args.r, Rp=args.Rp,
        tension_cases=tension_cases,
        grid_mode=args.grid_mode, Fgrid_pairs=Fgrid_pairs,
        Fx_levels=Fx_levels, Fz_levels=Fz_levels,
        NTRIALS=args.NTRIALS,
        sig_x=args.sig_x, sig_z=args.sig_z,
        sig_th=args.sig_th, sig_y=args.sig_y,
        wp=args.wp, wR=args.wR,
        lock_delta=args.lock_delta, delta_user=args.delta,
        arrow_scale=args.arrow_scale, axis_mode=args.axis_mode,
        xlim=args.xlim, zlim=args.zlim, axis_margin=args.axis_margin,
        style_pck_lw=args.pck_lw,
        gt_markers=args.gt_markers, gt_construction=args.gt_construction,
        title_prefix=args.title_prefix, fs_title=args.fs_title,
        fs_label=args.fs_label, fs_tick=args.fs_tick,
        suptitle_on=args.suptitle,
        sig_tau=args.sig_tau, bias_tau=args.bias_tau, scale_tau=args.scale_tau,
        shape_table=args.shape_table, shape_table_path=args.shape_table_path,
        shape_overall_mae=args.shape_overall_mae,
        shape_overall_mae_path=args.shape_overall_mae_path,
        shape_N=args.shape_N,
        force_table=args.force_table, force_table_path=args.force_table_path,
        solver=args.solver,
        eps_inplane=args.w_inplane, lam_perp=args.w_perp,
        lam_M=args.w_torque, rtol_pinv=args.rtol_pinv,
        reg=args.reg, delta_bounds=delta_bounds,
    )


if __name__ == "__main__":
    main()
