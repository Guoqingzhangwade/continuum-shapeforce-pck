#!/usr/bin/env python3
"""Benchmark finite-difference and semi-analytic Jacobian shape solvers."""

import argparse
import importlib.util
import json
import math
import time
from pathlib import Path

import numpy as np


def _load_overview_module():
    script = Path(__file__).with_name("reproduce_sim_estimation_results_overview.py")
    spec = importlib.util.spec_from_file_location("overview_impl", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _clear_stats(overview):
    for stats in overview.PCK_SOLVE_STATS.values():
        stats["time_ms"].clear()
        stats["nfev"].clear()
        stats["success"] = 0
        stats["fail"] = 0


def _run_solver(overview, mode, order, state0, p_meas, R_meas, L, wp, wR,
                reg, delta_bounds, runs):
    stat_key = f"{order}B" if mode == "semi-analytic" else order
    times_ms = []
    nfev = []

    _clear_stats(overview)
    for _ in range(runs):
        overview.reset_ode_counter()
        t0 = time.perf_counter()
        overview.estimate_pck_6d_selected(
            order, state0.copy(), p_meas, R_meas, L, wp, wR,
            reg=reg, delta_bounds=delta_bounds, jacobian=mode)
        times_ms.append(1e3 * (time.perf_counter() - t0))
        nfev.append(overview.PCK_SOLVE_STATS[stat_key]["nfev"][-1])

    t = np.asarray(times_ms, float)
    n = np.asarray(nfev, float)
    return {
        "mean_ms": float(t.mean()),
        "std_ms": float(t.std(ddof=1)) if runs > 1 else 0.0,
        "mean_nfev": float(n.mean()),
    }


def main():
    ap = argparse.ArgumentParser(
        description="Compare finite-difference and semi-analytic Jacobian PCK solvers.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--quick", action="store_true",
                    help="Use a short run count suitable for smoke testing.")
    ap.add_argument("--runs", type=int, default=20,
                    help="Number of repeated solves per backend.")
    ap.add_argument("--order", type=int, default=2, choices=[0, 1, 2],
                    help="PCK order to benchmark.")
    ap.add_argument("--tensions", type=str, default="[5,0,0,5]",
                    help="4-element tension vector JSON.")
    ap.add_argument("--Fx", type=float, default=0.0,
                    help="Fx1 loading in frame {1}.")
    ap.add_argument("--Fz", type=float, default=-2.0,
                    help="Fz1 loading in frame {1}.")
    ap.add_argument("--L", type=float, default=0.10,
                    help="Rod length (m).")
    ap.add_argument("--E", type=float, default=60e9,
                    help="Young's modulus (Pa).")
    ap.add_argument("--r", type=float, default=5e-4,
                    help="Backbone radius (m).")
    ap.add_argument("--Rp", type=float, default=8e-3,
                    help="Tendon radius (m).")
    ap.add_argument("--wp", type=float, default=2000.0,
                    help="Position residual weight.")
    ap.add_argument("--wR", type=float, default=None,
                    help="Orientation residual weight; defaults to 1/L.")
    ap.add_argument("--reg", type=float, default=0.0,
                    help="Regularization weight.")
    args = ap.parse_args()

    runs = 3 if args.quick else args.runs
    overview = _load_overview_module()

    tensions = np.asarray(json.loads(args.tensions), float)
    wR = 1.0 / args.L if args.wR is None else args.wR

    I = math.pi * args.r**4 / 4.0
    _, sol = overview.shoot_kappa0_for_target_tip_kappa(
        args.L, args.E * I, args.Fx, args.Fz,
        float(np.linalg.norm(overview.tip_moment_from_tensions(tensions, args.Rp)[:2]))
        / (args.E * I))
    delta = overview.delta_from_tensions(tensions)
    p_meas, R_meas = overview.gt_tip_pose_base(sol, delta)
    th0 = overview.m0_from_tip_position(p_meas, delta)
    state0 = overview.pack_state([th0] + [0.0] * args.order, delta)

    finite = _run_solver(
        overview, "finite-difference", args.order, state0, p_meas, R_meas,
        args.L, args.wp, wR, args.reg, None, runs)
    semi = _run_solver(
        overview, "semi-analytic", args.order, state0, p_meas, R_meas,
        args.L, args.wp, wR, args.reg, None, runs)

    speedup = finite["mean_ms"] / max(semi["mean_ms"], 1e-12)
    print(f"runs: {runs}")
    print(
        "finite-difference: "
        f"{finite['mean_ms']:.3f} +/- {finite['std_ms']:.3f} ms, "
        f"mean nfev={finite['mean_nfev']:.1f}")
    print(
        "semi-analytic:     "
        f"{semi['mean_ms']:.3f} +/- {semi['std_ms']:.3f} ms, "
        f"mean nfev={semi['mean_nfev']:.1f}")
    print(f"speedup: {speedup:.2f}x")


if __name__ == "__main__":
    main()
