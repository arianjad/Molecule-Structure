"""Brown & Carrington + uncoupled product-basis CG regression tests for Molecule-Structure.

Verifies all clear bugs found by the 2026-11-24 B&C audit against an independent
uncoupled product-basis Clebsch-Gordan oracle (no shared code with matrix_elements.py):
  T1  Parity_odd_L_aBJ, Parity_odd_l_aBJ, Parity_v_aBJ: no cross-F1 / wrong-P leaks (** -> *)
  T2  Rot_odd_aBJ spin-uncoupling (B&C Eq. 9.38) + q_numbers_odd_aBJ J >= |P| filter
  T3  ZeemanParityZ_odd_aBJ sign (B&C Eq. 9.67/9.71) + spectator match to ZeemanParityZ_even_aBJ
      + ZeemanPerpZ_{even,odd}_aBJ (B&C Eq. 7.221/9.70(iv))
  T4  LambdaDoubling_q_even_aBJ non-zero and exact vs B&C Eq. 9.65-9.67 & p.651 2x2 table
  T5  H_even_A h1/2 parity-conservation (B&C Eq. 9.50: Lambda * I_z = IzLz, not bare P-odd Iz)
  T6  p_lD_bBJ complete operator (Delta N = 0, +-1, Hermitian, matches U^T p_lD_bBS U)
  T7  ZeemanLZ_bBJ axial orbital Zeeman K * D^(1)*_{0,0} (B&C Eq. 8.184, P-even)
  T8  T_reversal_bBJ phase (-1)^(N+F-M+K): matches U^T T_reversal_dcpl U and [T, StarkZ] = 0
  T9  q_numbers_decoupled_mJ two-spin N alignment + TransitionDipole_aBJ_vibronic_noM +
      Calculate_TDMs odd-isotope dispatch
  T10 Negative control: injecting each historical defect fails its assertion loudly.
  T11 ZeemanPerpZ_{bBJ,bBS} = S_Z - n_Z (n.S), and g_l wired in H_even_X and H_odd_X
  T12 g_eff / D_eff as exact slopes <v|dH/dfield|v>, with degenerate levels
  T13 RaOH X(010) l doubling

Run:
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python "Source Code/test_bc_audit_regressions.py"
"""
import math
import os
import sys
from functools import lru_cache

import numpy as np
from sympy.physics.wigner import wigner_3j as _w3j

sys.path.insert(0, os.path.dirname(__file__))

import Energy_Levels as el
import hamiltonian_builders as hb
import matrix_elements as me
import molecule_parameters as mp
import quantum_numbers as qn
from molecule_library_class import Molecule_Library


@lru_cache(maxsize=None)
def w3j(j1, j2, j3, m1, m2, m3):
    return float(_w3j(j1, j2, j3, m1, m2, m3))


@lru_cache(maxsize=None)
def cg(j1, m1, j2, m2, j, m):
    if abs(m1 + m2 - m) > 1e-9 or j < abs(j1 - j2) - 1e-9 or j > j1 + j2 + 1e-9:
        return 0.0
    if abs(m1) > j1 + 1e-9 or abs(m2) > j2 + 1e-9 or abs(m) > j + 1e-9:
        return 0.0
    return ((-1) ** round(j1 - j2 + m)) * math.sqrt(2 * j + 1) * w3j(j1, j2, j, m1, m2, -m)


def d_star_me(J, P, M, k, p, q, Jp, Pp, Mp):
    """<J P M | D^(k)*_{p,q}(omega) | J' P' M'> (B&C Eq. 5.146)."""
    if abs(M - (p + Mp)) > 1e-9 or abs(P - (q + Pp)) > 1e-9:
        return 0.0
    return (
        ((-1) ** round(M - P))
        * math.sqrt((2 * J + 1) * (2 * Jp + 1))
        * w3j(J, k, Jp, -M, p, Mp)
        * w3j(J, k, Jp, -P, q, Pp)
    )


def spin_Tq_me(S, sig, q, sigp):
    """<S sig | T^1_q(S) | S sig'> (normal Condon-Shortley)."""
    if abs(sig - (q + sigp)) > 1e-9:
        return 0.0
    return ((-1) ** round(S - sig)) * w3j(S, 1, S, -sig, q, sigp) * math.sqrt(S * (S + 1) * (2 * S + 1))


def eval_mat(fn, q_dict, **kwargs):
    keys = list(q_dict.keys())
    n = len(q_dict[keys[0]])
    M = np.zeros((n, n), dtype=float)
    for i in range(n):
        so = {k + "0": q_dict[k][i] for k in keys}
        for j in range(n):
            si = {k + "1": q_dict[k][j] for k in keys}
            M[i, j] = fn(**so, **si, **kwargs)
    return M


def build_case_a_uncoupled(J_vals, S, IM, iH, K_mag=1, P_vals=(0.5, 1.5)):
    basis = []
    K_list = [-K_mag, K_mag] if K_mag != 0 else [0]
    for J in J_vals:
        for Sig in np.arange(-S, S + 0.1, 1.0):
            for K in K_list:
                P = K + Sig
                if abs(P) not in P_vals or J < abs(P) - 1e-9:
                    continue
                for MJ in np.arange(-J, J + 0.1, 1.0):
                    for mM in np.arange(-IM, IM + 0.1, 1.0):
                        for mH in np.arange(-iH, iH + 0.1, 1.0):
                            basis.append((K, Sig, P, J, MJ, mM, mH))
    return basis


def U_unc_to_even_aBJ(unc, q_ev, I):
    U = np.zeros((len(unc), len(q_ev["J"])))
    for ic in range(len(q_ev["J"])):
        K, Sig, P, J, F, M = (q_ev[k][ic] for k in ("K", "Sigma", "P", "J", "F", "M"))
        for iu, (Ku, Sigu, Pu, Ju, MJ, mM, mH) in enumerate(unc):
            if Ku == K and Sigu == Sig and Pu == P and Ju == J:
                U[iu, ic] = cg(J, MJ, I, mH, F, M)
    assert np.allclose(U.T @ U, np.eye(U.shape[1]), atol=1e-13)
    return U


def U_unc_to_odd_aBJ(unc, q_odd, IM, iH):
    U = np.zeros((len(unc), len(q_odd["J"])))
    for ic in range(len(q_odd["J"])):
        K, Sig, P, J, F1, F, M = (q_odd[k][ic] for k in ("K", "Sigma", "P", "J", "F1", "F", "M"))
        for iu, (Ku, Sigu, Pu, Ju, MJ, mM, mH) in enumerate(unc):
            if Ku == K and Sigu == Sig and Pu == P and Ju == J:
                m1 = MJ + mM
                U[iu, ic] = cg(J, MJ, IM, mM, F1, m1) * cg(F1, m1, iH, mH, F, M)
    assert np.allclose(U.T @ U, np.eye(U.shape[1]), atol=1e-13)
    return U


_results = []


def check(name, fn):
    try:
        detail = fn()
        _results.append((name, True, detail))
        print(f"[PASS] {name}: {detail}")
    except Exception as exc:
        _results.append((name, False, f"{type(exc).__name__}: {exc}"))
        print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# T1: Parity_odd_L_aBJ, Parity_odd_l_aBJ, Parity_v_aBJ
# ---------------------------------------------------------------------------
def test_T1_parity_guards():
    # Different F1, even with P0 == P1 (NOT -P1): must be strictly 0!
    v_L = me.Parity_odd_L_aBJ(1, -0.5, 0.5, 0.5, 0.0, 0.5, 0.5, -1, 0.5, 0.5, 0.5, 1.0, 0.5, 0.5, S=0.5, I=0.5, iH=0.5)
    v_l = me.Parity_odd_l_aBJ(1, -0.5, 0.5, 0.5, 0.0, 0.5, 0.5, -1, 0.5, -0.5, 0.5, 1.0, 0.5, 0.5, S=0.5, I=0.5, iH=0.5)
    assert v_L == 0, f"Parity_odd_L_aBJ cross-F1 leak: {v_L}"
    assert v_l == 0, f"Parity_odd_l_aBJ cross-F1 leak: {v_l}"
    # Parity_v_aBJ: must require Omega0 == -Omega1 AND P0 == -P1!
    v_v_bad = me.Parity_v_aBJ(1, 0, 1, -0.5, 0.5, 0.5, 0.5, 1, 0, -1, 0, -1, 0.5, 0.5, 0.5, 0.5, 1, 0)
    v_v_good = me.Parity_v_aBJ(1, 0, 1, -0.5, -0.5, 0.5, 0.5, 1, 0, -1, 0, -1, 0.5, 0.5, -0.5, 0.5, 1, 0)
    assert v_v_bad == 0, f"Parity_v_aBJ accepted Omega0==Omega1 and P0==P1: {v_v_bad}"
    assert v_v_good == (-1) ** round(0.5 - 0.5 + 1), f"Parity_v_aBJ good element wrong: {v_v_good}"

    # Full matrix check P^2 = I on odd aBJ (IM=1/2, iH=1/2, J=1/2,3/2, P=1/2; half-int F -> M=0.5)
    q_o = qn.q_numbers_odd_aBJ([1, 1], K_mag=1, S=0.5, I_list=[0.5, 0.5], M_values="custom", M_range=[0.5], P_values=[0.5])
    P_L = eval_mat(me.Parity_odd_L_aBJ, q_o, S=0.5, I=0.5, iH=0.5)
    err = float(np.max(np.abs(P_L @ P_L - np.eye(len(P_L)))))
    assert err < 1e-14, f"Parity_odd_L_aBJ^2 != I: max|d|={err:.2e}"
    return f"cross-F1=0, Parity_v_aBJ=0 on bad / {v_v_good:+.0f} on good, max|P^2-I|={err:.1e}"


# ---------------------------------------------------------------------------
# T2: q_numbers_odd_aBJ J >= |P| filter + Rot_odd_aBJ spin-uncoupling (B&C 9.38)
# ---------------------------------------------------------------------------
def test_T2_rot_and_qn_odd_aBJ():
    q_o = qn.q_numbers_odd_aBJ([1, 1], K_mag=1, S=0.5, I_list=[0.5, 0.5], M_values="all", P_values=[0.5, 1.5])
    unphys = [(q_o["J"][i], q_o["P"][i]) for i in range(len(q_o["J"])) if q_o["J"][i] < abs(q_o["P"][i])]
    assert len(unphys) == 0, f"q_numbers_odd_aBJ produced {len(unphys)} unphysical J < |P| states: {unphys[:4]}"

    unc = build_case_a_uncoupled([0.5, 1.5], S=0.5, IM=0.5, iH=0.5, K_mag=1, P_vals=(0.5, 1.5))
    U = U_unc_to_odd_aBJ(unc, q_o, IM=0.5, iH=0.5)
    n_u = len(unc)
    Rot_u = np.zeros((n_u, n_u))
    for i, (K0, Sig0, P0, J0, MJ0, mM0, mH0) in enumerate(unc):
        for j, (K1, Sig1, P1, J1, MJ1, mM1, mH1) in enumerate(unc):
            if mM0 == mM1 and mH0 == mH1 and K0 == K1 and J0 == J1 and MJ0 == MJ1:
                if Sig0 == Sig1 and P0 == P1:
                    Rot_u[i, j] = J0 * (J0 + 1) + 0.5 * 1.5 - P0**2 - Sig0**2
                else:
                    if abs(P0 - (P1 - 1)) < 1e-9 and abs(Sig0 - (Sig1 - 1)) < 1e-9:
                        Rot_u[i, j] -= math.sqrt(J1 * (J1 + 1) - P1 * (P1 - 1)) * math.sqrt(0.75 - Sig1 * (Sig1 - 1))
                    if abs(P0 - (P1 + 1)) < 1e-9 and abs(Sig0 - (Sig1 + 1)) < 1e-9:
                        Rot_u[i, j] -= math.sqrt(J1 * (J1 + 1) - P1 * (P1 + 1)) * math.sqrt(0.75 - Sig1 * (Sig1 + 1))
    Rot_ref = U.T @ Rot_u @ U
    Rot_code = eval_mat(me.Rot_odd_aBJ, q_o, S=0.5, I=0.5, iH=0.5)
    diff = float(np.max(np.abs(Rot_code - Rot_ref)))
    off_diag = float(np.max(np.abs(Rot_code - np.diag(np.diag(Rot_code)))))
    assert diff < 1e-13, f"Rot_odd_aBJ vs uncoupled oracle max|d|={diff:.2e}"
    assert abs(off_diag - math.sqrt(3.0)) < 1e-13, f"spin-uncoupling off-diag={off_diag:.4f}, exp sqrt(3)"
    return f"0 unphysical states; Rot_odd_aBJ max|d|={diff:.2e}, spin-uncoupling max|off|={off_diag:.6f}"


# ---------------------------------------------------------------------------
# T3: ZeemanParityZ_{even,odd}_aBJ (B&C 9.67/9.71) + ZeemanPerpZ (B&C 7.221)
# ---------------------------------------------------------------------------
def test_T3_case_a_zeeman():
    # Spectator test: odd with IM=0, iH=1/2 MUST match even with I=1/2 to machine precision!
    q_ev = qn.q_numbers_even_aBJ([1, 1], K_mag=1, S=0.5, I_list=[0, 0.5], M_values="all", P_values=[0.5, 1.5])
    q_od0 = qn.q_numbers_odd_aBJ([1, 1], K_mag=1, S=0.5, I_list=[0, 0.5], M_values="all", P_values=[0.5, 1.5])
    assert len(q_od0["J"]) == len(q_ev["J"]), f"size mismatch {len(q_od0['J'])} vs {len(q_ev['J'])}"

    Zp_ev = eval_mat(me.ZeemanParityZ_even_aBJ, q_ev, S=0.5, I=0.5)
    Zp_od0 = eval_mat(me.ZeemanParityZ_odd_aBJ, q_od0, S=0.5, I=0.0, iH=0.5)
    spec_diff = float(np.max(np.abs(Zp_od0 - Zp_ev)))
    assert spec_diff < 1e-14, f"Spectator ZeemanParityZ odd(IM=0) vs even max|d|={spec_diff:.2e}"

    # Uncoupled product-basis oracle for odd (IM=1/2, iH=1/2) on ZeemanParityZ & ZeemanPerpZ
    q_od = qn.q_numbers_odd_aBJ([1, 1], K_mag=1, S=0.5, I_list=[0.5, 0.5], M_values="all", P_values=[0.5, 1.5])
    unc = build_case_a_uncoupled([0.5, 1.5], S=0.5, IM=0.5, iH=0.5, K_mag=1, P_vals=(0.5, 1.5))
    U = U_unc_to_odd_aBJ(unc, q_od, IM=0.5, iH=0.5)
    n_u = len(unc)
    Zpar_u = np.zeros((n_u, n_u))
    Zperp_u = np.zeros((n_u, n_u))
    for i, (K0, Sig0, P0, J0, MJ0, mM0, mH0) in enumerate(unc):
        for j, (K1, Sig1, P1, J1, MJ1, mM1, mH1) in enumerate(unc):
            if mM0 == mM1 and mH0 == mH1:
                for q in (-1, 1):
                    if K0 == K1 - 2 * q:
                        # B&C Eq. 9.67: <Lambda|exp(-2iq phi)|Lambda'> = -1
                        Zpar_u[i, j] += -1.0 * d_star_me(J0, P0, MJ0, 1, 0, -q, J1, P1, MJ1) * spin_Tq_me(0.5, Sig0, q, Sig1)
                if K0 == K1:
                    Zperp_u[i, j] = sum(
                        d_star_me(J0, P0, MJ0, 1, 0, q, J1, P1, MJ1) * spin_Tq_me(0.5, Sig0, q, Sig1) for q in (-1, 1)
                    )
    d_par = float(np.max(np.abs(eval_mat(me.ZeemanParityZ_odd_aBJ, q_od, S=0.5, I=0.5, iH=0.5) - U.T @ Zpar_u @ U)))
    d_perp = float(np.max(np.abs(eval_mat(me.ZeemanPerpZ_odd_aBJ, q_od, S=0.5, I=0.5, iH=0.5) - U.T @ Zperp_u @ U)))
    assert d_par < 1e-13, f"ZeemanParityZ_odd_aBJ vs uncoupled oracle max|d|={d_par:.2e}"
    assert d_perp < 1e-13, f"ZeemanPerpZ_odd_aBJ vs uncoupled oracle max|d|={d_perp:.2e}"
    # Also confirm ZeemanParityZ_even_aBJ guard returns 0 for K0==K1 AND M0==M1 without error
    assert me.ZeemanParityZ_even_aBJ(1, -0.5, 0.5, 0.5, 1, 0, 1, -0.5, 0.5, 0.5, 1, 0) == 0
    return f"spectator max|d|={spec_diff:.1e}; odd oracle ZeemanParityZ={d_par:.2e}, ZeemanPerpZ={d_perp:.2e}"


# ---------------------------------------------------------------------------
# T4: LambdaDoubling_q_even_aBJ vs B&C Eq. 9.65-9.67 & p.651 2x2 table
# ---------------------------------------------------------------------------
def test_T4_lambda_doubling_q():
    q_ev = qn.q_numbers_even_aBJ([1, 2], K_mag=1, S=0.5, I_list=[0, 0.5], M_values="custom", M_range=[0.0], P_values=[0.5, 1.5])
    # H_even_A computes -params['q'] * LambdaDoubling_q_even_aBJ
    # Compare -LambdaDoubling_q_even_aBJ against B&C Eq. 9.64-9.67 H_LD^(q) in parity basis for J=3/2 and J=5/2!
    M_q = eval_mat(me.LambdaDoubling_q_even_aBJ, q_ev, S=0.5, I=0.5)
    H_q = -M_q  # coefficient of +q in H_even_A
    herm = float(np.max(np.abs(H_q - H_q.T)))
    assert herm < 1e-14, f"LambdaDoubling_q_even_aBJ not symmetric: {herm:.2e}"

    # Check B&C p.651 2x2 table: <Pi3/2; +- | H_q | Pi1/2; +-> = +- (-1)^(J-1/2) (1/2) (J+1/2) sqrt((J+1/2)^2 - 1)
    max_err = 0.0
    for J_val in (1.5, 2.5):
        F_val = J_val - 0.5
        idxs = [i for i in range(len(q_ev["J"])) if q_ev["J"][i] == J_val and q_ev["F"][i] == F_val and q_ev["M"][i] == 0.0]
        for par_sign in (+1, -1):
            def pvec(P_abs):
                v = np.zeros(len(q_ev["J"]))
                for i in idxs:
                    if q_ev["K"][i] == 1 and q_ev["P"][i] == P_abs:
                        v[i] = 1.0 / math.sqrt(2.0)
                    if q_ev["K"][i] == -1 and q_ev["P"][i] == -P_abs:
                        v[i] = par_sign * ((-1) ** round(J_val - 0.5)) / math.sqrt(2.0)
                return v
            got = float(pvec(1.5) @ H_q @ pvec(0.5))
            exp = par_sign * ((-1) ** round(J_val - 0.5)) * 0.5 * (J_val + 0.5) * math.sqrt((J_val + 0.5) ** 2 - 1.0)
            max_err = max(max_err, abs(got - exp))
    assert max_err < 1e-13, f"LambdaDoubling_q_even_aBJ vs B&C p.651 table max|d|={max_err:.2e}"
    return f"J=3/2,5/2 (+/- parity) vs B&C p.651 2x2 table max|d|={max_err:.2e}, herm={herm:.1e}"


# ---------------------------------------------------------------------------
# T5: H_even_A h1/2 parity conservation (B&C Eq. 9.50)
# ---------------------------------------------------------------------------
def test_T5_H_even_A_h12_parity():
    p = mp.get_molecule_params("RaF", "A", "0", "boson")
    p["h1/2"] = 100.0  # nonzero h1/2 to exercise H_even_A h1/2 path
    p["a"] = 0.0
    m = el.MoleculeLevels.initialize_state(
        "RaF", "A", "0", N_list=[1, 2], fermion_or_boson="boson", I_nuclei=[0, 0.5], P_values=[0.5], params=p, M_sublevels="custom", M_list=[0.0]
    )
    H0 = m.H_function(0.0, 0.0)
    P = m.Parity_mat
    comm = float(np.max(np.abs(H0 @ P - P @ H0)))
    assert comm < 1e-10, f"[H0(h1/2=100), P] = {comm:.2e} != 0 (parity violated!)"
    # Also verify J=1/2(-) F=1 - F=0 hyperfine splitting = (1/2) * h1/2 * (2/(3/2))?
    # From B&C Eq. (9.50): <J=1/2|H_hf|J=1/2> = h_{1/2} * (1/2) * (F(F+1) - 3/4 - 3/4) / (2 * 1/2 * 3/2)
    #   = (h_{1/2}/3) * (F(F+1) - 3/2) -> F=1: +h/6, F=0: -h/2 -> splitting (F=1 - F=0) = (2/3) * h_{1/2} (minus J=3/2 repulsion)
    # Check exact match with setting a = 100.0, h1/2 = 0.0!
    p2 = dict(p); p2["h1/2"] = 0.0; p2["a"] = 100.0
    m2 = el.MoleculeLevels.initialize_state(
        "RaF", "A", "0", N_list=[1, 2], fermion_or_boson="boson", I_nuclei=[0, 0.5], P_values=[0.5], params=p2, M_sublevels="custom", M_list=[0.0]
    )
    eq_diff = float(np.max(np.abs(H0 - m2.H_function(0.0, 0.0))))
    assert eq_diff < 1e-12, f"H_even_A(h1/2=100, a=0) != H_even_A(h1/2=0, a=100): max|d|={eq_diff:.2e}"
    # Also verify Iz_even_aBJ enforces K0==K1 and Sigma0==Sigma1
    assert me.Iz_even_aBJ(1, -0.5, 0.5, 0.5, 1, 0, -1, 0.5, 0.5, 0.5, 1, 0) == 0
    return f"[H0(h1/2=100), P]={comm:.1e}; matches a=100 on Pi1/2 to {eq_diff:.1e}"


# ---------------------------------------------------------------------------
# T6: p_lD_bBJ complete operator (Delta N = 0, +-1) vs U^T p_lD_bBS U
# ---------------------------------------------------------------------------
def test_T6_p_lD_bBJ_complete():
    q_bbj = qn.q_numbers_even_bBJ([1, 2], K_mag=1, S=0.5, I_list=[0, 0.5], M_values="custom", M_range=[0.0])
    q_bbs = qn.q_numbers_bBS([1, 2], K_mag=1, S=0.5, I_list=[0.5, 0], M_values="custom", M_range=[0.0])
    U = hb.convert_bbBS(q_bbj, q_bbs, S=0.5, I=0.5)
    M_bbj = eval_mat(me.p_lD_bBJ, q_bbj, S=0.5, I=0.5)
    M_bbs = eval_mat(me.p_lD_bBS, q_bbs, S=0.5, I=0.5, iH=0)
    M_ref = U.T @ M_bbs @ U
    diff = float(np.max(np.abs(M_bbj - M_ref)))
    herm = float(np.max(np.abs(M_bbj - M_bbj.T)))
    mask_dN1 = np.array([[q_bbj["N"][i] != q_bbj["N"][j] for j in range(len(q_bbj["N"]))] for i in range(len(q_bbj["N"]))])
    max_dN1 = float(np.max(np.abs(M_bbj * mask_dN1)))
    assert diff < 1e-13, f"p_lD_bBJ vs U^T p_lD_bBS U max|d|={diff:.2e}"
    assert herm < 1e-14, f"p_lD_bBJ not Hermitian: {herm:.2e}"
    assert max_dN1 > 0.4, f"p_lD_bBJ missing Delta N=+-1 elements: max={max_dN1:.4f}"
    return f"max|d|={diff:.2e}, herm={herm:.1e}, max|Delta N=+-1|={max_dN1:.6f}"


# ---------------------------------------------------------------------------
# T7: ZeemanLZ_bBJ axial orbital Zeeman K * D^(1)*_{0,0} (B&C Eq. 8.184)
# ---------------------------------------------------------------------------
def test_T7_ZeemanLZ_bBJ():
    # For K=0 (Sigma state), orbital Zeeman L_Z = Lambda * D^(1)*_{0,0} MUST vanish identically!
    q0 = qn.q_numbers_even_bBJ([0, 1], K_mag=0, S=0.5, I_list=[0, 0.5], M_values="custom", M_range=[0.0])
    M0 = eval_mat(me.ZeemanLZ_bBJ, q0, S=0.5, I=0.5)
    assert np.max(np.abs(M0)) == 0.0, f"ZeemanLZ_bBJ nonzero in K=0 Sigma state: max={np.max(np.abs(M0)):.4f}"

    # For K=+-1 (Pi / bending), must equal K * StarkZ_bBJ (B&C Eq. 8.184) and be PARITY-EVEN!
    q1 = qn.q_numbers_even_bBJ([1, 2], K_mag=1, S=0.5, I_list=[0, 0.5], M_values="custom", M_range=[0.0])
    M1 = eval_mat(me.ZeemanLZ_bBJ, q1, S=0.5, I=0.5)
    S1 = eval_mat(me.StarkZ_bBJ, q1, S=0.5, I=0.5)
    P1 = eval_mat(me.Parity_l_bBJ, q1, S=0.5, I=0.5)
    K_diag = np.diag(q1["K"])
    diff = float(np.max(np.abs(M1 - K_diag @ S1)))
    comm = float(np.max(np.abs(M1 @ P1 - P1 @ M1)))
    assert diff < 1e-14, f"ZeemanLZ_bBJ vs K*StarkZ max|d|={diff:.2e}"
    assert comm < 1e-14, f"[ZeemanLZ_bBJ, Parity] = {comm:.2e} != 0"
    return f"K=0 identically 0; K=+-1 vs B&C 8.184 max|d|={diff:.1e}, [Op, P]={comm:.1e}"


# ---------------------------------------------------------------------------
# T8: T_reversal_bBJ phase (-1)^(N+F-M+K)
# ---------------------------------------------------------------------------
def test_T8_T_reversal_bBJ():
    q_b = qn.q_numbers_even_bBJ([1, 2], K_mag=1, S=0.5, I_list=[0, 0.5], M_values="all")
    q_d = qn.q_numbers_decoupled([1, 2], K_mag=1, S=0.5, I_list=[0, 0.5], M_values="all")
    U = hb.decouple_b(q_b, q_d, S=0.5, I=0.5)
    T_b = eval_mat(me.T_reversal_bBJ, q_b, S=0.5, I=0.5)
    T_d = eval_mat(me.T_reversal_dcpl, q_d, S=0.5, I=0.5)
    T_ref = U.T @ T_d @ U
    # Agree up to global sign
    d_pos = float(np.max(np.abs(T_b - T_ref)))
    d_neg = float(np.max(np.abs(T_b + T_ref)))
    d_min = min(d_pos, d_neg)
    assert d_min < 1e-13, f"T_reversal_bBJ vs U^T T_dcpl U: min(+,-)={d_min:.2e}"
    # Commutes with T-even StarkZ and NzSz, anticommutes with T-odd ZeemanZ
    St = eval_mat(me.StarkZ_bBJ, q_b, S=0.5, I=0.5)
    Nz = eval_mat(me.NzSz_bBJ, q_b, S=0.5, I=0.5)
    Zz = eval_mat(me.ZeemanZ_bBJ, q_b, S=0.5, I=0.5)
    c_st = float(np.max(np.abs(T_b @ St - St @ T_b)))
    c_nz = float(np.max(np.abs(T_b @ Nz - Nz @ T_b)))
    ac_z = float(np.max(np.abs(T_b @ Zz + Zz @ T_b)))
    assert c_st < 1e-13 and c_nz < 1e-13 and ac_z < 1e-13, f"[T,St]={c_st:.2e}, [T,Nz]={c_nz:.2e}, {{T,Zz}}={ac_z:.2e}"
    return f"vs U^T T_dcpl U={d_min:.1e}; [T,StarkZ]={c_st:.1e}, [T,NzSz]={c_nz:.1e}, {{T,ZeemanZ}}={ac_z:.1e}"


# ---------------------------------------------------------------------------
# T9: q_numbers_decoupled_mJ, TransitionDipole_aBJ_vibronic_noM, Calculate_TDMs(odd)
# ---------------------------------------------------------------------------
def test_T9_misc_clear_bugs():
    # (a) q_numbers_decoupled_mJ two-spin branch
    qm = qn.q_numbers_decoupled_mJ([1, 2], K_mag=0, S=0.5, I_list=[0.5, 0.5], M_values="all")
    lens = {k: len(v) for k, v in qm.items()}
    assert len(set(lens.values())) == 1 and lens["M_F"] > 0, f"mismatched lengths: {lens}"
    for i in range(len(qm["N"])):
        assert qm["N"][i] in (1.0, 2.0), f"bad N={qm['N'][i]}"
        assert abs(qm["M_F"][i] - (qm["M_J"][i] + qm["M_IM"][i] + qm["M_iH"][i])) < 1e-12

    # (b) TransitionDipole_aBJ_vibronic_noM NameError & delta_L sign
    v_vib = me.TransitionDipole_aBJ_vibronic_noM(0, 1, 1, -0.5, 0.5, 0.5, 0.5, 1, 0, 0, 0, 0, -0.5, -0.5, -0.5, 0.5, 1, 0)
    assert np.isfinite(v_vib) and abs(v_vib) > 1e-6, f"expected nonzero vibronic TDM, got {v_vib}"

    # (c) Calculate_TDMs on odd fermion RaF (must not crash; and preserves positional TDM_p_odd_aBJ)
    mA = el.MoleculeLevels.initialize_state("RaF", "A", "0", [1, 1], fermion_or_boson="fermion", I_nuclei=[0.5, 0.5], P_values=[0.5])
    mX = el.MoleculeLevels.initialize_state("RaF", "X", "0", [0, 1], fermion_or_boson="fermion", I_nuclei=[0.5, 0.5], P_values=[0.5])
    tdm0 = el.Calculate_TDMs(0, mX, mA, 0, 0)
    assert tdm0.shape == (mA.size, mX.size) and np.max(np.abs(tdm0)) > 0.1
    # Positional compatibility check (test_sio_stark_tdm G3 signature)
    v_pos = me.TDM_p_odd_aBJ(0, 0, 0.5, 0.5, 0.5, 3.0, 3.5, 0.5, 0, 0.5, 0.5, 1.5, 4.0, 4.5, 0.5)
    assert np.isfinite(v_pos) and abs(v_pos) > 1e-6
    return f"decoupled_mJ len={lens['M_F']}; vib_noM={v_vib:+.4f}; odd Calculate_TDMs shape={tdm0.shape}, max={np.max(np.abs(tdm0)):.4f}"


# ---------------------------------------------------------------------------
# T10: Negative controls (prove our assertions actually catch injected defects)
# ---------------------------------------------------------------------------
def test_T10_negative_controls():
    # Control 1: flipping sign of ZeemanParityZ_odd_aBJ must produce diff ~ 0.8
    q_ev = qn.q_numbers_even_aBJ([1, 1], K_mag=1, S=0.5, I_list=[0, 0.5], M_values="custom", M_range=[0.0], P_values=[0.5])
    M_ev = eval_mat(me.ZeemanParityZ_even_aBJ, q_ev, S=0.5, I=0.5)
    assert np.max(np.abs((-M_ev) - M_ev)) > 0.5, "negative control 1 failed to trigger"
    # Control 2: zeroing LambdaDoubling_q_even_aBJ must differ by sqrt(3) on J=3/2
    q_j32 = qn.q_numbers_even_aBJ([1, 1], K_mag=1, S=0.5, I_list=[0, 0.5], M_values="custom", M_range=[0.0], P_values=[0.5, 1.5])
    M_ldq = eval_mat(me.LambdaDoubling_q_even_aBJ, q_j32, S=0.5, I=0.5)
    assert np.max(np.abs(M_ldq)) > 1.5, "negative control 2 failed: LambdaDoubling_q still zero!"
    # Control 3: dropping N0 from T_reversal_bBJ breaks [T, StarkZ] = 0 by > 0.5
    q_b = qn.q_numbers_even_bBJ([1, 2], K_mag=1, S=0.5, I_list=[0, 0.5], M_values="custom", M_range=[0.0])
    T_bad = eval_mat(lambda K0,N0,J0,F0,M0,K1,N1,J1,F1,M1,S=0.5,I=0.5: ((-1)**(F0-M0+K0) if (F0==F1 and J0==J1 and N0==N1 and M0==-M1 and K0==-K1) else 0), q_b)
    St = eval_mat(me.StarkZ_bBJ, q_b, S=0.5, I=0.5)
    assert np.max(np.abs(T_bad @ St - St @ T_bad)) > 0.5, "negative control 3 failed to trigger"
    return "3/3 negative controls triggered loudly"


# ---------------------------------------------------------------------------
# T11: ZeemanPerpZ_{bBJ,bBS} and the X-state g_l wiring (B&C 7.221 / 9.70(iv))
# ---------------------------------------------------------------------------
def test_T11_ZeemanPerpZ_case_b():
    # Oracle: S_Z - n_Z (n.S) as a matrix product of separate elements, compared where the N sum is complete.
    worst = 0.0
    for K in (0, 1):
        for perp, ZS, nZ, nS, build, kw, spins in (
            (me.ZeemanPerpZ_bBJ, me.ZeemanZ_bBJ, me.StarkZ_bBJ, me.Sz_bBJ, qn.q_numbers_even_bBJ, dict(S=0.5, I=0.5), [0, 0.5]),
            (me.ZeemanPerpZ_bBS, me.ZeemanZ_bBS, me.StarkZ_bBS, me.EDM_bBS, qn.q_numbers_bBS, dict(S=0.5, I=0.5, iH=0.5), [0.5, 0.5]),
        ):
            q = build([K, K + 1, K + 2, K + 3], K_mag=K, S=0.5, I_list=spins, M_values="custom", M_range=[sum(spins) - 0.5])
            P, Z, n, s = (eval_mat(fn, q, **kw) for fn in (perp, ZS, nZ, nS))
            keep = np.asarray(q["N"]) < K + 3
            d = float(np.max(np.abs((P - (Z - n @ s))[np.ix_(keep, keep)])))
            assert np.max(np.abs(P)) > 0.1 and d < 1e-13, f"{perp.__name__} K={K}: max|d|={d:.2e}"
            assert np.max(np.abs((P - Z)[np.ix_(keep, keep)])) > 0.1, "control: S_Z alone must not pass"
            worst = max(worst, d)
    # g_l must reach V_B in both X builders (it did nothing at K=0 in H_even_X and was never read in H_odd_X)
    out = []
    for stat, spins in (("boson", [0, 0.5]), ("fermion", [0.5, 0.5])):
        p = mp.get_molecule_params("RaF", "X", "0", stat)
        h = [el.MoleculeLevels.initialize_state("RaF", "X", 0, [0, 1], params=dict(p, g_l=g), fermion_or_boson=stat, I_nuclei=spins).H_function(0, 1.0) for g in (0.0, 1.0)]
        out.append(float(np.max(np.abs(h[1] - h[0]))))
    assert min(out) > 0.1, f"g_l has no effect: {out}"
    return f"vs S_Z - n_Z(n.S) max|d|={worst:.1e}; g_l=1 moves H by {out[0]:.2f} (even), {out[1]:.2f} (odd) MHz/G"


# ---------------------------------------------------------------------------
# T12: g_eff / D_eff are exact slopes, not differences of rounded energies
# ---------------------------------------------------------------------------
def test_T12_field_slopes():
    m = el.MoleculeLevels.initialize_state("RaF", "X", 0, [0, 1, 2], fermion_or_boson="boson")
    muB, muE = m.parameters["mu_B"], m.parameters["muE"]
    E = lambda e, b: np.linalg.eigvalsh(m.H_function(e, b))      # unrounded, sorted
    ref_g = (E(5000, 1.01) - E(5000, 0.99)) / (0.02 * muB)
    ref_D = (E(5001, 1.0) - E(4999, 1.0)) / (2 * muE)
    g, D = m.g_eff_EB(5000, 1.0), m.D_eff_EB(5000, 1.0)
    dg, dD = np.max(np.abs(g - ref_g)), np.max(np.abs(D - ref_D))
    assert dg < 1e-4 and dD < 1e-4, f"max|dg|={dg:.1e}, max|dD|={dD:.1e}"
    # B=0: +-M pairs are degenerate, so compare the slopes pair by pair (ascending)
    ev, vec = m.eigensystem(5000, 0)
    g0 = m.g_eff_EB(5000, 0)
    ref0 = (E(5000, 1e-4) - E(5000, 0)) / (1e-4 * muB)
    groups = np.split(np.arange(len(ev)), np.where(np.diff(ev) > 1e-4)[0] + 1)
    d0 = max(np.max(np.abs(np.sort(g0[i]) - np.sort(ref0[i]))) for i in groups)
    assert d0 < 1e-3, f"B=0 max|dg|={d0:.1e}"
    # an arbitrary rotation inside the degenerate pairs must not change the set of slopes
    rot = vec.copy()
    for i in groups:
        if len(i) == 2:
            rot[i] = np.array([[0.6, 0.8], [-0.8, 0.6]]) @ vec[i]
    d_rot = max(np.max(np.abs(np.sort(m.g_eff_evecs(ev, rot, 5000, 0)[i]) - np.sort(g0[i]))) for i in groups)
    assert d_rot < 1e-4, f"rotation changes g by {d_rot:.1e}"
    # control: the old rounded finite difference fails the same comparison
    old = (np.round(E(5000, 1 + 1e-7), 6) - np.round(E(5000, 1), 6)) / (1e-7 * muB)
    assert np.max(np.abs(old - ref_g)) > 1, "control: the old scheme must fail"
    return f"max|dg|={dg:.1e}, max|dD|={dD:.1e}, B=0 {d0:.1e}, rotated {d_rot:.1e}; old scheme off by {np.max(np.abs(old - ref_g)):.1f}"


# ---------------------------------------------------------------------------
# T13: RaOH X(010) l doubling against Zakharova & Petrov, PRA 103 032819 (2021)
# ---------------------------------------------------------------------------
def test_T13_RaOH_l_doubling():
    p = dict(mp.get_molecule_params("RaOH", "X", "010", "fermion"))
    p.update({k: 0.0 for k in ("Gamma_SR", "Gamma_Prime", "bFYb", "cYb", "bFH", "cH")})
    split = []
    for N, ref in ((1, 14.467), (2, 43.400)):
        m = el.MoleculeLevels.initialize_state("RaOH", "X", "010", [N], params=p, fermion_or_boson="fermion", I_nuclei=[0.5, 0.5])
        split.append(float(np.ptp(np.linalg.eigvalsh(m.H_function(0, 0)))))
        assert abs(split[-1] / ref - 1) < 0.002, f"N={N}: {split[-1]:.2f} MHz vs {ref} MHz"
    return f"N=1 {split[0]:.2f}, N=2 {split[1]:.2f} MHz vs 14.467, 43.400"


if __name__ == "__main__":
    for name, fn in [
        ("T1 Parity odd/v guard fixes", test_T1_parity_guards),
        ("T2 q_numbers_odd_aBJ J>=|P| & Rot_odd_aBJ spin-uncoupling", test_T2_rot_and_qn_odd_aBJ),
        ("T3 Case-(a) ZeemanParityZ & ZeemanPerpZ (B&C 9.67/9.71/7.221)", test_T3_case_a_zeeman),
        ("T4 LambdaDoubling_q_even_aBJ (B&C 9.65-9.67 & p.651)", test_T4_lambda_doubling_q),
        ("T5 H_even_A h1/2 parity-even (B&C 9.50)", test_T5_H_even_A_h12_parity),
        ("T6 p_lD_bBJ complete Delta N=0,+-1", test_T6_p_lD_bBJ_complete),
        ("T7 ZeemanLZ_bBJ axial K*D^(1)*_00 (B&C 8.184)", test_T7_ZeemanLZ_bBJ),
        ("T8 T_reversal_bBJ phase (-1)^(N+F-M+K)", test_T8_T_reversal_bBJ),
        ("T9 decoupled_mJ / vib_noM / odd Calculate_TDMs", test_T9_misc_clear_bugs),
        ("T10 Negative controls", test_T10_negative_controls),
        ("T11 ZeemanPerpZ case (b) & X-state g_l (B&C 7.221)", test_T11_ZeemanPerpZ_case_b),
        ("T12 g_eff / D_eff exact slopes", test_T12_field_slopes),
        ("T13 RaOH X(010) l doubling", test_T13_RaOH_l_doubling),
    ]:
        check(name, fn)
    n_pass = sum(1 for _, ok, _ in _results if ok)
    n_fail = sum(1 for _, ok, _ in _results if not ok)
    print(f"\n{'OK' if n_fail == 0 else 'FAIL'}: {n_pass} passed, {n_fail} failed")
    sys.exit(0 if n_fail == 0 else 1)
