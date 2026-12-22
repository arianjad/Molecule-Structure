# Molecule-Structure

Python tools for computing energy levels, eigenvectors, and field shifts (Stark, Zeeman, AC-Stark, PT-violating) of paramagnetic open-shell molecules using effective Hamiltonians.

The library is built around a single class, `MoleculeLevels`, which encapsulates a vibronic state: its quantum-number basis, symbolic and numeric Hamiltonians, eigensystem, parities, and analysis methods.

## Setup

Use the `Structure` conda environment. Dependencies: `numpy`, `sympy`, `matplotlib`, `seaborn`, `torch`, `IPython`, `tabulate`.

The `Source Code/` directory is a flat module directory, not a Python package. Notebooks inject it onto `sys.path` via `config_path.py`. If imports fail, paste the following into the first cell:

```python
import os, sys

def add_to_sys_path(target_dir_name="Source Code"):
    current_dir = os.path.abspath('')
    while True:
        if target_dir_name in os.listdir(current_dir):
            path = os.path.join(current_dir, target_dir_name)
            if path not in sys.path:
                sys.path.append(path)
            break
        parent = os.path.dirname(current_dir)
        if current_dir == parent:
            break
        current_dir = parent

add_to_sys_path()
```

## Usage

The canonical reference is `Jupyter Notebooks/RaF_Calcs_Tutorial.ipynb`. Read it before writing new analysis code.

Minimal example:

```python
from Energy_Levels import MoleculeLevels

X0 = MoleculeLevels.initialize_state(
    molecule_name = 'RaF',
    elec_state    = 'X',
    vib_state     = 0,
    N_list        = [0, 1, 2, 3],
    fermion_or_boson = 'boson',
    I_nuclei      = [0, 1/2],
    isotope       = 226,
    P_values      = [1/2],
)

H = X0.H_function(0, 1e-3)            # numeric Hamiltonian, E=0 V/cm, B=1e-3 G
evals, evecs = X0.eigensystem(0, 0)
X0.StarkMap(Ez_array, plot=True)
```

For odd YbOH, `fermion_or_boson='fermion'` selects isotope-prefixed parameter
tables. Pass `isotope=171` or `173` (integer or string); omitting it retains
the legacy 171 default. Supply the nuclear spins explicitly, for example
`I_nuclei=[1/2, 1/2]` for 171YbOH. The selected table is used for both `000`
and `010`; successful initialization does not validate its spectroscopic inputs.

## Conventions

### Units

All Hamiltonians and eigenvalues are in **MHz**. External fields: **V·cm⁻¹** for `E`, **Gauss** for `B`. Where a constant in `molecule_parameters.py` is sourced in cm⁻¹, it is multiplied inline by `c` (in cm/μs, defined in `params_general`) to convert to MHz.

### Notation

The code uses polyatomic conventions even for diatomic molecules:

- `K` is the projection of `N` on the molecular axis (the diatomic `Λ`).
- `P` is the projection of `J` on the molecular axis (the diatomic `Ω`).

Quantum-number arrays exposed via `MoleculeLevels.q_numbers` use this notation.

### Hund's cases

Three cases are implemented: `bBJ`, `bBS`, and `aBJ`. The case is selected by
the `Molecule_Library.cases` dispatch table, not by an `I ≥ 1` threshold:
both 171YbOH (`I_Yb=1/2`) and 173YbOH (`I_Yb=5/2`) use `bBS` for their X
states. Matrix elements live in `matrix_elements.py` keyed by case.

### Sign conventions

This code uses the `B+C` form for several effective-Hamiltonian terms. PGopher uses the opposite sign for `d`-type interactions, so values from PGopher-convention sources are sign-flipped at entry; see inline comments on `'d'`, `'dYb'`, etc. in `molecule_parameters.py`. Likewise some rotational constants are stored in the `R²` form rather than `R`; this is annotated where it matters.

Do not "fix" a minus sign in `molecule_parameters.py` without checking the inline source comment.

### Case (a) Π Zeeman

For Π states in case (a), the Zeeman block in `hamiltonian_builders.py` reads four parameters from the state's `molecule_parameters.py` dict:

- `g_L` — orbital g-factor (T¹₀(L)·B_Z)
- `g_S` — isotropic spin g-factor (g_S · S·B)
- `g_l` — anisotropic spin g-factor correction, the perpendicular term `(Sx Bx + Sy By)` in the molecule frame; together with `g_S` gives `g_∥ = g_S`, `g_⊥ = g_S + g_l`. Brown & Carrington eq. 7.221. **Optional**: only applied if the key is present in the params dict.
- `g_lp` — parity-dependent (Λ-doublet) Zeeman, `g_l′` in B&C eq. 7.232. Couples Λ-doublet components with simultaneous spin flip (ΔΛ=∓2, ΔΣ=±1).

`g_l` and `g_lp` are typically two to four orders of magnitude smaller than `g_S` and `g_L`, but matter when fitting precision Zeeman spectra in Π states.

**Basis-truncation caveat for `g_l`.** The `g_l` operator has selection rules ΔΛ=0, ΔΣ=±1, so in a ²Π state it couples only Π_{1/2} ↔ Π_{3/2}. If you initialize a state with `P_values=[1/2]` (truncating to the lower spin-orbit component), the `ZeemanPerpZ` matrix is identically zero everywhere in the basis and `g_l` produces no shift. To see `g_l` effects in a ²Π state, include both spin-orbit components, e.g. `P_values=[1/2, 3/2]`.

### Case (b) X-state Zeeman

`g_l` is the same operator in case (b), `ZeemanPerpZ` = S_Z − n_Z (n·S), in both `H_even_X` and `H_odd_X`. It acts at K = 0; for a ²Σ state the Curl estimate is `g_l` ≈ −γ/(2B). `g_ell` (even isotopes only) is the separate vibrational term K n_Z for bending modes. Both are optional keys.

`g_eff_*` and `D_eff_*` return exact slopes ⟨v|∂H/∂field|v⟩ in units of μ_B and `muE`. Their `step` argument is ignored.

### Spin statistics

`fermion_or_boson` at `initialize_state` selects whether the total `F` is half-integer or integer. The flag controls which backend Hamiltonian builder runs (`H_even_*` vs `H_odd_*`) and which `q_numbers_*` builder produces the basis.

## Source Code map

| File | Purpose |
|---|---|
| `Energy_Levels.py` | `MoleculeLevels` class — the public API. |
| `molecule_library_class.py` | `Molecule_Library` — dispatch table mapping `(molecule, isotope, state)` to matrix elements, builders, q-numbers. |
| `molecule_parameters.py` | Effective-Hamiltonian constants, nested by molecule → spin-statistics → vibronic state. Inline-cited where possible. |
| `matrix_elements.py` | Per-Hund's-case matrix-element functions (numeric). |
| `matrix_elements_sym.py` | Symbolic variants. |
| `case_bBJ_MEs.py` | Additional `bBJ` matrix elements. |
| `hamiltonian_builders.py` | Assemble `H` from matrix elements + parameters; PT-violating and TDM builders. |
| `quantum_numbers.py` | Basis-vector dictionaries for each Hund's case. |
| `CPT_Sims.py` | CPT-related simulation helpers. |

## Known wart

`Molecule_Library` routes every molecule except `CaOH` through the YbOH backend (`molecule_library_class.py:40-43`). This is legacy from when the library targeted YbOH only. It is functional and extending it to new molecules is straightforward, but the dispatch is not symmetric.

## Notebook layout

Active analysis lives in `Jupyter Notebooks/RaX/`, with `RaF_Calcs_Tutorial.ipynb` as the reference. The `YbOH/`, `CaOH/`, `BaOH/`, `YbF/`, and `DyO/` subdirectories are older/archival projects; some use the pre-refactor API (`YbOH_Energy_Levels_symbolic`).

## Status

Personal fork (`arianjad/Molecule-Structure`). The codebase at `~/Documents/Molecular-Structure/` is a separate historical lab fork (HutzlerLab) and is not authoritative for this repository.
