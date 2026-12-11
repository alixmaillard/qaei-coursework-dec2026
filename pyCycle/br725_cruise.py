"""BR725 cruise points for P3-T3.

Needs br725_takeoff.py, br725_lto.py and segments.csv (from runscript.py)
in the same folder.  Writes cruise_points.csv.
"""
import csv
import math
import os
import warnings

import openmdao.api as om

from SUBMISSION.pyCycle.br725_lto import SeaLevelLTO, T4_DESIGN_K
from SUBMISSION.pyCycle.br725_takeoff import (BPR, RATED_THRUST_N, FAN_PR, FAN_EFF, HPC_PR,
                           HPC_EFF, HPT_EFF, LPT_EFF)

# Mid-iteration bound warnings are noise; convergence is checked explicitly
warnings.filterwarnings("ignore", category=om.SolverWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

MACH = 0.88
N_ENGINES = 2
REF_ALT_FT = 43_000.0
# Must match runscript.py: TSFC = V / (overall efficiency * LHV)
TSFC = 0.88 * (1.4 * 8.314 / 28.97e-3 * 216.65) ** 0.5 / (0.3 * 43.2e6)

# Gentle route from take-off to cruise: (altitude ft, Mach, thrust N per engine)
PATH = [(0, 0.001, 60_000), (0, 0.30, 45_000), (10_000, 0.50, 33_000),
        (20_000, 0.65, 25_000), (30_000, 0.80, 18_000),
        (37_000, 0.85, 14_000), (41_000, MACH, 12_000)]

def isa_pressure_ratio(alt_ft):
    """Pressure at alt_ft / pressure at FL430 (both in the isothermal layer)."""
    return math.exp(-9.81 * (alt_ft - REF_ALT_FT) * 0.3048 / (287.0 * 216.65))


def points_from_segments(filename="segments.csv"):
    """FL430 points covering every thrust/pressure ratio flown.

    Mach and air temperature are the same at all cruise levels, so the engine
    state depends only on thrust/ambient pressure.  Each segment is therefore
    converted to its equivalent FL430 thrust, and only FL430 is solved.
    Middle values are solved first, then downwards, then upwards (hardest).
    """
    eq = []
    with open(filename, newline="") as f:
        for row in csv.DictReader(f):
            thrust = float(row["fuel_flow_kg_s"]) / TSFC / N_ENGINES
            eq.append(thrust / isa_pressure_ratio(float(row["flight_level_ft"])))
    low, high = min(eq), max(eq)
    mid = 12_400.0
    down = [mid, 0.5 * (mid + low), low]
    up = [mid + (high - mid) * k / 4 for k in (1, 2, 3, 4)]
    return [(REF_ALT_FT, MACH, t) for t in down + up]


def build_problem():
    prob = om.Problem()
    prob.model = SeaLevelLTO()
    prob.setup()

    for name, value in {'fan.PR': FAN_PR, 'fan.eff': FAN_EFF, 'hpc.PR': HPC_PR,
                        'hpc.eff': HPC_EFF, 'hpt.eff': HPT_EFF,
                        'lpt.eff': LPT_EFF, 'fc.MN': 0.001}.items():
        prob.set_val('DESIGN.' + name, value)
    prob.set_val('DESIGN.fc.alt', 0.0, units='ft')
    prob.set_val('DESIGN.Fn_DES', RATED_THRUST_N, units='N')
    prob.set_val('DESIGN.T4_MAX', T4_DESIGN_K, units='K')

    for name, value in {'DESIGN.balance.FAR': 0.025, 'DESIGN.balance.W': 520.0,
                        'DESIGN.balance.lpt_PR': 4.0, 'DESIGN.balance.hpt_PR': 4.0,
                        'DESIGN.fc.balance.Pt': 14.7, 'DESIGN.fc.balance.Tt': 518.67,
                        'OD.balance.FAR': 0.025, 'OD.balance.W': 520.0,
                        'OD.balance.BPR': BPR, 'OD.balance.lp_Nmech': 4666.0,
                        'OD.balance.hp_Nmech': 14705.0, 'OD.hpt.PR': 4.0,
                        'OD.lpt.PR': 4.0, 'OD.fan.map.RlineMap': 2.0,
                        'OD.hpc.map.RlineMap': 2.0}.items():
        prob[name] = value

    prob.set_solver_print(level=-1)
    return prob


def get(prob, name, units=None):
    return float(prob.get_val(name, units=units)[0])


def solve(prob, point):
    """Run one off-design point; return True only if it really converged."""
    alt, mach, thrust = point
    prob.set_val('OD.fc.alt', alt, units='ft')
    prob.set_val('OD.fc.MN', mach)
    prob.set_val('OD.PC', 1.0)
    prob.set_val('OD.Fn_max', thrust, units='N')
    prob.run_model()
    return (
        abs(get(prob, 'OD.perf.Fn', 'N') / thrust - 1) < 1e-4
        and all(abs(get(prob, f'OD.{n}.Throat:stat:area')
                    / get(prob, f'DESIGN.{n}.Throat:stat:area') - 1) < 1e-4
                for n in ('core_nozz', 'byp_nozz'))
        and all(abs(get(prob, f'OD.{s}.pwr_net', 'hp')) < 1.0
                for s in ('lp_shaft', 'hp_shaft'))
    )


def move_to(prob, start, end, first_step=0.25, min_step=1 / 64):
    """Walk from a converged condition towards `end`, halving the step on failure.

    Returns (reached_end, last_converged_condition).  After a failed solve the
    whole model state is restored, so one bad step cannot poison the next.
    """
    done, step = 0.0, first_step
    good = start
    while done < 1.0:
        trial = min(1.0, done + step)
        point = tuple(a + (b - a) * trial for a, b in zip(start, end))
        saved = prob.model._outputs.asarray().copy()
        try:
            ok = solve(prob, point)
        except Exception as error:          # e.g. singular matrix mid-solve
            print(f"    solver error: {type(error).__name__}", flush=True)
            ok = False
        if ok:
            done, good = trial, point
            step = min(first_step, 2 * step)
        else:
            prob.model._outputs.asarray()[:] = saved
            step /= 2
            if step < min_step:
                return False, good
            print(f"    retrying with smaller step ({step:.3f})", flush=True)
    return True, good


if __name__ == "__main__":
    if os.name == "nt":     # stop Windows idle-sleeping while this runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

    targets = points_from_segments()
    prob = build_problem()

    print("Moving from sea level to cruise...", flush=True)
    current = (0, 0.001, RATED_THRUST_N)
    if not solve(prob, current):
        raise SystemExit("Sea-level take-off did not converge - stop here.")
    for waypoint in PATH:
        ok, current = move_to(prob, current, waypoint)
        print(f"  {waypoint[0]:6.0f} ft  M{waypoint[1]:.2f}  "
              f"{waypoint[2] / 1000:5.1f} kN  {'ok' if ok else 'FAILED'}", flush=True)
        if not ok:
            raise SystemExit(f"Stuck at (ft, Mach, N): "
                             f"{tuple(round(v, 3) for v in current)}")

    print("\n    FL  Fn [kN]  T3 [K]  P3 [kPa]  T4 [K]  Wf pyC  Wf perf  Solved?")
    results = []
    for point in targets:
        ok, current = move_to(prob, current, point)
        alt, _, thrust = point
        row = {
            "flight_level_ft": alt,
            "thrust_N": thrust,
            "T3_K": get(prob, 'OD.hpc.Fl_O:tot:T', 'K'),
            "P3_Pa": get(prob, 'OD.hpc.Fl_O:tot:P', 'Pa'),
            "T4_K": get(prob, 'OD.burner.Fl_O:tot:T', 'K'),
            "wf_pycycle_kg_s": get(prob, 'OD.burner.Wfuel', 'kg/s'),
            "wf_performance_kg_s": thrust * TSFC,
            "solved": ok,
        }
        results.append(row)
        with open("cruise_points.csv", "w", newline="") as f:   # save as we go
            writer = csv.DictWriter(f, fieldnames=row.keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"{alt / 100:6.0f}  {thrust / 1000:7.2f}  {row['T3_K']:6.1f}  "
              f"{row['P3_Pa'] / 1000:8.1f}  {row['T4_K']:6.0f}  "
              f"{row['wf_pycycle_kg_s']:6.3f}  {row['wf_performance_kg_s']:7.3f}  "
              f"{'yes' if ok else 'NO'}", flush=True)

    print("\nSaved cruise_points.csv")
