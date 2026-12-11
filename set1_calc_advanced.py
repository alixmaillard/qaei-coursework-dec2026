"""Advanced Calculation functions for Set 1 - Emissions."""

import math
import numpy as np
import csv

from config import *

T_stratosphere = 216.65     # K, constant above the tropopause
ft_to_m = 0.3048

def isa_at_flight_level(flight_level_ft):
    # Convert Flight Level to metres
    h = flight_level_ft * 0.3048
    # Convert universal gas constant to gas constant for air. 
    R_a = R / M_air

    if h <= tropopause_height:
        temp = T0_isa - lps_isa * h
        pressure = P0_isa * (temp / T0_isa) ** (g / (R_a * lps_isa))
    else:
        # Constant temperature in the lower stratosphere
        temp = T_stratosphere
        p_trop = P0_isa * (temp / T0_isa) ** (g / (R_a * lps_isa))
        pressure = p_trop * math.exp(-g * (h - tropopause_height) / (R_a * temp))
    sound = math.sqrt(gamma * R_a * temp)
    return temp, pressure, sound



def available_thrust(flight_level_ft):
    sigma = isa_at_flight_level(flight_level_ft)[1] / P0_isa
    if flight_level_ft * ft_to_m <= tropopause_height:
        lapse = sigma ** 0.7
    else:
        lapse = 1.439 * sigma
    return n_engines * rated_thrust_per_engine_N * lapse



def lift_to_drag_at(mass_kg, pressure):
    "L/D from a parabolic drag polar, CD = CD0 + k*CL^2. CD0 and k are set so that the maximum L/D is LtD, reached at CL = cl_opt."
    cd0 = cl_opt / (2.0 * LtD)
    k = 1.0 / (2.0 * LtD * cl_opt)
    q = 0.5 * gamma * pressure * mach**2  # dynamic pressure [Pa]
    cl = mass_kg * g / (q * wing_area)
    return cl / (cd0 + k * cl**2)


def level_cruise_performance(mass_kg,flight_level_ft):
    level_is_feasible = True
    temp, pressure, a = isa_at_flight_level(flight_level_ft)
    ld = lift_to_drag_at(mass_kg, pressure)
    drag = mass_kg * g / ld
    thrust_available = available_thrust(flight_level_ft)

    if drag > thrust_available:
        level_is_feasible = False

    fuel_flow = tsfc * drag
    fuel_per_km = fuel_flow / (mach * a) * 1000.0

    return (level_is_feasible,temp, fuel_flow,fuel_per_km,)


def backward_cruise_climb(cruise_distance_km):
    "Integrate cruise backwards (destination -> origin). Mass grows going backwards, so the best level gets LOWER. A backward step-down is a step climb in the forward flight."
    # Initialize
    mass_end = cruise_end_mass
    remaining = cruise_distance_km
    levels = allowed_flight_levels_ft
    flight_level = None
    rows = []

    def best_level(mass_kg, candidates):
        "Feasible level with the lowest fuel per km, or None."
        feasible = [lv for lv in candidates if level_cruise_performance(mass_kg, lv)[0]] # check if level feasible true i.e. drag < thrust available
        if not feasible:
            return None
        return min(feasible, key=lambda lv: level_cruise_performance(mass_kg, lv)[2])
    
    while remaining > 1.0e-9:
        event = "level_cruise_backward"

        if flight_level is None:
            # End of cruise: start on the best level for the (known) end mass
            flight_level = best_level(mass_end, levels)
        else:
            # Only look downwards, one level at a time
            lower_levels = [lv for lv in levels if lv < flight_level]
            if lower_levels:
                lower = max(lower_levels)
                here = level_cruise_performance(mass_end, flight_level)
                below = level_cruise_performance(mass_end, lower)
                saves_fuel = below[3] < (1.0 - performance_threshold) * here[3]
                # Step down if it saves enough fuel OR thrust has run out here
                if below[0] and (saves_fuel or not here[0]):
                    flight_level = lower
                    event = "step_down_backward"

        if flight_level is None or not level_cruise_performance(mass_end, flight_level)[0]:
            raise RuntimeError(
                f"No allowed level supports level cruise at {mass_end:.1f} kg")

        _, temp, flow, fuel_per_km = level_cruise_performance(mass_end, flight_level)

        distance_step_km = min(segment_km, remaining)
        fuel_added = fuel_per_km * distance_step_km
        mass_start = mass_end + fuel_added

        rows.append({
            "event": event,
            "distance_from_origin_km": remaining,
            "segment_distance_km": distance_step_km,
            "flight_level_ft": flight_level,
            "mass_end_kg": mass_end,
            "mass_start_kg": mass_start,
            "fuel_added_kg": fuel_added,
            "fuel_flow_kg_s": flow,
            "fuel_burn_kg_km": fuel_per_km,
            "temperature_K": temp,

        })

        mass_end = mass_start
        remaining -= distance_step_km
    return rows

CRUISE_REF_ALT_FT = 43_000.0
CRUISE_POINTS_RAW = [
    # (flight_level_ft, thrust_N, T3_K, P3_Pa, solved)
    (43000.0, 12760.0, 741.4, 823500.0, True),
    (43000.0, 12570.0, 738.7, 814800.0, True),
    (43000.0, 12380.0, 735.5, 805800.0, True),
    (45000.0, 11840.0, 744.2, 758300.0, True),
]
P3T3_PRESSURE_EXPONENT = 0.4
P3T3_OMEGA = 0.0
P3T3_HUMIDITY = math.exp(19.0 * (0.00634 - P3T3_OMEGA))


def build_cruise_table(points=CRUISE_POINTS_RAW, ref_alt_ft=CRUISE_REF_ALT_FT):
    p_ref = isa_at_flight_level(ref_alt_ft)[1]
    scaled = []
    for fl_ft, thrust_n, t3_k, p3_pa, solved in points:
        if not solved:
            continue
        p_amb = isa_at_flight_level(fl_ft)[1]
        ratio = p_amb / p_ref
        scaled.append((thrust_n / ratio, t3_k, (p3_pa / 1000.0) / ratio))
    return np.array(sorted(scaled)).T


def _p3t3_lookup(x, xp, yp):
    if xp[0] <= x <= xp[-1]:
        return float(np.interp(x, xp, yp))
    slope, offset = np.polyfit(xp, yp, 1)
    edge = 0 if x < xp[0] else -1
    return float(yp[edge] + slope * (x - xp[edge]))


def ei_p3t3(t3, p3, n=P3T3_PRESSURE_EXPONENT, fit="piecewise"):
    t3_sl = np.array([547.7, 622.2, 756.0, 792.1])
    p3_sl = np.array([701.4, 1144.8, 2302.3, 2652.1])
    ei_sl = np.array([3.38, 7.81, 13.32, 16.92])

    if fit == "piecewise":
        ei_ref = np.exp(np.interp(t3, t3_sl, np.log(ei_sl)))
        p3_ref = np.exp(np.interp(t3, t3_sl, np.log(p3_sl)))
    else:
        ei_ref = np.exp(np.polyval(np.polyfit(t3_sl, np.log(ei_sl), 1), t3))
        p3_ref = np.exp(np.polyval(np.polyfit(t3_sl, np.log(p3_sl), 1), t3))
    return ei_ref * (p3 / p3_ref) ** n * P3T3_HUMIDITY


def p3t3_cruise_totals(rows, n=P3T3_PRESSURE_EXPONENT, fit="piecewise"):
    """Compute cruise NOx directly from backward_cruise_climb rows (no CSV needed)."""
    thrusts, t3_pts, p3_pts = build_cruise_table()
    p_ref = isa_at_flight_level(CRUISE_REF_ALT_FT)[1]

    total_nox_kg = 0.0
    total_fuel_kg = 0.0
    t3_vals = []

    for row in rows:
        fl_ft = float(row["flight_level_ft"])
        fuel_kg = float(row["fuel_added_kg"])
        flow_kg_s = float(row["fuel_flow_kg_s"])

        p_amb = isa_at_flight_level(fl_ft)[1]
        ratio = p_amb / p_ref
        thrust_scaled = flow_kg_s / tsfc / n_engines / ratio

        t3_k = _p3t3_lookup(thrust_scaled, thrusts, t3_pts)
        p3_kpa = _p3t3_lookup(thrust_scaled, thrusts, p3_pts) * ratio
        ei_g_kg = float(ei_p3t3(t3_k, p3_kpa, n=n, fit=fit))

        total_nox_kg += ei_g_kg * fuel_kg / 1000.0
        total_fuel_kg += fuel_kg
        t3_vals.append(t3_k)

    mean_ei_g_kg = (total_nox_kg * 1000.0 / total_fuel_kg) if total_fuel_kg > 0 else 0.0
    return {
        "nox_kg": total_nox_kg,
        "nox_ei_g_kg": mean_ei_g_kg,
        "t3_min_K": min(t3_vals) if t3_vals else 0.0,
        "t3_max_K": max(t3_vals) if t3_vals else 0.0,
    }






def meem_segment_EI(mach, T_static, p_static, pi00, ei_mass_lto, ei_num_lto,
                     thrust_frac=(0.07, 0.30, 0.85, 1.00),
                     Pi_Alt=0.95, eta_comp=0.88, EF=1.2, P0=101325.0 , T0=288.15, gamma=1.4):
    "MEEM Steps 1-4 for a single cruise segment." 
    # Step 1: ambient -> combustor inlet at altitude
    T_T = T_static * (1 + (gamma - 1) / 2 * mach**2)
    P_T = p_static * (1 + (gamma - 1) / 2 * mach**2) ** (gamma / (gamma - 1))

    P3_Alt = P_T * (1 + Pi_Alt * (pi00 - 1))
    T3_Alt = T_T * (1 + (1 / eta_comp) * ((P3_Alt / P_T) ** ((gamma - 1) / gamma) - 1))

    # Step 2: ground reference state (same T3)
    T3_GR = T3_Alt
    P3_GR = P0 * (1 + eta_comp * (T3_GR / T0 - 1)) ** (gamma / (gamma - 1))
    F_GR_F00 = (P3_GR / P0 - 1) / (pi00 - 1)

    # Step 3: interpolate ground-reference EIs at F_GR/F00 (4-point linear)
    EImass_GR = np.interp(F_GR_F00, thrust_frac, ei_mass_lto)
    EInum_GR = np.interp(F_GR_F00, thrust_frac, ei_num_lto)

    # Step 4: ground -> flight transposition
    EImass_Alt = EImass_GR * (P3_Alt / P3_GR) ** 1.35 * EF ** 2.5
    EInum_Alt = EImass_Alt * (EInum_GR / EImass_GR)

    debug_info = {
        "P3_Alt": P3_Alt, "P3_GR": P3_GR, "P3_ratio": P3_Alt / P3_GR,
        "F_GR_F00": F_GR_F00, "EImass_GR": EImass_GR, "EImass_Alt": EImass_Alt,
    }
    
    return EImass_Alt, EInum_Alt, debug_info


def meem_cruise_totals(segments, pi00, ei_mass_lto, ei_num_lto, debug=False):
    "Sums fuel-weighted nvPM mass and number over all cruise segments."
    total_mass_kg = 0.0
    total_num = 0.0
    
    for seg in segments:
        EImass, EInum, dbg = meem_segment_EI(seg["M"], seg["T"], seg["p"], pi00,
                                         ei_mass_lto, ei_num_lto)
        if debug:
                    print(f"FL{seg.get('flight_level_ft', '?')}: "
                          f"thrust_frac(F_GR/F00)={dbg['F_GR_F00']:.3f}, "
                          f"P3_Alt/P3_GR={dbg['P3_ratio']:.3f}, "
                          f"EImass_GR={dbg['EImass_GR']:.1f} mg/kg, "
                          f"EImass_Alt={dbg['EImass_Alt']:.2f} mg/kg")
                          
        total_mass_kg += seg["fuel_burn_kg"] * EImass / 1e6  # mg -> kg
        total_num += seg["fuel_burn_kg"] * EInum

    
    return total_mass_kg, total_num


def segments_from_csv(path, mach, tropopause_height,
    T0,
    lps,
    P0,
    g,
    R,
    M_air,
    gamma,
):
    """Read segments.csv (written from advanced_rows) into MEEM segments.

    path: path to segments.csv
    mach: cruise Mach number (constant, not per-row)
    isa_at_flight_level: your function, called as isa_at_flight_level(flight_level_ft)
                         -> must return pressure (Pa), or a tuple (T, p , a).
    Returns: list of {"fuel_burn_kg", "M", "T", "p"} ready for meem_cruise_totals.
    """
    segments = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
           # if row.get("event") == "step_down_backward":
                #continue  # marker row only, not a real cruise segment

            result = isa_at_flight_level(float(row["flight_level_ft"]))
            pressure = result[1] if isinstance(result, (tuple, list)) else result

            segments.append({
                "fuel_burn_kg": float(row["fuel_added_kg"]),
                "M": mach,
                "T": float(row["temperature_K"]),
                "p": float(pressure),
            })
    return segments


