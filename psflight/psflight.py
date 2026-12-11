"""Poll-Schumann (pycontrails PSFlight, GLF5) with self-chosen step climbs. No flight levels or masses are fixed."""
import numpy as np
import pandas as pd
from pycontrails import Flight
from pycontrails.models.ps_model import PSFlight
from SUBMISSION.set1_calc import calc_waypoints                    # your function: (lat, lon) at N even points

# ---- inputs ----
AIRCRAFT = "GLF5"
MACH = 0.88                                             # lower it (e.g. 0.85) if PS returns NaN fuel flow
ORIGIN = (33 + 56/60 + 33/3600, -118 - 24/60 - 29/3600)
DEST = (37 + 26/60 + 6/3600, 25 + 20/60 + 53/3600)
N_SEATS, LOAD_FACTOR = 19, 0.6
TAKEOFF_MASS = 44195                                     # None = let PS estimate it; or a value in kg
LEVELS_FT = np.arange(41_000, 49_000, 2_000)            # candidate levels the search may use
STEP_THRESHOLD = 0.005                                  # only step up if it saves more than 0.5% fuel/km
N_POINTS = 500                                          # waypoints along the route

# ---- route ----
lat, lon = calc_waypoints(ORIGIN, DEST, N_POINTS).T
la, lo = np.radians(lat), np.radians(lon)
c = np.sin(la[:-1])*np.sin(la[1:]) + np.cos(la[:-1])*np.cos(la[1:])*np.cos(lo[1:] - lo[:-1])
SEG_M = 6371e3 * np.arccos(np.clip(c, -1, 1))           # segment lengths [m]
T0 = np.datetime64("2019-06-01T09:00:00")

def isa_temp(alt_ft):
    h = np.asarray(alt_ft) * 0.3048
    return np.where(h <= 11_000, 288.15 - 0.0065*h, 216.65)

def tas_at(alt_ft):
    return MACH * np.sqrt(1.4 * 287.05 * isa_temp(alt_ft))

def run_ps(alt_ft):
    """Run Poll-Schumann on the route at the given altitude profile (ft, one per waypoint)."""
    tas = tas_at(alt_ft)
    t = np.concatenate([[0.0], np.cumsum(SEG_M / (0.5*(tas[:-1] + tas[1:])))])
    df = pd.DataFrame({
        "longitude": lon, "latitude": lat, "altitude_ft": alt_ft,
        "time": T0 + (t*1e9).astype("int64").astype("timedelta64[ns]"),
        "true_airspeed": tas, "air_temperature": isa_temp(alt_ft),   # so no met data is needed
    })
    attrs = {"flight_id": "1", "aircraft_type": AIRCRAFT,
             "n_seats": N_SEATS, "passenger_load_factor": LOAD_FACTOR, "cargo_load_factor": 0.0}
    if TAKEOFF_MASS is not None:
        attrs["takeoff_mass"] = TAKEOFF_MASS
    return PSFlight().eval(Flight(data=df, attrs=attrs))   # PS iterates the aircraft mass itself

# ---- 1. scan: whole route at each level, PS works out mass and fuel flow ----
scan = {}
for lv in LEVELS_FT:
    out = run_ps(np.full(N_POINTS, float(lv)))
    ff = pd.Series(out.dataframe["fuel_flow"].to_numpy()).ffill().bfill().to_numpy()
    if np.isnan(ff).mean() > 0.05:
        print(f"FL{lv/100:.0f}: skipped (PS gave no valid fuel flow)")
        continue
    scan[lv] = (ff / tas_at(lv), out.attrs["total_fuel_burn"])      # kg per m, total kg
levels = sorted(scan)
best_single = min(levels, key=lambda lv: scan[lv][1])
print(f"Best single level: FL{best_single/100:.0f}, {scan[best_single][1]:,.0f} kg")

# ---- 2. build a step-climb profile: climb only, and only if it saves enough fuel/km ----
cur = min(levels, key=lambda lv: scan[lv][0][0])
profile = []
for i in range(N_POINTS):
    best = min((lv for lv in levels if lv >= cur), key=lambda lv: scan[lv][0][i])
    if scan[best][0][i] < (1 - STEP_THRESHOLD) * scan[cur][0][i]:
        cur = best
    profile.append(cur)
profile = np.array(profile, dtype=float)

# ---- 3. final PS run on the chosen profile (mass and fuel consistent) ----
final = run_ps(profile)
fuel_ps = final.attrs["total_fuel_burn"]
dist_km = np.concatenate([[0], np.cumsum(SEG_M)]) / 1000
print(f"\nPoll-Schumann stepped profile: {fuel_ps:,.0f} kg   "
      f"({100*(fuel_ps/scan[best_single][1]-1):+.1f}% vs best single level)")
for i in np.flatnonzero(np.diff(profile)) + 1:
    print(f"  step climb to FL{profile[i]/100:.0f} at {dist_km[i]:,.0f} km")

try:                                                    # compare with your own model if segments.csv exists
    mine = pd.read_csv("segments.csv")["fuel_added_kg"].sum()
    print(f"Your advanced model: {mine:,.0f} kg   (PS is {100*(fuel_ps/mine-1):+.1f}%)")
except FileNotFoundError:
    pass


print("\nFuel by constant level:")
for lv in levels:
    print(f"  FL{lv/100:.0f}: {scan[lv][1]:,.0f} kg")

print("\nLevels flown:")
edges = [0, *(np.flatnonzero(np.diff(profile)) + 1), N_POINTS - 1]
for a, b in zip(edges[:-1], edges[1:]):
    print(f"  FL{profile[a]/100:.0f}: {dist_km[a]:,.0f} to {dist_km[b]:,.0f} km")

print(f"\nPS takeoff mass used: {final.dataframe['aircraft_mass'].iloc[0]:,.0f} kg")