# ============================================================
# HOUSEKEEPING
# ============================================================
import csv
import os
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import xarray as xr

# Resolve data_dir BEFORE changing working directory to script folder
data_dir = Path(sys.argv[1]).resolve()
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from config import *
from set1_calc import *
from set1_calc_advanced import *
from set2_calc import *
from set3_calc import *
from set4_calc import *


def compute_basic_set1():
    total_lto_fuel, total_lto_nox, lto_nox, lto_fuel = calc_lto(
        ei_nox, fuel_flow, dt_LTO_min, n_engines
    )
    distance_km, flight_time_hours = cruise_mission(
        gamma, R, T, M_air, mach, origin, destination, r_E
    )
    cruise_fuel_kg = cruise_fuel(
        distance_km, cruise_end_mass, g, LtD, LHV, eff
    )
    cruise_emission_totals = cruise_emissions(ei, cruise_fuel_kg)
    cruise_nox_ei = nox_cruise_bffm2(
        ei_nox, cruise_fuel_kg, flight_time_hours, fuel_flow, T, p_cruise, n_engines, mach
    )
    cruise_nox_kg = cruise_nox_ei * cruise_fuel_kg / 1000.0

    pm_mass_ei, pm_number_ei = nvPM_EI_bffm2(
        ei_mat, cruise_fuel_kg, flight_time_hours, T, p_cruise, n_engines, mach
    )
    pm_mass_kg = pm_mass_ei * cruise_fuel_kg / 1e6
    pm_number = pm_number_ei * cruise_fuel_kg

    # Inside compute_basic_set1() (after cruise_fuel_kg is computed)
    waypoints = calc_waypoints(origin, destination, 1000)
    _, basic_fuel_density = grid_mission(waypoints, cruise_fuel_kg * n_flights, r_E)

    return {
        "distance_km": distance_km,
        "flight_time_hours": flight_time_hours,
        "total_lto_fuel_kg": total_lto_fuel,
        "total_lto_nox_kg": total_lto_nox,
        "lto_fuel": lto_fuel,
        "lto_nox": lto_nox,
        "cruise_fuel_kg": cruise_fuel_kg,
        "emissions": dict(cruise_emission_totals),
        "nox_ei_g_kg": cruise_nox_ei,
        "nox_kg": cruise_nox_kg,
        "pm_mass_ei_mg_kg": pm_mass_ei,
        "pm_number_ei": pm_number_ei,
        "pm_mass_kg": pm_mass_kg,
        "pm_number": pm_number,
        "fuelburn_density": basic_fuel_density
    }


def compute_advanced_set1(distance_km, basic_set1):
    # 1.1 Backward cruise-climb trajectory & fuel burn
    advanced_rows = backward_cruise_climb(cruise_distance_km=distance_km)
    advanced_cruise_fuel_kg = sum(row["fuel_added_kg"] for row in advanced_rows)
    advanced_cruise_start_mass_kg = advanced_rows[-1]["mass_start_kg"]
    advanced_cruise_end_mass_kg = advanced_rows[0]["mass_end_kg"]

    flight_levels_used = []
    for row in advanced_rows:
        if row["flight_level_ft"] not in flight_levels_used:
            flight_levels_used.append(row["flight_level_ft"])

    step_events = [
        row for row in advanced_rows if row["event"] == "step_down_backward"
    ]

    with open("segments.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=advanced_rows[0].keys())
        writer.writeheader()
        writer.writerows(reversed(advanced_rows))

    # 1.2 Cruise NOx driven by advanced fuel burn & segment flight time
    adv_flight_time_hours = sum(
        row["segment_distance_km"] / (mach * isa_at_flight_level(row["flight_level_ft"])[2] * 3.6)
        for row in advanced_rows
    )


    p3t3_res = p3t3_cruise_totals(advanced_rows)

    adv_nox_ei = nox_cruise_bffm2(
        ei_nox,
        advanced_cruise_fuel_kg,
        adv_flight_time_hours,
        fuel_flow,
        T,
        p_cruise,
        n_engines,
        mach,
    )
    adv_nox_kg = adv_nox_ei * advanced_cruise_fuel_kg / 1000.0

    # 1.3 nvPM mass & number via MEEM from segments.csv
    segments = segments_from_csv(
        "segments.csv",
        mach,
        tropopause_height,
        T0_isa,
        lps_isa,
        P0_isa,
        g,
        R,
        M_air,
        gamma,
    )

    #BASIC_FUEL = 17381.573216       # kg per flight, from your basic code
    #BASIC_DIST = 11237.5803         # great-circle cruise distance, km
    #BASIC_LEVEL = 41_000            # cruise altitude used in your basic code, ft

    #temp_basic, p_basic, a_basic = isa_at_flight_level(BASIC_LEVEL)
    #seconds = BASIC_DIST * 1000.0 / (mach * a_basic)

    #segments = [{"flight_level_ft": BASIC_LEVEL,"fuel_burn_kg": BASIC_FUEL,"fuel_flow_kg_s": BASIC_FUEL / seconds,"segment_distance_km": BASIC_DIST,"M": mach,"T": temp_basic,"p": p_basic,}]

    adv_pm_mass_kg, adv_pm_number = meem_cruise_totals(
        segments, OPR, ei_mass_lto, ei_num_lto, debug=False
    )

    adv_emissions = cruise_emissions(ei, advanced_cruise_fuel_kg)
    adv_pm_mass_ei = (adv_pm_mass_kg * 1e6) / advanced_cruise_fuel_kg
    adv_pm_number_ei = adv_pm_number / advanced_cruise_fuel_kg


   # waypoints = calc_waypoints(origin, destination, 1000)
    #_, adv_fuel_density = grid_mission(waypoints, advanced_cruise_fuel_kg * n_flights, r_E)
    fwd_rows = list(reversed(advanced_rows))
    n_seg = len(fwd_rows)
    # ~10 km spacing along the route so each step aligns with a ~10 km segment
    n_pts = max(2, int(round(distance_km / 10.0)) + 1)
    pts = calc_waypoints(origin, destination, n_pts)

    fuelburn_adv = np.zeros((180, 360), dtype=float)
    for k in range(n_pts - 1):
        # Map step k onto the corresponding backward cruise-climb segment
        seg_idx = min(int(k * n_seg / max(n_pts - 1, 1)), n_seg - 1)
        seg_annual_fuel = fwd_rows[seg_idx]["fuel_added_kg"] * n_flights

        mid = 0.5 * (pts[k] + pts[k + 1])
        ilat = int(np.floor(mid[0] + 90.0))
        ilon = int(np.floor(mid[1] + 180.0))
        if 0 <= ilat < 180 and 0 <= ilon < 360:
            fuelburn_adv[ilat, ilon] += seg_annual_fuel

    edges = np.arange(-90, 91)
    south = np.radians(edges[:-1])
    north = np.radians(edges[1:])
    area = (r_E**2 * np.radians(1.0) * (np.sin(north) - np.sin(south)))[:, None]
    adv_fuel_density = fuelburn_adv / area

    return {
        "distance_km": distance_km,
        "flight_time_hours": adv_flight_time_hours,
        "total_lto_fuel_kg": basic_set1["total_lto_fuel_kg"],
        "total_lto_nox_kg": basic_set1["total_lto_nox_kg"],
        "lto_fuel": basic_set1["lto_fuel"],
        "lto_nox": basic_set1["lto_nox"],
        "cruise_fuel_kg": advanced_cruise_fuel_kg,
        "emissions": adv_emissions,
        "nox_ei_g_kg": p3t3_res["nox_ei_g_kg"],
        "nox_kg": p3t3_res["nox_kg"],
        "pm_mass_ei_mg_kg": adv_pm_mass_ei,
        "pm_number_ei": adv_pm_number_ei,
        "pm_mass_kg": adv_pm_mass_kg,
        "pm_number": adv_pm_number,
        "rows": advanced_rows,
        "start_mass_kg": advanced_cruise_start_mass_kg,
        "end_mass_kg": advanced_cruise_end_mass_kg,
        "flight_levels_used": flight_levels_used,
        "step_events": step_events,
        "fuelburn_density": adv_fuel_density
    }


def print_set1_summary(lto_data, basic_set1, adv_set1, adv_meta):
    ann_fuel = basic_set1["cruise_fuel_kg"] * n_flights
    ann_co2 = basic_set1["emissions"]["CO2"] * n_flights
    ann_nox = basic_set1["nox_kg"] * n_flights
    ann_pm_mass = basic_set1["pm_mass_kg"] * n_flights
    ann_pm_num = basic_set1["pm_number"] * n_flights

    print("\nPREMIUM AIRLINE — SET 1 EMISSIONS (BASIC)")
    print("=" * 42)
    print(f"Route distance:                 {basic_set1['distance_km']:,.2f} km")
    print(f"Basic cruise flight time:       {basic_set1['flight_time_hours']:,.2f} h")

    print("\nLTO emissions per flight:")
    print(f"  LTO fuel burn:                 {lto_data['total_lto_fuel_kg']:,.2f} kg")
    print(f"  LTO NOx emissions:             {lto_data['total_lto_nox_kg']:,.2f} kg")

    print("\nBasic cruise emissions per flight:")
    print(f"  Cruise fuel burn:              {basic_set1['cruise_fuel_kg']:,.2f} kg")
    print(f"  Cruise CO2 emissions:          {basic_set1['emissions']['CO2']:,.2f} kg")
    print(f"  Cruise H2O emissions:          {basic_set1['emissions']['H2O']:,.2f} kg")
    print(f"  Cruise SO2 emissions:          {basic_set1['emissions']['SO2'] / 1000:,.6f} kg")
    print(f"  Cruise H2SO4 emissions:        {basic_set1['emissions']['H2SO4']:,.6f} g")

    print("\nCruise NOx emissions per flight:")
    print(f"  Cruise NOx EI:                 {basic_set1['nox_ei_g_kg']:,.2f} g/kg")
    print(f"  Cruise NOx emissions:          {basic_set1['nox_kg']:,.2f} kg")

    print("\nCruise nvPM emissions per flight:")
    print(f"  nvPM mass EI:                  {basic_set1['pm_mass_ei_mg_kg']:,.2f} mg/kg")
    print(f"  nvPM number EI:                {basic_set1['pm_number_ei']:.3e} particles/kg")
    print(f"  nvPM mass:                     {basic_set1['pm_mass_kg']:,.6f} kg")
    print(f"  nvPM particle number:          {basic_set1['pm_number']:.3e}")

    print("\nAnnual cruise totals (Basic):")
    print(f"  Annual cruise fuel:            {ann_fuel:,.2f} kg")
    print(f"  Annual cruise CO2:             {ann_co2:,.2f} kg")
    print(f"  Annual cruise NOx:             {ann_nox:,.2f} kg")
    print(f"  Annual cruise nvPM mass:       {ann_pm_mass:,.6f} kg")
    print(f"  Annual cruise nvPM particles:  {ann_pm_num:.3e}")

    print("\nADVANCED BACKWARD CRUISE-CLIMB")
    print("=" * 42)
    print(f"Cruise-end mass:        {adv_meta['end_mass_kg']:,.2f} kg")
    print(f"Cruise-start mass:      {adv_meta['start_mass_kg']:,.2f} kg")
    print(f"Advanced cruise fuel:   {adv_set1['cruise_fuel_kg']:,.2f} kg")
    print(f"Flight levels used:     {[int(fl / 100) for fl in adv_meta['flight_levels_used'][::-1]]}")
    print(f"Step events:            {len(adv_meta['step_events'])}")
    print(f"Number of segments:     {len(adv_meta['rows'])}")

    if adv_meta["step_events"]:
        rows = adv_meta["rows"]
        print("\nSTEP CLIMBS (in flight order)")
        print(f"  Initial level: FL{rows[-1]['flight_level_ft'] / 100:.0f}")
        for i, row in enumerate(reversed(adv_meta["step_events"]), start=1):
            higher = rows[rows.index(row) - 1]
            print(
                f"  {i}. {row['distance_from_origin_km']:8,.0f} km from origin: "
                f"FL{row['flight_level_ft'] / 100:.0f} -> "
                f"FL{higher['flight_level_ft'] / 100:.0f} "
                f"at {row['mass_end_kg']:,.0f} kg"
            )
    else:
        print("\nNo performance-based step climbs were triggered.")

    print(f"Advanced total cruise nvPM mass   = {adv_set1['pm_mass_kg']:.4f} kg")
    print(f"Advanced total cruise nvPM number = {adv_set1['pm_number']:.3e}")


def run_set(
    label,
    set1,
    is_saf,
    out_dir,
    data,
    data_base,
    population,
    population_total,
    grid_data,
    contrails,
    vsl,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    nox_mult = 0.95 if is_saf else 1.0
    pm_mult = 0.50 if is_saf else 1.0
    sulphur_mult = 0.0 if is_saf else 1.0
    fuel_cost_factor = 2.0 if is_saf else 1.0

    # --- SET 1 (per-flight & annual, including LTO & all species) ---
    cruise_fuel_kg = set1["cruise_fuel_kg"]
    co2_kg = set1["emissions"]["CO2"]
    h2o_kg = set1["emissions"]["H2O"]
    so2_kg_flight = (set1["emissions"]["SO2"] / 1000.0) * sulphur_mult
    h2so4_g_flight = set1["emissions"]["H2SO4"] * sulphur_mult

    nox_kg = set1["nox_kg"] * nox_mult
    pm_mass_kg = set1["pm_mass_kg"] * pm_mult
    pm_number = set1["pm_number"] * pm_mult

    lto_fuel_flight = set1["total_lto_fuel_kg"]
    lto_nox_flight = set1["total_lto_nox_kg"] * nox_mult

    ann_lto_fuel_kg = lto_fuel_flight * n_flights
    ann_lto_nox_kg = lto_nox_flight * n_flights

    ann_fuel_kg = cruise_fuel_kg * n_flights
    ann_co2_kg = co2_kg * n_flights
    ann_h2o_kg = h2o_kg * n_flights
    ann_so2_kg = so2_kg_flight * n_flights
    ann_h2so4_g = h2so4_g_flight * n_flights
    ann_nox_kg = nox_kg * n_flights
    ann_pm_mass_kg = pm_mass_kg * n_flights
    ann_pm_num = pm_number * n_flights

    plot_fuelburn_grid(
        set1["fuelburn_density"],
        out_dir / "Fuelburn.png",
        f"{label}: annual cruise fuel burn",
        "Annual cruise fuel burn (kg km$^{-2}$)",
    )

    # --- SET 2: GEOS-Chem atmospheric response & health impacts ---
    cs_area = data["cs_area"]
    scaling_factor = ann_nox_kg / 28.1e6

    o3_response = (data["mean_global_O3"] - data_base["mean_global_O3"]) * scaling_factor
    global_ozone_change_Gg = np.sum(o3_response) / 1e6
    global_ozone_change_Tg = global_ozone_change_Gg / 1000.0

    column_o3 = calc_column(o3_response, cs_area)
    column_o3_du = column_o3 / 2.69e16
    mean_column_o3_mdu = np.sum(column_o3_du * cs_area) / np.sum(cs_area) * 1000.0

    surface_o3_pptv = (data["mean_sfc_O3"] - data_base["mean_sfc_O3"]) * scaling_factor * 1e12
    surface_pm_ng_m3 = (data["mean_sfc_PM"] - data_base["mean_sfc_PM"]) * scaling_factor * 1e3

    population_weighted_o3 = calc_exposure(surface_o3_pptv, population)
    population_weighted_pm = calc_exposure(surface_pm_ng_m3, population)

    ozone_mortalities = o3_to_morts(population_weighted_o3, population_total)
    pm25_mortalities = pm25_to_morts(population_weighted_pm, population_total)
    total_mortalities = ozone_mortalities + pm25_mortalities


    plot_sfc_cs(
        grid_data,
        surface_o3_pptv,
        str(out_dir / "Ozone.png"),
        f"{label}: annual surface ozone change",
        "Surface ozone change (pptv)",
    )
    plot_sfc_cs(
        grid_data,
        surface_pm_ng_m3,
        str(out_dir / "PM.png"),
        f"{label}: annual surface PM2.5 change",
        "Surface PM2.5 change (ng m$^{-3}$)",
    )

    # --- SET 3: Contrails ---
    (
        contrail_distance_km,
        mean_contrail_ef,
        mean_contrail_ef_per_km,
        annual_contrail_ef,
        annual_contrail_ef_per_km,
        cooling_fraction,
        warming_fraction,
        zero_fraction,
        annual_ef_sum,
    ) = contrails

    earth_area_m2 = 5.1e14
    co2_agwp100 = 8.8e-14
    seconds_per_year = 365.25 * 24 * 3600
    contrail_tco2e = (
        annual_contrail_ef
        * 0.42
        / (co2_agwp100 * earth_area_m2 * seconds_per_year * 1000.0)
    )

    # --- SET 4: Climate & Monetised impacts ---
    annual_co2_tonnes = ann_co2_kg / 1000.0
    nox_climate_tco2e = (ann_nox_kg / 1000.0) * 34.7
    combined_tco2e = annual_co2_tonnes + nox_climate_tco2e + contrail_tco2e

    n_seats = 19
    cost = {
        "CO2": co2e_to_usd(annual_co2_tonnes * 1000.0),
        "NOx": co2e_to_usd(nox_climate_tco2e * 1000.0),
        "Contrails": co2e_to_usd(contrail_tco2e * 1000.0),
        "Ozone": deaths_to_usd(ozone_mortalities, vsl),
        "PM2.5": deaths_to_usd(pm25_mortalities, vsl),
    }
    climate_cost = cost["CO2"] + cost["NOx"] + cost["Contrails"]
    health_cost = cost["Ozone"] + cost["PM2.5"]
    total_cost = climate_cost + health_cost
    seat_km = n_seats * set1["distance_km"] * n_flights

    with open(out_dir / "fullResults.dat", "w") as f:
        f.write(f"scenario: {label}\n")
        f.write(f"route_distance_km: {set1['distance_km']:.4f}\n")
        f.write(f"cruise_flight_time_h: {set1['flight_time_hours']:.4f}\n")
        f.write(f"lto_fuel_per_flight_kg: {lto_fuel_flight:.6f}\n")
        f.write(f"lto_nox_per_flight_kg: {lto_nox_flight:.6f}\n")
        f.write(f"annual_lto_fuel_kg: {ann_lto_fuel_kg:.6f}\n")
        f.write(f"annual_lto_nox_kg: {ann_lto_nox_kg:.6f}\n")
        f.write(f"cruise_fuel_per_flight_kg: {cruise_fuel_kg:.6f}\n")
        f.write(f"annual_cruise_fuel_kg: {ann_fuel_kg:.6f}\n")
        f.write(f"annual_cruise_co2_kg: {ann_co2_kg:.6f}\n")
        f.write(f"annual_cruise_h2o_kg: {ann_h2o_kg:.6f}\n")
        f.write(f"annual_cruise_so2_kg: {ann_so2_kg:.6f}\n")
        f.write(f"annual_cruise_h2so4_g: {ann_h2so4_g:.6f}\n")
        f.write(f"annual_cruise_nox_kg: {ann_nox_kg:.6f}\n")
        f.write(f"annual_cruise_nvpm_mass_kg: {ann_pm_mass_kg:.6f}\n")
        f.write(f"annual_cruise_nvpm_number: {ann_pm_num:.6e}\n")
        f.write(f"nox_scaling_factor: {scaling_factor:.6e}\n")
        f.write(f"global_ozone_change_Gg: {global_ozone_change_Gg:.6f}\n")
        f.write(f"global_ozone_change_Tg: {global_ozone_change_Tg:.6e}\n")
        f.write(f"mean_column_ozone_change_mDU: {mean_column_o3_mdu:.6f}\n")
        f.write(f"max_surface_ozone_change_pptv: {np.max(surface_o3_pptv):.6f}\n")
        f.write(f"max_surface_pm25_change_ng_m3: {np.max(surface_pm_ng_m3):.6f}\n")
        f.write(f"population_weighted_o3_pptv: {population_weighted_o3:.6f}\n")
        f.write(f"population_weighted_pm25_ng_m3: {population_weighted_pm:.6f}\n")
        f.write(f"ozone_mortalities_per_year: {ozone_mortalities:.6f}\n")
        f.write(f"pm25_mortalities_per_year: {pm25_mortalities:.6f}\n")
        f.write(f"total_mortalities_per_year: {total_mortalities:.6f}\n")
        f.write(f"contrail_forming_distance_km_per_flight: {contrail_distance_km:.4f}\n")
        f.write(f"mean_contrail_ef_per_flight_J: {mean_contrail_ef:.6e}\n")
        f.write(f"mean_contrail_ef_per_km_J_km: {mean_contrail_ef_per_km:.6e}\n")
        f.write(f"annual_contrail_ef_J: {annual_contrail_ef:.6e}\n")
        f.write(f"annual_contrail_ef_per_km_J_km: {annual_contrail_ef_per_km:.6e}\n")
        f.write(f"contrail_cooling_fraction_pct: {cooling_fraction * 100.0:.2f}\n")
        f.write(f"contrail_warming_fraction_pct: {warming_fraction * 100.0:.2f}\n")
        f.write(f"contrail_zero_fraction_pct: {zero_fraction * 100.0:.2f}\n")
        f.write(f"annual_ef_sum_J: {annual_ef_sum:.6e}\n")
        f.write(f"climate_co2_t: {annual_co2_tonnes:.6f}\n")
        f.write(f"climate_nox_tCO2e: {nox_climate_tco2e:.6f}\n")
        f.write(f"climate_contrails_tCO2e: {contrail_tco2e:.6f}\n")
        f.write(f"climate_total_tCO2e: {combined_tco2e:.6f}\n")
        f.write(f"vsl_USD_2024: {vsl:.2f}\n")
        f.write(f"fuel_cost_factor: {fuel_cost_factor:.1f}\n")
        for k, v in cost.items():
            f.write(f"cost_{k}_USD: {v:.2f}\n")
        f.write(f"climate_cost_subtotal_USD: {climate_cost:.2f}\n")
        f.write(f"air_quality_cost_subtotal_USD: {health_cost:.2f}\n")
        f.write(f"total_environmental_cost_USD: {total_cost:.2f}\n")
        f.write(f"cost_per_seat_km_USD: {total_cost / seat_km:.6e}\n")
        f.write(f"cost_per_seat_per_flight_USD: {total_cost / (n_seats * n_flights):.2f}\n")

    with open(out_dir / "numerical.dat", "w") as f:
        f.write(f"scenario: {label}\n")
        f.write(f"Total cruise fuel burn per year (kg): {ann_fuel_kg:.3e}\n")
        f.write(f"Total cruise CO2 emission per year (kg): {ann_co2_kg:.3e}\n")
        f.write(f"Total cruise NOx emission per year (kg): {ann_nox_kg:.3e}\n")
        f.write(f"Total cruise nVPM number per year (#): {ann_pm_num:.3e}\n")
        f.write(f"Total change in global ozone (Tg): {global_ozone_change_Tg:.2e}\n")
        f.write(f"Total number of ozone mortalities worldwide: {ozone_mortalities:.3f}\n")
        f.write(f"Total number of PM2.5 mortalities worldwide: {pm25_mortalities:.3f}\n")
        f.write(f"Total number of ozone and PM2.5 mortalities worldwide: {total_mortalities:.6f}\n")
        f.write(f"Climate impact due to CO2 (tCO2e): {annual_co2_tonnes:.3f}\n")
        f.write(f"Climate impact due to NOx (tCO2e): {nox_climate_tco2e:.3f}\n")
        f.write(f"Climate impact due to contrails (tCO2e): {contrail_tco2e:.3f}\n")
        f.write(f"Climate impact due to NOx and CO2 (tCO2e): {nox_climate_tco2e + annual_co2_tonnes:.3f}\n")
        f.write(f"Fraction of annual flights producing net cooling contrail (%): {cooling_fraction * 100.0:.3f}\n")
        f.write(f"Fraction of annual flights producing net warming contrail (%): {warming_fraction * 100.0:.3f}\n")
        

        for k, v in cost.items():
            f.write(f"Monetary value of environmental impacts from {k} (USD): {v:.2f}\n")
        f.write(f"Climate monetary cost (USD): {climate_cost:.2f}\n")
        f.write(f"Air quality monetary cost (USD): {health_cost:.2f}\n")
        f.write(f"Total monetary cost (USD): {total_cost:.2f}\n")

    cost_per_ask = total_cost / seat_km

    print(f"\n--- {label} -> {out_dir} ---")
    print(f"  Annual cruise fuel: {ann_fuel_kg:,.2f} kg")
    print(f"  Total env cost:     ${total_cost:,.2f}")
    print(f"  Cost per ASK:       ${cost_per_ask:.6f} / seat-km")



def main():
    basic_set1 = compute_basic_set1()
    adv_set1 = compute_advanced_set1(basic_set1["distance_km"], basic_set1)
    adv_meta = {
        "rows": adv_set1["rows"],
        "start_mass_kg": adv_set1["start_mass_kg"],
        "end_mass_kg": adv_set1["end_mass_kg"],
        "flight_levels_used": adv_set1["flight_levels_used"],
        "step_events": adv_set1["step_events"],
    }
    lto_data = {
        "total_lto_fuel_kg": basic_set1["total_lto_fuel_kg"],
        "total_lto_nox_kg": basic_set1["total_lto_nox_kg"],
        "lto_fuel": basic_set1["lto_fuel"],
        "lto_nox": basic_set1["lto_nox"],
    }
    #print_set1_summary(lto_data, basic_set1, adv_set1, adv_meta)

    data = np.load(data_dir / "GC_Output" / "long_data_v2.npz", allow_pickle=True)
    data_base = np.load(data_dir / "GC_Output" / "base_data_v2.npz", allow_pickle=True)

    with xr.open_dataset(data_dir / "GC_Output" / "Population_2015_c48.nc") as population_ds:
        population = population_ds["pop"].isel(time=0).values.copy()
    population_total = float(np.sum(population))    

    grid_data = xr.open_dataset(data_dir / "GC_Output" / "c48_grid.nc4")
    contrails = contrail_annual_climatology(str(data_dir / "QAEI_Contrails"), n_flights)
    vsl = calc_us_vsl(1.86, 1.49)

    # 1. Basic (conventional fuel)
    run_set(
        "Basic", basic_set1, False, Path("Results_Basic"),
        data, data_base, population, population_total, grid_data, contrails, vsl,
    )

    # 2. Basic SAF
    run_set(
        "Basic SAF", basic_set1, True, Path("Results_Basic/saf"),
        data, data_base, population, population_total, grid_data, contrails, vsl,
    )

    # 3. Advanced (conventional fuel: 1.1 -> 1.2 -> 1.3 -> Sets 2-4)
    run_set(
        "Advanced", adv_set1, False, Path("Results_Advanced"),
        data, data_base, population, population_total, grid_data, contrails, vsl,
    )

    # 4. Advanced SAF (1.1 -> 1.2 -> 1.3 -> Sets 2-4 with SAF)
    run_set(
        "Advanced SAF", adv_set1, True, Path("Results_Advanced/saf"),
        data, data_base, population, population_total, grid_data, contrails, vsl,
    )

    grid_data.close()


if __name__ == "__main__":
    main()