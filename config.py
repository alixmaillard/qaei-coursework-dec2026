"""All inputs for the assessment. Change settings here, and nowhere else."""
import numpy as np
import math 
# PHYSICAL CONSTANTS #
T = -56.5 + 273.15
gamma = 1.4
R = 8.314
M_air = 28.97e-3
r_E = 6371.0
g = 9.81
LHV = 43.2e6
eff = 0.3
p_cruise = 17_800.0
tropopause_height = 11_000.0
T0_isa = 288.15
lps_isa = 0.0065
P0_isa = 101325.0

# ROUTE DATA #
origin = (33 + 56 / 60 + 33 / 3600, -118 - 24 / 60 - 29 / 3600,)
destination = (37 + 26 / 60 + 6 / 3600, 25 + 20 / 60 + 53 / 3600,)
n_flights = 2 * 365.25

# AIRCRAFT DATA #
n_engines = 2
load_factor = 0.6
LtD = 17.0
mach = 0.88
wing_area = 119.2        # m^2 (G650, 1,283 ft^2)
cl_opt = 0.40            # CL at max L/D: ASSUMED, see sensitivity in report
a = math.sqrt(gamma * R / M_air * T)
tsfc = mach * a / (eff * LHV)
# AIRCRAFT MASSES #
m_maxfuel = 21.9e3
m_mtow = 47.0e3
m_payload = 19 * 100.0
m_oew = m_mtow - m_payload - m_maxfuel
m2 = m_oew + m_payload * load_factor

# ENGINE EMISSION DATA #
dt_LTO_min = [0.7, 2.2, 4.0, 26.0]
ei_nox = [16.92, 13.32, 7.81, 3.38]
fuel_flow = [0.789, 0.650, 0.221, 0.085]
ei_mat = np.array([
    [0.789, 216.7, 1.13e15],
    [0.650, 227.3, 1.65e15],
    [0.221, 20.8, 1.09e15],
    [0.085, 22.4, 1.34e15],
])

# EMISSION DATA #
# Cruise emission indices g/kg
ei = {
    "CO2": 3.16,
    "H2O": 1.24,
    "SO2": 1.12,
    "H2SO4": 37e-6,
}

# ADVANCED METHOD SETTINGS (from your inline values) #
allowed_flight_levels_ft = [41_000.0, 43_000.0, 45_000.0, 47_000.0, 49_000.0]
#allowed_flight_levels_ft = [37_000.0, 39_000.0, 41_000.0, 43_000.0, 45_000.0]
rated_thrust_per_engine_N = 75_700.0
reserve_fraction = 0.10
performance_threshold = 0.005
segment_km = 10.0

reserve = reserve_fraction * m_maxfuel
landing_mass = m2 + reserve
taxi_in_time_s = 13.0 * 60.0
approach_fuel = (n_engines* fuel_flow[2] * dt_LTO_min[2] * 60.0)
taxi_fuel = (n_engines* fuel_flow[3]* taxi_in_time_s)
cruise_end_mass = landing_mass + approach_fuel + taxi_fuel


# BR725 LTO nvPM data (idle, approach, climb-out, take-off) -> sorted by thrust_frac
ei_mass_lto = [22.4, 20.8, 227.3, 216.7]   # mg/kg
ei_num_lto = [1.34e15, 1.09e15, 1.65e15, 1.13e15]  # #/kg
OPR = 26.2 # Engine OPR

# IMPACT SETTINGS (from your inline values) #
gdp_ratio = 1.86          # G_2024 / G_2006 (Tutorial 4; check FRED)
deflator_ratio = 1.49     # D_2024 / D_2006 (Tutorial 4; check FRED)
n_seats = 19
nox_gwp100 = 34.7
contrail_efficacy = 0.42
co2_agwp100 = 8.8e-14
earth_area_m2 = 5.1e14
base_nox_kg = 28.1e6      # NOx in the supplied GEOS-Chem run

# DATA FILE NAMES (inside the folder given on the command line) #
gc_file = "long_data_v2.npz"
gc_base_file = "base_data_v2.npz"
contrail_name = "LONG"

# SCENARIOS #
fuel_price_usd_per_kg = 0.8    # PLACEHOLDER: replace with a cited price
SCENARIOS = {
    "BAU": dict(nox=1.00, nvpm=1.00, fuel_cost_factor=1.0),
    "SAF": dict(nox=0.95, nvpm=0.50, fuel_cost_factor=2.0),
}