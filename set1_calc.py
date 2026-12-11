"Calculation functions for Set 1 - Emissions" 
import math
import numpy as np 
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

def calc_lto(ei_vec, fuel_flow_vec, dt_LTO_min, n_engines):
    "This function uses LTO fuel flow data [Tutorial 1] to calculate LTO cycle emissions. "
    "Returns fuel mass in kg used in LTO cycle and NOX emissions in kg from LTO"

    # Cycle section times in seconds (s) 
    dt_s = np.asarray(dt_LTO_min, dtype=float) * 60.0
    # Emissions per cycle section (NOX g/kg)
    ei_vec = np.asarray(ei_vec, dtype=float)
    # Fuel flow per cycle section (kg/s)
    fuel_flow_vec = np.asarray(fuel_flow_vec, dtype=float)

    # Fuel mass per cycle section for both engines (kg)
    fuel = fuel_flow_vec * dt_s * n_engines
    # NOX emissions (kg)
    nox = fuel * ei_vec / 1000.0

    return float(fuel.sum()), float(nox.sum()), nox, fuel 

def cruise_mission(gamma, R, T, M_air, mach, origin, destination, r_E):
    # Speed of sound
    a = math.sqrt(gamma * R * T / M_air)
    # Velocity
    v_kmh = a * mach * 3.6
    # Convert to radians
    lat1, lon1 = map(math.radians, origin)
    lat2, lon2 = map(math.radians, destination)
    # Formula from lecture
    c = (
        math.sin(lat1) * math.sin(lat2)
        + math.cos(lat1) * math.cos(lat2) * math.cos(lon2 - lon1)
    )

    # Distance in km  and flight time in hours
    D = r_E * math.acos(max(-1.0, min(1.0, c)))
    flight_hrs = D / v_kmh 
    return D, flight_hrs

def cruise_fuel(D, m2, g, LtD, LHV, eff):
    "Returns fuel mass for cruise using Basic Method e.g. Breguet Range Equation"
    # Exponent in Breguet Range Equation
    C = g / (LtD * LHV * eff)
    # Re-arranged Breguet Range for fuel for cruise (kg)
    return m2 * (math.exp(C * 1000.0 * D) - 1.0)


def cruise_emissions(ei, m_fuel):
    "Returns CO2, H2O, SO2, H2SO4 emissions in g"
    return {
        "CO2": ei["CO2"] * m_fuel,
        "H2O": ei["H2O"] * m_fuel,
        "SO2": ei["SO2"] * m_fuel,
        "H2SO4": ei["H2SO4"] * m_fuel,
    }

def nox_cruise_bffm2(ei_vec, m_fuel, flight_time, fuel_flow,T, p_cruise, n_engines, mach):
    "Returns cruise NOX emissions index at altitude using BFFM2 method"
    theta = T / 288.15
    delta = p_cruise / 101325.0
    # Mass flow rate per engine at altitude in kg/s
    m_dot_alt = m_fuel / (flight_time * 3600.0) / n_engines
    # Mass flow rate per engine at sea level in kg/s
    m_dot_sl = m_dot_alt * (theta**3.8 / delta) * math.exp(0.2 * mach**2)

    # Interpolation data
    fuel_flow = np.asarray(fuel_flow, dtype=float)
    ei_vec = np.asarray(ei_vec, dtype=float)
    order = np.argsort(fuel_flow)

    # Linearly interpolate EI on log-log scale 
    ei_sl = 10.0 ** np.interp(math.log10(max(m_dot_sl, 1e-12)),np.log10(fuel_flow[order]),np.log10(ei_vec[order]),)
    # Transpose to altitude
    q = 0 
    H = -19*(q -0.0063)
    ei_nox_alt = ei_sl * (delta**1.02 / theta**3.3) ** 0.5 * math.exp(H)
    # Return emissions index of NOx at altitude 
    return ei_nox_alt

def nvPM_EI_bffm2(ei_mat, m_fuel, flight_time, T, p_cruise, n_engines, mach):
    theta = T / 288.15
    delta = p_cruise / 101325.0
    # Mass flow rate per engine at altitude in kg/s
    m_dot_alt = m_fuel / (flight_time * 3600.0) / n_engines
    # Mass flow rate per engine at sea level in kg/s
    m_dot_sl = m_dot_alt * (theta**3.8 / delta) * math.exp(0.2 * mach**2)

    mat = np.asarray(ei_mat, dtype=float)
    ff, ei_m, ei_n = mat[:, 0], mat[:, 1], mat[:, 2]
    order = np.argsort(ff)
    x = math.log10(max(m_dot_sl, 1e-12))

    return (
        10.0 ** np.interp(x, np.log10(ff[order]), np.log10(ei_m[order])),
        10.0 ** np.interp(x, np.log10(ff[order]), np.log10(ei_n[order])),
    )

def calc_waypoints(start, end, N):
    start, end = np.asarray(start, float), np.asarray(end, float)
    lat0, lon0 = np.radians(start); lat1, lon1 = np.radians(end)
    v0 = np.array([np.cos(lat0)*np.cos(lon0), np.cos(lat0)*np.sin(lon0), np.sin(lat0)])
    v1 = np.array([np.cos(lat1)*np.cos(lon1), np.cos(lat1)*np.sin(lon1), np.sin(lat1)])
    angle = np.arccos(np.clip(np.dot(v0, v1), -1, 1))
    f = np.linspace(0, 1, N); s = np.sin(angle)
    vec = (np.sin((1-f)*angle)[:, None]/s)*v0 + (np.sin(f*angle)[:, None]/s)*v1
    vec /= np.linalg.norm(vec, axis=1)[:, None]
    return np.column_stack((np.degrees(np.arcsin(vec[:,2])), np.degrees(np.arctan2(vec[:,1], vec[:,0]))))

def grid_mission(waypoints, annual_cruise_fuel, r_E):
    n = len(waypoints)-1; fuelburn = np.zeros((180,360)); fuel_seg = annual_cruise_fuel/n
    for i in range(n):
        mid = (waypoints[i]+waypoints[i+1])/2
        ilat = int(np.floor(mid[0]+90)); ilon = int(np.floor(mid[1]+180))
        if 0 <= ilat < 180 and 0 <= ilon < 360: fuelburn[ilat, ilon] += fuel_seg
    edges = np.arange(-90, 91); south = np.radians(edges[:-1]); north = np.radians(edges[1:])
    area = (r_E**2*np.radians(1)*(np.sin(north)-np.sin(south)))[:,None]
    return fuelburn, fuelburn/area


def plot_fuelburn_grid(fuelburn_density, filename, title, label="Annual fuel burn (kg km$^{-2}$)"):
    lon_edges = np.arange(-180, 181, 1)
    lat_edges = np.arange(-90, 91, 1)

    values = np.asarray(fuelburn_density, dtype=float)
    masked = np.ma.masked_where(~np.isfinite(values) | (values <= 0.0), values)
    positive = values[np.isfinite(values) & (values > 0.0)]

    figure, axis = plt.subplots(
        figsize=(12, 6),
        subplot_kw={"projection": ccrs.PlateCarree()},
    )

    norm = LogNorm(vmin=positive.min(), vmax=positive.max()) if positive.size > 0 else None
    image = axis.pcolormesh(
        lon_edges,
        lat_edges,
        masked,
        transform=ccrs.PlateCarree(),
        shading="auto",
        cmap="viridis",
        norm=norm,
    )

    axis.set_global()
    axis.coastlines()
    colourbar = plt.colorbar(image, ax=axis, orientation="horizontal", pad=0.05)
    colourbar.set_label(label)
    axis.set_title(title)

    figure.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(figure)