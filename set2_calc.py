import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs

def calc_column(o3_mass, cs_area):
    return (o3_mass / 0.048 * 6.022e23) / (cs_area * 1e4)


def calc_exposure(concentration, population):
    return np.sum(concentration * population) / np.sum(population)


def o3_to_morts(delta_o3_pptv, population_total):
    beta = np.log(1.14)/10; pop = population_total*0.65
    return pop*(490/1e6)*(np.exp(beta*delta_o3_pptv/1000)-1)


def pm25_to_morts(delta_pm_ng_m3, population_total):
    beta = np.log(1.01); pop = population_total*0.65
    return pop*0.007*(np.exp(beta*delta_pm_ng_m3/1000)-1)


def plot_sfc_cs(grid_data, plot_data, filename, title, label):
    cs_lons = grid_data["lon"].values
    cs_lats = grid_data["lat"].values

    figure, axis = plt.subplots(
        figsize=(8, 8),
        subplot_kw={"projection": ccrs.PlateCarree()},
    )

    images = []
    values = np.asarray(plot_data)
    values = np.ma.masked_invalid(values)
    limit = np.nanmax(np.abs(values))

    for face in range(6):
        image = axis.pcolormesh(
            cs_lons[face, ...],
            cs_lats[face, ...],
            values[face, ...],
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            shading="nearest",
        )
        images.append(image)

    colourbar = plt.colorbar(
        images[-1],
        ax=axis,
        orientation="horizontal",
        pad=0.04,       
    )
    colourbar.set_label(label)
    axis.coastlines()
    axis.set_global()
    figure.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(figure)