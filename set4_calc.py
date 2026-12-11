"""Set 4: monetise health and climate impacts."""

VSL_US_2006 = 7.4e6         # USD 2006 (US EPA)
INCOME_ELASTICITY = 0.7     # US EPA
SCC_USD_PER_TONNE = 226.0   # USD 2024 per tonne CO2 (US EPA 2023)


def calc_us_vsl(gdp_ratio, deflator_ratio):
    """US VSL in the target year; gdp_ratio = G_y/G_2006, deflator_ratio = D_y/D_2006."""
    return VSL_US_2006 * gdp_ratio**INCOME_ELASTICITY * deflator_ratio


def deaths_to_usd(deaths, vsl):
    return deaths * vsl


def aggregate_co2e(co2_kg, nox_co2e_kg, contrail_co2e_kg):
    """Total climate impact in kg CO2e."""
    return co2_kg + nox_co2e_kg + contrail_co2e_kg


def co2e_to_usd(co2e_kg, scc=SCC_USD_PER_TONNE):
    return co2e_kg / 1000.0 * scc