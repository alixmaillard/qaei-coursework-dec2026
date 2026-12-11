import numpy as np 

def contrail_annual_climatology(contrails_dir, n_flights):
    ef_all=[]; 
    distance_km=None
    for month in range(1,13):
        data=np.load(f"{contrails_dir}/LONG_{month:02d}.npz", allow_pickle=True)
        ef_all.extend(data["ef"]); distance_km=float(data["distance_in_km"])
    
    ef_all=np.asarray(ef_all)
    mean_ef=float(np.mean(ef_all))
    return (distance_km, mean_ef, mean_ef/distance_km, mean_ef*n_flights,
            mean_ef/distance_km*n_flights, float(np.mean(ef_all<0)),
            float(np.mean(ef_all>0)), float(np.mean(ef_all==0)),
            float(np.sum(ef_all)*(2*365.25)/len(ef_all)))
