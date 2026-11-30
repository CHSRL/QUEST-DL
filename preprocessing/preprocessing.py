import os
import pandas as pd
import warnings
import numpy as np
import torch
from pathlib import Path


def _gkey(x):
    """Gauge-id key that ignores leading zeros and a trailing '.0': 6006, '6006', '06006' -> '6006'."""
    t = str(x).strip()
    if t.endswith(".0"):
        t = t[:-2]
    return t.lstrip("0") or "0"

#%%
def compile_observations(CID, datapath):

    """
    Compile observed streamflow data for selected gauge stations.

    This function reads the observed streamflow time series file,
    creates a datetime index from 'year', 'month', and 'day',
    and extracts streamflow data for the specified gauge IDs.

    Parameters
    ----------
    CID : iterable
        Gauge IDs to extract.
    datapath : str or Path
        Path to the main project directory containing
        'streamflow_timeseries/streamflow_observed.csv'.

    Returns
    -------
    dict
        Dictionary of {gauge_id: DataFrame} indexed by datetime,
        containing observed streamflow values.

    Notes
    -----
    Prints a warning if a gauge ID is not found in the dataset.
    """

    datapath = Path(datapath)
    all_obs = pd.read_csv(datapath / 'streamflow_timeseries' / 'streamflow_observed.csv')

    all_obs = pd.read_csv(datapath / 'streamflow_timeseries'/'streamflow_observed.csv')
    all_obs['Date'] = pd.to_datetime(all_obs[['year','month','day']])
    all_obs = all_obs.set_index('Date')

    observed = {}

    col_of = {_gkey(c): c for c in all_obs.columns}

    for guage in CID:

        guage = str(guage)
        col = guage if guage in all_obs.columns else col_of.get(_gkey(guage))
        if col is not None:
            observed[guage] = all_obs[[col]].rename(columns={col: guage})
        else:
            print(f"Warning: Gauge {guage} not found in observed data")

    return observed

#%%
def compile_forcings(CID, datapath, variables):
    
    """
    Load forcing data for multiple gauge stations.

    For each gauge ID in `CID`, the function reads the corresponding CSV file
    from `datapath`, creates a datetime index from 'year', 'month', 'day',
    and returns only the selected `variables`.

    Parameters
    ----------
    CID : iterable
        Gauge IDs.
    datapath : str
        Directory containing forcing files.
    variables : list
        Forcing variables to extract.

    Returns
    -------
    dict
        Dictionary of {gauge_id: DataFrame} indexed by datetime.
    """
    
    forcings = {}
    try:      # files by gauge key, so 6006.csv and 06006.csv are the same station
        on_disk = {_gkey(f[:-4]): f for f in os.listdir(datapath) if f.endswith(".csv")}
    except OSError:
        on_disk = {}

    for guage_id in CID:
        guage_id = str(guage_id)
        
        files = [os.path.join(datapath, f"{guage_id}.csv"),
                 os.path.join(datapath, f"0{guage_id}.csv"),
                 os.path.join(datapath, f"{guage_id.zfill(5)}.csv")]
        if _gkey(guage_id) in on_disk:
            files.append(os.path.join(datapath, on_disk[_gkey(guage_id)]))
        df = None
        
        for f in files:
            try:
                df = pd.read_csv(f)
                break
            except FileNotFoundError:
                continue

        if df is None:
            print(f" Forcings file not found for gauge {guage_id}")
            continue
        

        if {'year','month','day'}.issubset(df.columns):
            df['Date'] = pd.to_datetime(df[['year','month','day']])
            df = df.set_index('Date')
            df = df.drop(columns=["year", "month", "day"])
        else:
            print(f" Gauge {guage_id}: missing year/month/day in file")
            continue

        forcings[guage_id] = df[variables]

    return forcings

#%%
def compile_static(CID,proj_path,varlist):
    """
    Compile static catchment attributes for selected gauge stations.

    This function loads multiple CAMELS-IND attribute files (climate,
    geology, land, soil, topography, and anthropogenic), concatenates them,
    and extracts the specified variables for the given gauge IDs.

    Parameters
    ----------
    CID : iterable
        Gauge IDs to extract.
    proj_path : str or Path
        Path to the directory containing CAMELS-IND CSV files.
    varlist : list
        List of static attribute names to select.

    Returns
    -------
    pandas.DataFrame
        DataFrame indexed by gauge_id containing selected static variables.
    """
    
    proj_path = Path(proj_path)
    
    camels_ind_clim = pd.read_csv(proj_path /'camels_ind_clim.csv').set_index('gauge_id')
    camels_ind_geol = pd.read_csv(proj_path /'camels_ind_geol.csv').set_index('gauge_id')
    camels_ind_land = pd.read_csv(proj_path /'camels_ind_land.csv').set_index('gauge_id')
    camels_ind_soil = pd.read_csv(proj_path /'camels_ind_soil.csv').set_index('gauge_id')
    camels_ind_topo = pd.read_csv(proj_path /'camels_ind_topo.csv').set_index('gauge_id')
    camels_ind_anth = pd.read_csv(proj_path /'camels_ind_anth.csv').set_index('gauge_id')
    
    for _df in (camels_ind_clim, camels_ind_geol, camels_ind_land,
                camels_ind_soil, camels_ind_topo, camels_ind_anth):
        _df.index = [_gkey(i) for i in _df.index]

    allstatic=pd.concat([camels_ind_clim,
                         camels_ind_geol,
                         camels_ind_land,
                         camels_ind_soil,
                         camels_ind_topo,
                         camels_ind_anth,],axis=1)
    
    ids = list(CID)
    out = allstatic.loc[[_gkey(i) for i in ids]][varlist]
    out.index = ids          # keep the ids exactly as the caller wrote them
    return out

#%%
def river_basin(basin,datapath):
    """
    Retrieve gauge IDs belonging to a specific river basin.

    This function reads the 'camels_ind_name.csv' file and groups
    gauge stations by their corresponding river basin. It returns
    the list of gauge IDs associated with the given basin name.

    Parameters
    ----------
    basin : str
        Name of the river basin.
    datapath : str or Path
        Path to the main project directory containing 'attributes_csv'.

    Returns
    -------
    list
        List of gauge IDs in the specified basin.
        Returns an empty list if the basin is not found.
    """

    df = pd.read_csv(datapath / 'attributes_csv'/"camels_ind_name.csv")
        
    gauge_ids = (
                df.groupby("river_basin")["gauge_id"]
                  .apply(list)
                  .to_dict()
                  )
    
    return gauge_ids.get(basin, [])
#%%
Default_dyn_vars = [
    'prcp(mm/day)','tavg(C)','srad_lw(w/m2)','srad_sw(w/m2)','wind(m/s)',
    'pet_gleam(mm/day)','aet_gleam(mm/day)','evap_canopy(mm/day)','evap_surface(mm/day)',
    'sm_lvl1(kg/m2)','sm_lvl2(kg/m2)','sm_lvl3(kg/m2)']
    
Default_stat_vars = ['elev_mean','slope_mean','cwc_area','trees_frac','built_area_frac',
                     'crops_frac','geol_porosity','geol_permeability','total_storage']


def load_basin(basin_name, datapath):

    """
    Load all required data for a given river basin.

    This function retrieves gauge IDs for the specified basin and
    compiles observed streamflow, static attributes, and dynamic
    forcing variables using predefined default variable lists.

    Parameters
    ----------
    basin_name : str
        Name of the river basin (as in CAMELS-IND).
    datapath : str or Path
        Path to the main project directory.

    Returns
    -------
    observed : dict
        Dictionary of observed streamflow DataFrames per gauge.
    static : pandas.DataFrame
        Static catchment attributes for selected gauges.
    forcings : dict
        Dictionary of forcing DataFrames per gauge.
    CID : list
        List of gauge IDs in the basin.

    Raises
    ------
    ValueError
        If the specified basin is not found in CAMELS-IND.
    """

    CID = river_basin(basin_name, datapath)

    if not CID:
        raise ValueError(f"Basin '{basin_name}' not found in CAMELS-IND")

    datapath = Path(datapath)
    
    observed=compile_observations(CID,datapath)

    static = compile_static(
        CID,
        datapath / "attributes_csv",
        Default_stat_vars
    )

    forcings = compile_forcings(
        CID,
        datapath/'catchment_mean_forcings',
        Default_dyn_vars 
    )

    return observed, static, forcings, CID
#%%
def avl_observed_sf(observed):
    """
    Parameters
    ----------
    observed : dict
        {gauge_id: DataFrame} with streamflow values

    Returns
    -------
    observed_clean : dict
        {gauge_id: DataFrame} with NaNs removed
    availability : pd.DataFrame
        Columns: ['gauge_id', 'num_observed_values']
    """

    observed_clean = {}
    rows = []

    for gid, df in observed.items():
        clean_df = df.dropna().reset_index(drop=True)

        observed_clean[gid] = clean_df

        rows.append({
            "gauge_id": gid,
            "num_observed_values": len(clean_df)
        })

    avl_length = pd.DataFrame(rows)

    return observed_clean, avl_length

#%%
from typing import Dict, List

def merge_forcings_and_observed(
    forcings: Dict[str, pd.DataFrame],
    observed: Dict[str, pd.DataFrame],
    q_col: str = "streamflow"
) -> Dict[str, pd.DataFrame]:

    """
    Merge dynamic forcing variables with observed streamflow data.

    For each gauge ID, this function concatenates the corresponding
    forcing and observed DataFrames along columns, removes duplicate
    columns, drops rows with missing values, and ensures the streamflow
    column is named "streamflow".

    Parameters
    ----------
    forcings : dict
        Dictionary {gauge_id: DataFrame} containing dynamic variables.
    observed : dict
        Dictionary {gauge_id: DataFrame} containing observed streamflow.
    q_col : str, optional
        Name of the streamflow column (default is "streamflow").

    Returns
    -------
    dict
        Dictionary {gauge_id: merged DataFrame} containing
        forcing variables and streamflow.
    """
    merged = {}

    for gid in forcings.keys():
        df_f = forcings[gid].copy()
        df_q = observed[gid].copy()

        df = pd.concat([df_f, df_q], axis=1)
        df = df.loc[:,~df.columns.duplicated()]
        df = df.dropna()

        merged[gid] = df
        
        merged[gid].rename(
        columns={merged[gid].columns[-1]: "streamflow"},
        inplace=True
    )

    return merged

#%%
def create_sequences(df, window, nout=1):

    """
    Generate input-output sequences for time series modeling.

    This function creates sliding window sequences from a DataFrame,
    typically for training sequence-based models (e.g., LSTM).
    The last `nout` column(s) are treated as target variable(s),
    and the remaining columns as input features.

    Parameters
    ----------
    df : pandas.DataFrame
        Time-indexed DataFrame containing input features and target variable(s).
    window : int
        Length of the input sequence (number of time steps).
    nout : int, optional
        Number of output (target) columns at the end of the DataFrame.
        Default is 1.

    Returns
    -------
    X : numpy.ndarray
        Input sequences of shape (samples, window, features).
    y : numpy.ndarray
        Target values aligned with each sequence.
    dates : numpy.ndarray
        Corresponding dates for each target value.
    """
    arr = df.values
    X = np.lib.stride_tricks.sliding_window_view(arr[:, :-nout], (window, arr.shape[1]-nout)).squeeze(1)
    y = arr [window-1:, -nout:]
    dates = df.index[window-1:].to_numpy()
    
    return X, y,dates
#%%
from collections import defaultdict

def make_samples_combined(
    observed,
    forcings,
    static,
    train_window=30,
    noutput=1,
    total_samples=10000,
    sample_per_site=None,
    random_state=42,
    cluster_map=None
):
    """
    Create samples for a basin.

    If cluster_map=None:
        Sampling is performed basin-wide (original behaviour).

    If cluster_map is provided:
        Sampling is balanced across clusters first and then
        distributed among stations within each cluster.
    """

    np.random.seed(random_state)

    X_dyn = {}
    y = {}
    dates_dict = {}

    # Create sequences
    for key in observed.keys():

        df = pd.concat([forcings[key], observed[key]], axis=1)

        X_, y_, dates_ = create_sequences(
            df,
            train_window,
            noutput
        )

        X_dyn[key] = X_
        y[key] = y_
        dates_dict[key] = dates_

    # Static attributes
    stat = static.copy()
    stat.index = stat.index.astype(str)

    keys = list(observed.keys())

    common = [k for k in keys if k in stat.index]
    missing = [k for k in keys if k not in stat.index]

    if missing:
        print("Warning: missing static attributes:", missing)

    X_stat_df = stat.loc[common].copy()

    samples = {
        "Dynamic": X_dyn,
        "Static": X_stat_df,
        "Target": y
    }

    # Valid samples for every station
    valid_data = {}

    for key in observed.keys():

        X_ = samples["Dynamic"][key]
        y_ = samples["Target"][key]

        valid_idx = np.where(
            (~np.isnan(X_).any(axis=(1, 2))) &
            (~np.isnan(y_).any(axis=1))
        )[0]

        if len(valid_idx) == 0:
            print(f"Skipping {key}: no valid samples")
            continue

        valid_data[key] = valid_idx

    total_available = sum(
        len(idxs) for idxs in valid_data.values()
    )

    if total_available < total_samples:
        raise ValueError(
            f"Only {total_available} valid samples available "
            f"but {total_samples} requested."
        )

    # CASE 1 : NO CLUSTERING
    if cluster_map is None:

        print("\nSampling mode: Basin-wide")

        n_stations = len(valid_data)

        if sample_per_site is None:
            sample_per_site = total_samples // n_stations

        samples_needed = {}

        for stn in valid_data:

            available = len(valid_data[stn])

            samples_needed[stn] = min(
                sample_per_site,
                available
            )

        remaining = total_samples - sum(
            samples_needed.values()
        )

        surplus_pool = {
            stn: len(valid_data[stn]) - samples_needed[stn]
            for stn in valid_data
        }

        while remaining > 0:

            allocated = False

            for stn in surplus_pool:

                if surplus_pool[stn] > 0:

                    samples_needed[stn] += 1
                    surplus_pool[stn] -= 1
                    remaining -= 1
                    allocated = True

                    if remaining == 0:
                        break

            if not allocated:
                break

    # CASE 2 : CLUSTERING ENABLED
    else:

        print("\nSampling mode: Cluster-based")
        
        print("\nFirst 5 valid_data keys:")
        print(list(valid_data.keys())[:5])
        
        print("\nFirst 5 cluster_map keys:")
        print(list(cluster_map.keys())[:5])
        
        print(type(list(valid_data.keys())[0]))
        print(type(list(cluster_map.keys())[0]))
            
        cluster_groups = defaultdict(list)
            
                
        for stn in valid_data.keys():
                cluster_groups[cluster_map[stn]].append(stn)
            
        print("\nStations per cluster:")
        
        for cl, stations in cluster_groups.items():
            print(f"Cluster {cl}: {len(stations)} stations")    
        
        


        n_clusters = len(cluster_groups)

        print(f"Clusters found: {n_clusters}")

        samples_per_cluster = total_samples // n_clusters

        print(
            f"Target samples per cluster: "
            f"{samples_per_cluster}"
        )
        
        print(list(valid_data.keys())[:5])
        print(list(cluster_map.keys())[:5])
        
        print(type(list(valid_data.keys())[0]))
        print(type(list(cluster_map.keys())[0]))

        samples_needed = {}

        for cluster_id, stations in cluster_groups.items():

            cluster_available = sum(
                len(valid_data[stn])
                for stn in stations
            )

            cluster_target = min(
                samples_per_cluster,
                cluster_available
            )

            per_station = max(
                1,
                cluster_target // len(stations)
            )

            # initial allocation
            for stn in stations:

                samples_needed[stn] = min(
                    per_station,
                    len(valid_data[stn])
                )

            # redistribute inside cluster
            remaining_cluster = (
                cluster_target -
                sum(
                    samples_needed[stn]
                    for stn in stations
                )
            )

            surplus_pool = {
                stn:
                len(valid_data[stn]) -
                samples_needed[stn]
                for stn in stations
            }

            while remaining_cluster > 0:

                allocated = False

                for stn in surplus_pool:

                    if surplus_pool[stn] > 0:

                        samples_needed[stn] += 1
                        surplus_pool[stn] -= 1
                        remaining_cluster -= 1
                        allocated = True

                        if remaining_cluster == 0:
                            break

                if not allocated:
                    break

        # final adjustment to reach total_samples
        current_total = sum(samples_needed.values())

        remaining = total_samples - current_total

        if remaining > 0:

            surplus_pool = {
                stn:
                len(valid_data[stn]) -
                samples_needed[stn]
                for stn in valid_data
            }

            while remaining > 0:

                allocated = False

                for stn in surplus_pool:

                    if surplus_pool[stn] > 0:

                        samples_needed[stn] += 1
                        surplus_pool[stn] -= 1
                        remaining -= 1
                        allocated = True

                        if remaining == 0:
                            break

                if not allocated:
                    break

    # Draw samples
    X_dyn_final = []
    y_final = []
    dates_final = []
    station_final = []

    for stn in samples_needed.keys():

        chosen_idx = np.random.choice(
            valid_data[stn],
            samples_needed[stn],
            replace=False
        )

        X_dyn_final.append(
            samples["Dynamic"][stn][chosen_idx]
        )

        y_final.append(
            samples["Target"][stn][chosen_idx]
        )

        dates_final.append(
            dates_dict[stn][chosen_idx]
        )

        station_final.extend(
            [stn] * samples_needed[stn]
        )

    # Combine
    X_dyn_final = np.concatenate(
        X_dyn_final,
        axis=0
    )

    y_final = np.concatenate(
        y_final,
        axis=0
    )

    dates_final = np.concatenate(
        dates_final,
        axis=0
    )

    station_final = np.array(
        station_final
    )

    # Static features
    X_stat_final = []

    for stn in station_final:

        X_stat_final.append(
            samples["Static"].loc[stn]
        )

    X_stat_final = np.stack(
        X_stat_final,
        axis=0
    )

    X_stat_final = np.expand_dims(
        X_stat_final,
        axis=1
    )

    # Summary
    print("\nFinal sample count:",
          len(X_dyn_final))

    unique_stations, counts = np.unique(
        station_final,
        return_counts=True
    )

    print("\nSamples per station:")

    for stn, cnt in zip(
        unique_stations,
        counts
    ):
        print(f"{stn}: {cnt}")

    if cluster_map is not None:

        print("\nSamples per cluster:")

        cluster_counts = defaultdict(int)

        for stn, cnt in zip(
            unique_stations,
            counts
        ):
            cluster_counts[
                cluster_map[stn]
            ] += cnt

        for cl, cnt in cluster_counts.items():
            print(
                f"Cluster {cl}: {cnt}"
            )

    return (
        X_dyn_final,
        X_stat_final,
        y_final,
        dates_final,
        station_final
    )

#%%
def make_samples_individual(
    cid,
    observed,
    forcings,
    static,
    train_window=30,
    noutput=1,
):

    """
    Generate training samples for a single gauge station.

    This function merges dynamic forcings and observed streamflow for
    a given gauge, creates sliding window sequences, removes samples
    with NaN targets, and attaches corresponding static attributes
    (if available).

    Parameters
    ----------
    cid : str or int
        Gauge ID.
    observed : dict
        Dictionary {gauge_id: DataFrame} of observed streamflow.
    forcings : dict
        Dictionary {gauge_id: DataFrame} of dynamic forcing variables.
    static : pandas.DataFrame or None
        Static attributes indexed by gauge_id. If None, no static
        features are returned.
    train_window : int, optional
        Length of input sequence window (default is 30).
    noutput : int, optional
        Number of output target variables (default is 1).

    Returns
    -------
    X_dyn : numpy.ndarray
        Dynamic input sequences (samples, window, dynamic_features).
    X_stat : numpy.ndarray or None
        Static features repeated per sample (samples, static_features),
        or None if unavailable.
    y : numpy.ndarray
        Target streamflow values.
    dates : numpy.ndarray
        Corresponding dates for each sample.

    Raises
    ------
    AssertionError
        If output shapes are inconsistent.
    """

    cid = str(cid)

    # Dynamic + target
    df = pd.concat([forcings[cid], observed[cid]], axis=1)

    X_dyn, y, dates = create_sequences(df, train_window, noutput)

    # Remove NaN targets
    mask = ~np.isnan(y).squeeze()
    X_dyn = X_dyn[mask]
    y = y[mask]
    dates = dates[mask]

    # Static
    if static is not None:
        static = static.copy()
        static.index = static.index.astype(str)

        if cid in static.index:
            X_stat = static.loc[cid].values.reshape(1, -1)
            X_stat = np.repeat(X_stat, X_dyn.shape[0], axis=0)
        else:
            X_stat = None
    else:
        X_stat = None

    # HARD SAFETY CHECKS
    assert isinstance(X_dyn, np.ndarray)
    assert isinstance(y, np.ndarray)
    assert X_dyn.shape[0] == y.shape[0]

    return X_dyn, X_stat, y, dates

#%%
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.decomposition import PCA

def kmeans_catchment_clustering(static_df, k_min=2, k_max=10, random_state=42): 

    """
    Apply K-Means clustering to static catchment attributes and evaluate
    cluster quality using silhouette analysis.
    
    For a range of cluster numbers (K), this function performs K-Means
    clustering on static catchment characteristics (e.g., climate,
    topography, soil, land use) and computes silhouette scores to assess
    clustering quality. It also groups catchment IDs into clusters.
    
    Parameters
    ----------
    static_df : pandas.DataFrame
        Static catchment attributes with catchment IDs as rows and
        features as columns.
    
    k_min : int, default=2
        Minimum number of clusters to evaluate.
    
    k_max : int, default=10
        Maximum number of clusters to evaluate.
    
    random_state : int, default=42
        Random seed for reproducible K-Means results.
    
    Returns
    -------
    results : dict
        Clustering results for each K, containing:
        - average silhouette score,
        - silhouette value per catchment,
        - cluster labels,
        - catchment IDs grouped by cluster.
    """

    static_df = static_df.loc[:, ~static_df.columns.duplicated()]
    static_df = static_df.dropna()

    CIDs = static_df.index.to_list()

    scaler = MinMaxScaler()
    X = scaler.fit_transform(static_df.values)
    
    results = {}
    best_k = None
    best_score = -1
    
    for k in range(k_min, k_max + 1):
    
        kmeans = KMeans(n_clusters=k, random_state=random_state)
        labels = kmeans.fit_predict(X)
    
        sil_score = silhouette_score(X, labels)
        sil_samples = silhouette_samples(X, labels)
    
        print(f"K={k} | Silhouette Score={sil_score:.4f}")
    
        results[k] = {
            "labels": labels,
            "silhouette_samples": sil_samples,
            "silhouette_score": sil_score
        }
    
        # BEST K SELECTION
        if sil_score > best_score:
            best_score = sil_score
            best_k = k
    
    
    print(f"\nBest K selected: {best_k}")
    print(f"Best Silhouette Score: {best_score:.4f}")
    
    return results, X, best_k, best_score

#%%
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms


def add_confidence_ellipse(ax, x, y, n_std=2.0, **kwargs):

    if len(x) < 3:
        return  # Not enough points

    cov = np.cov(x, y)

    # If covariance contains NaN or zero variance → skip
    if np.any(np.isnan(cov)) or cov[0, 0] <= 0 or cov[1, 1] <= 0:
        return

    pearson = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])

    # Clip to avoid numerical instability
    pearson = np.clip(pearson, -1, 1)

    ell_radius_x = np.sqrt(1 + pearson)
    ell_radius_y = np.sqrt(1 - pearson)

    ellipse = Ellipse(
        (0, 0),
        width=ell_radius_x * 2,
        height=ell_radius_y * 2,
        alpha=0.2,
        **kwargs
    )

    scale_x = np.sqrt(cov[0, 0]) * n_std
    scale_y = np.sqrt(cov[1, 1]) * n_std
    mean_x = np.mean(x)
    mean_y = np.mean(y)

    transf = transforms.Affine2D() \
        .rotate_deg(45) \
        .scale(scale_x, scale_y) \
        .translate(mean_x, mean_y)

    ellipse.set_transform(transf + ax.transData)
    ax.add_patch(ellipse)

def plot_silhouette_and_clusters(X, labels, sil_samples, k):

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Silhouette Plot
    y_lower = 10

    for cluster_id in range(k):
        cluster_sil_vals = sil_samples[labels == cluster_id]
        cluster_sil_vals.sort()

        size = len(cluster_sil_vals)
        y_upper = y_lower + size

        ax1.fill_betweenx(
            np.arange(y_lower, y_upper),
            0,
            cluster_sil_vals,
            alpha=0.7
        )

        ax1.text(-0.05, y_lower + size / 2, f"C{cluster_id}")
        y_lower = y_upper + 10

    ax1.axvline(x=np.mean(sil_samples),
                linestyle="--",
                color="red")

    ax1.set_title("Silhouette plot")
    ax1.set_xlabel("Silhouette coefficient")
    ax1.set_ylabel("Catchments")
    ax1.set_yticks([])
    ax1.set_xlim([-0.2, 1])

    # PCA Plot with Clouds
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
        
    for cluster_id in range(k):

        x_vals = X_pca[labels == cluster_id, 0]
        y_vals = X_pca[labels == cluster_id, 1]

        # Scatter points
        ax2.scatter(
            x_vals,
            y_vals,
            s=30,
            alpha=0.6,
            label=f"Cluster {cluster_id}"
        )

        # Add cloud (ellipse)
        add_confidence_ellipse(ax2, x_vals, y_vals)

        # Centroid
        centroid = np.mean(X_pca[labels == cluster_id], axis=0)
        ax2.scatter(
            centroid[0],
            centroid[1],
            s=250,
            marker='X',
            edgecolor='black'
        )

    ax2.set_title("Cluster visualization with PCA clouds")
    ax2.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax2.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax2.legend()
    ax2.grid(True)

    fig.suptitle(
        f"Silhouette analysis for KMeans clustering (K = {k})",
        fontsize=14
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()

#%%
class Preprocessor:
    
    """
    Preprocessor class for hydrological basin data handling, feature preparation,
    clustering, and sequence/sample generation.
    
    This class provides a structured interface to load, merge, and transform
    hydrological datasets including:
    
    • Streamflow observations  
    • Static catchment attributes  
    • Dynamic meteorological forcings  
    
    It also supports:
    - Sequence creation for time-series modeling
    - Combined and individual sample generation
    - Optional catchment clustering using K-Means
    - Cluster assignment to static attributes
    
    Parameters
    ----------
    datapath : str or Path
        Root directory containing hydrological dataset files.
    use_clustering : bool, optional (default=False)
        If True, cluster labels will be added to static attributes.
    cluster_map : dict or None, optional (default=None)
        Dictionary mapping gauge IDs (CID) to cluster labels.
        Required if use_clustering=True.
    
    Main Functionalities
    --------------------
    1. Basin Loading:
        - Identifies basin ID from basin name
        - Loads observed streamflow
        - Loads static catchment attributes
        - Loads meteorological forcings
        - Optionally adds cluster labels
    
    2. Data Processing:
        - Merges forcings and observations
        - Checks available streamflow
        - Creates rolling window sequences
        - Generates training samples (combined or individual)
    
    3. Clustering:
        - Performs K-Means clustering on static attributes
        - Plots silhouette and cluster visualizations
        - Adds cluster labels to static features
    
    Returns
    -------
    Methods return pandas DataFrames, NumPy arrays, or model-ready samples
    depending on the specific function called.
    
    Notes
    -----
    - Assumes external helper functions such as:
        river_basin, compile_observations, compile_static,
        compile_forcings, create_sequences, make_samples_combined,
        make_samples_individual, and clustering utilities.
    - Designed for deep learning and machine learning workflows
      in rainfall–runoff or streamflow simulation studies.
    """
        
    def __init__(self, datapath, use_clustering=False, cluster_map=None):
        self.datapath = Path(datapath)
        self.use_clustering = use_clustering
        self.cluster_map = cluster_map

    def river_basin(self, basin_name):
        return river_basin(basin_name, self.datapath)

    def compile_observations(self, CID):
        return compile_observations(CID, self.datapath)

    def compile_static(self, CID, varlist=Default_stat_vars):
        return compile_static(
            CID,
            self.datapath / "attributes_csv",
            varlist
        )

    def compile_forcings(self, CID, variables=Default_dyn_vars):
        return compile_forcings(
            CID,
            self.datapath / "catchment_mean_forcings",
            variables
        )

    def load_basin(self, basin_name):

        CID = self.river_basin(basin_name)
    
        if not CID:
            raise ValueError(f"Basin '{basin_name}' not found")
    
        observed = self.compile_observations(CID)
        static = self.compile_static(CID)
        forcings = self.compile_forcings(CID)

        static = self.add_cluster(static)
    
        return observed, static, forcings, CID

    def available_streamflow(self, observed):
        return avl_observed_sf(observed)

    def merge_forcings_and_observed(
        self,
        forcings,
        observed,
        target_col="streamflow",
        add_gauge_id=False,
        drop_duplicated_cols=True,
    ):
        return merge_forcings_and_observed(
            forcings,
            observed,
            target_col,
            add_gauge_id,
            drop_duplicated_cols,
        )


    def create_sequences(self, df, window, nout=1):
        return create_sequences(df, window, nout)
    
    def make_samples_combined(
        self,
        observed,
        forcings,
        static,
        train_window=30,
        noutput=1,
        total_samples=20000,
        sample_per_site=1000,
        random_state=42,
    ):
        return make_samples_combined(
            observed=observed,
            forcings=forcings,
            static=static,
            train_window=train_window,
            noutput=noutput,
            total_samples=total_samples,
            sample_per_site=sample_per_site,
            random_state=random_state,
            cluster_map=self.cluster_map
        )

    def make_samples_individual(
        self,
        cid,
        observed,
        forcings,
        static,
        train_window=30,
        noutput=1,
    ):
        return make_samples_individual(
            cid,
            observed,
            forcings,
            static,
            train_window,
            noutput,
        )
    
    def prepare_data(self, CID, observed, forcings, static, train_window=30):
        """
        Prepare per-gauge datasets for modeling.

        Returns
        -------
        X_dyn_dict, X_stat_dict, y_dict, dates_dict
        """

        X_dyn_dict = {}
        X_stat_dict = {}
        y_dict = {}
        dates_dict = {}

        for gid in CID:
            print(f"\nPreprocessing gauge {gid}")

            X_dyn_g, X_stat_g, y_g, dates_g = make_samples_individual(
                gid,
                observed,
                forcings,
                static,
                train_window=train_window
            )

            X_dyn_dict[gid] = X_dyn_g
            X_stat_dict[gid] = X_stat_g
            y_dict[gid] = y_g
            dates_dict[gid] = dates_g

        return X_dyn_dict, X_stat_dict, y_dict, dates_dict
    
    def kmeans_clustering(self, static_df, k_min=2, k_max=10, random_state=42):

        results, X, best_k, best_score = kmeans_catchment_clustering(
            static_df,
            k_min,
            k_max,
            random_state,
        )
    
        return results, X, best_k, best_score

    def plot_clusters(self, X, labels, sil_samples, k):
        plot_silhouette_and_clusters(X, labels, sil_samples, k)
        
        
    def add_cluster(self, static_df):

        static_df = static_df.copy()
    
        if self.use_clustering:
            if self.cluster_map is None:
                raise ValueError("Clustering enabled but cluster_map is None")
    
            static_df["cluster"] = static_df.index.map(self.cluster_map)
    
            if static_df["cluster"].isnull().any():
                raise ValueError("Some gauges missing in cluster_map")
    
        else:
            static_df["cluster"] = 0
    
        return static_df
        
