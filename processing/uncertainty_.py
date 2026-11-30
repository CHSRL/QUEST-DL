import pandas as pd
import numpy as np
from pathlib import Path

def run_mc_uncertainty(
    model,
    X_dyn_dict,
    X_stat_dict,
    y_dict,
    dates_dict,
    scaler_dyn,
    scaler_stat,
    scaler_y,
    model_path,
    n_samples=50,
    save_dir=None
):
    
    """
Estimate epistemic uncertainty using Monte Carlo (MC) Dropout for multiple
gauge stations.

Parameters
----------
model : BaseModel
    Trained model wrapper.
X_dyn_dict, X_stat_dict, y_dict, dates_dict : dict
    Dictionaries containing dynamic inputs, static attributes, targets,
    and corresponding dates for each gauge.
scaler_dyn, scaler_stat, scaler_y : object
    Scalers used for input normalization and target transformation.
model_path : str
    Path to the trained model checkpoint.
n_samples : int, default=50
    Number of stochastic forward passes for MC Dropout.
save_dir : str or Path, optional
    Directory to save per-gauge uncertainty results as CSV files.

Returns
-------
dict
    Dictionary containing a pandas DataFrame for each gauge with MC
    realizations, mean prediction, uncertainty statistics, confidence
    intervals, observed values, and predicted values.
"""

    from torch.utils.data import DataLoader
    from QuestDL.processing.dataloaders import SequenceDataset
    from QuestDL.processing.evaluate import evaluate_model

    all_gauges_dict = {}

    for gid in X_dyn_dict.keys():

        print(f"MC Dropout : Gauge {gid}")

        X_dyn = scaler_dyn.transform(
            X_dyn_dict[gid]
        )

        X_stat = scaler_stat.transform(
            X_stat_dict[gid]
        )

        y = scaler_y.transform(
            y_dict[gid]
        )

        dataset = SequenceDataset(
            X_dyn,
            y,
            X_stat
        )

        loader = DataLoader(
            dataset,
            batch_size=64,
            shuffle=False
        )

        results = evaluate_model(
            model=model,
            loader=loader,
            model_path=model_path,
            dates=dates_dict[gid],
            mc_dropout=True,
            mc_samples=True,
            n_samples=n_samples
        )

        runs = results["all_runs"]
        
        runs = scaler_y.inverse_transform(
            runs.reshape(-1, 1)
        ).reshape(runs.shape)
        
        # Enforce physical constraint: streamflow >= 0
        runs = np.clip(runs, 0, None)
        
        df = pd.DataFrame(
            runs.T,
            columns=[f"run_{i+1}" for i in range(runs.shape[0])]
        )

        # MC uncertainty statistics

        df["mean"] = np.mean(
            runs,
            axis=0
        )

        df["std"] = np.std(
            runs,
            axis=0
        )

        df["lower_ci"] = np.percentile(
            runs,
            5,
            axis=0
        )

        df["upper_ci"] = np.percentile(
            runs,
            95,
            axis=0
        )
        
        df["lower_ci"] = np.maximum(df["lower_ci"], 0)

        # Mean prediction
        
        preds = scaler_y.inverse_transform(
            results["predictions"].reshape(-1,1)
        ).flatten()
        
        preds = np.clip(preds, 0, None)

        targets = scaler_y.inverse_transform(
            results["targets"].reshape(-1, 1)
        ).flatten()

        df["observed"] = targets
        df["predicted"] = preds

        # Dates

        df["date"] = pd.to_datetime(
            dates_dict[gid]
        )

        df.set_index(
            "date",
            inplace=True
        )

        # Store gauge

        all_gauges_dict[gid] = {
            "dataframe": df
        }

        # Save if requested

        if save_dir is not None:

            save_path = Path(save_dir)
            save_path.mkdir(
                parents=True,
                exist_ok=True
            )

            df.to_csv(
                save_path /
                f"{gid}_mc_uncertainty.csv"
            )

    return all_gauges_dict


#%%new
from torch.utils.data import DataLoader

from QuestDL.processing.dataset import QuestDLDataset
from QuestDL.processing.evaluate import evaluate_model

def compute_aleatoric_uncertainty(
    all_sim_data,
    CID,
    model,
    scalers,
    model_path,
    batch_size=64
):
    
    """
Estimate aleatoric uncertainty from multiple perturbed input simulations.

Parameters
----------
all_sim_data : dict
    Dictionary containing simulated inputs, targets, static attributes,
    and dates for each simulation.
CID : iterable
    Collection of gauge IDs to evaluate.
model : BaseModel
    Trained model wrapper.
scalers : dict
    Dictionary containing the dynamic, static, and target variable scalers.
model_path : str
    Path to the trained model checkpoint.
batch_size : int, default=64
    Batch size used during model inference.

Returns
-------
dict
    Dictionary containing a pandas DataFrame for each gauge with
    simulation predictions, mean prediction, uncertainty statistics,
    confidence intervals, observed values, and predicted values.
"""

    scaler_dyn = scalers["dyn"]
    scaler_stat = scalers["stat"]
    scaler_y = scalers["y"]

    all_gauges_uncertainty = {}

    for gauge_id in CID:

        print(f"\nProcessing Gauge {gauge_id}")

        runs_list = []

        for sim_name, sim_data in all_sim_data.items():

            # Normalize

            X_dyn = scaler_dyn.transform(
                sim_data["X_dyn"][gauge_id]
            )

            X_stat = scaler_stat.transform(
                sim_data["X_stat"][gauge_id]
            )

            y = scaler_y.transform(
                sim_data["y"][gauge_id]
            )

            dataset = QuestDLDataset(
                X_dyn,
                X_stat,
                y
            )

            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False
            )

            results = evaluate_model(
                model=model,
                loader=loader,
                model_path=model_path
            )

            runs_list.append(
                results["predictions"]
            )

        # Shape:
        # (n_simulations, N)

        runs_array = np.array(
            runs_list
        )
        
        runs_array = scaler_y.inverse_transform(
            runs_array.reshape(-1, 1)
        ).reshape(runs_array.shape)
        
        # Streamflow cannot be negative
        runs_array = np.clip(runs_array, 0, None)

        # DataFrame

        df = pd.DataFrame(
            runs_array.T,
            columns=[
                f"sim_{i+1}"
                for i in range(
                    runs_array.shape[0]
                )
            ]
        )

        # Statistics

        df["mean"] = np.mean(
            runs_array,
            axis=0
        )

        df["std"] = np.std(
            runs_array,
            axis=0
        )

        df["lower_ci"] = np.percentile(
            runs_array,
            5,
            axis=0
        )

        df["upper_ci"] = np.percentile(
            runs_array,
            95,
            axis=0
        )

        # Reference simulation

        ref_sim = next(
            iter(all_sim_data)
        )

        df["observed"] = (
            all_sim_data[ref_sim]
            ["y"][gauge_id]
        )

        df["predicted"] = (
            df["mean"]
        )

        dates = (
            all_sim_data[ref_sim]
            ["dates"][gauge_id]
        )

        df["date"] = pd.to_datetime(
            dates
        )

        df.set_index(
            "date",
            inplace=True
        )

        # Store

        all_gauges_uncertainty[
            gauge_id
        ] = {
            "dataframe": df
        }
            
            
        

    return all_gauges_uncertainty
#%%
def calculate_p_r_factor(all_gauges_dict):
    
    """
Compute the P-factor and R-factor for MC Dropout uncertainty estimates.

Parameters
----------
all_gauges_dict : dict
    Dictionary containing per-gauge uncertainty DataFrames with observed
    values and prediction interval bounds.

Returns
-------
pandas.DataFrame
    DataFrame containing the P-factor (prediction interval coverage) and
    R-factor (normalized prediction interval width) for each gauge.
"""
    import numpy as np
    import pandas as pd

    results = []

    for gauge_id, gauge_data in all_gauges_dict.items():

        df = gauge_data["dataframe"]

        obs = np.array(df["observed"])       
        lower = np.asarray(df["lower_ci"])
        upper = np.asarray(df["upper_ci"])
        # P-factor
        inside = ((obs >= lower) & (obs <= upper)).astype(int)
        p_factor = np.mean(inside)

        # R-factor
        band_width = upper - lower
        r_factor = np.mean(band_width) / np.std(obs)

        results.append({
            "Gauge_ID": gauge_id,
            "P_factor": p_factor,
            "R_factor": r_factor
        })

    return pd.DataFrame(results)

#%%
def create_uncertainty_df(all_runs, predictions, targets):
    """
    Convert MC dropout runs into structured dataframe
    with percentile-based uncertainty intervals.
    """

    import pandas as pd
    import numpy as np

    # Create dataframe of all MC runs
    # Shape:
    # rows   -> time steps
    # columns -> MC runs
    df_runs = pd.DataFrame(
        all_runs.T,
        columns=[f"run_{i+1}" for i in range(all_runs.shape[0])]
    )

    run_cols = [
        col for col in df_runs.columns
        if col.startswith("run_")
    ]

    # Mean prediction
    df_runs["mean"] = df_runs[run_cols].mean(axis=1)

    # Standard deviation
    df_runs["std"] = df_runs[run_cols].std(axis=1)

    # 95% Confidence Interval
    simulations = df_runs[run_cols].values

    df_runs["lower"] = np.percentile(
        simulations,
        5,
        axis=1
    )

    df_runs["upper"] = np.percentile(
        simulations,
        95,
        axis=1
    )

    # Observed & deterministic prediction
    df_runs["observed"] = targets.flatten()

    df_runs["predictions"] = predictions.flatten()

    return df_runs

#%% aleatoric (input) uncertainty
def perturb_dyn(dyn, dates, dyn_vars, log_vars, rng, monthly=False, scale=1.0):
    """Perturbed copy of one station's dynamic array [T, F+2] as stored in the frames (log columns already log1p).

    For every forcing column the spread of the value on the same day of the year (month for the monthly time step)
    across the record gives a standard deviation. Precipitation and PET are multiplied by 1 + e, other variables get
    + e * std, with e drawn independently for every time step (e ~ N(0, scale)). The two seasonal columns are kept."""
    out = np.array(dyn, copy=True)
    idx = pd.DatetimeIndex(dates)
    key = idx.month.to_numpy() if monthly else idx.dayofyear.to_numpy()
    for j, name in enumerate(dyn_vars):
        raw = np.expm1(dyn[:, j]).astype(np.float64) if name in log_vars else dyn[:, j].astype(np.float64)
        std = pd.Series(raw).groupby(key).transform("std").fillna(0).to_numpy()
        e = rng.normal(0.0, scale, size=len(raw))
        if "prcp" in name or "pet" in name:
            new = np.clip(raw * (1.0 + e), 0, None)
        else:
            new = raw + e * std
        out[:, j] = np.log1p(np.clip(new, 0, None)) if name in log_vars else new
    return out.astype(np.float32)
