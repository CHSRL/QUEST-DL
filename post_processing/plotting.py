import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
import numpy as np
import os
import pandas as pd

def plot_gauge(
    df,
    gauge_id,
    model_name=None,
    n=None,
    start_date=None,
    end_date=None,
    save_dir=None
):
    """
    Plot observed and predicted streamflow with uncertainty bounds for a
    single gauge station.
    
    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing observed values, predictions, uncertainty
        bounds, and dates.
    gauge_id : str or int
        Gauge station identifier.
    model_name : str, optional
        Name of the prediction model.
    n : int, optional
        Number of samples to plot.
    save_dir : str, optional
        Directory to save the generated plot.
    
    Returns
    -------
    None
    """
    
    os.makedirs(save_dir, exist_ok=True)

        
    # Ensure index is datetime
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    
    # Filter by date range
    if start_date is not None:
        start_date = pd.to_datetime(start_date)
    
    if end_date is not None:
        end_date = pd.to_datetime(end_date)
    
    if start_date is not None and end_date is not None:
        df = df.loc[start_date:end_date]
    
    elif start_date is not None:
        df = df.loc[start_date:]
    
    elif end_date is not None:
        df = df.loc[:end_date]
    
    elif n is not None:
        df = df.iloc[:n]
    
    # Check if dataframe is empty
    if df.empty:
        print(
            f"Skipping gauge {gauge_id}: "
            f"no data available from {start_date} to {end_date}"
        )
        return
    
    

    low_thresh = np.percentile(df["observed"], 5)
    high_thresh = np.percentile(df["observed"], 95)

    plt.figure(figsize=(10,6))
    
    plt.title(
    f"Gauge {gauge_id}-{model_name}",
    fontsize=20)
    
    plt.xlabel(
        "Date",
        fontsize=20)
    
    plt.ylabel("Streamflow",fontsize=20)
    
    # Tick labels
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    
    # Legend
    # plt.legend(fontsize=24)
    
    plt.grid(False)

    # Observed and predicted
    plt.plot(df.index, df["observed"],
             label="Observed", linewidth=2)

    plt.plot(df.index, df["predicted"],
             label="Predicted", linewidth=2)

    # Uncertainty band
    plt.fill_between(
        df.index,
        df["lower_ci"],
        df["upper_ci"],
        alpha=0.3,
        label="Aleatoric Uncertainty"
    )

    # Thresholds
    plt.axhline(
        high_thresh,
        color="red",
        linestyle="--",
        label="95th percentile"
    )

    plt.axhline(
        low_thresh,
        color="blue",
        linestyle="--",
        label="5th percentile"
    )

    # Highlight high-flow events
    high_mask = df["observed"] >= high_thresh

    plt.scatter(
        df.index[high_mask],
        df["observed"][high_mask],
        color="red",
        s=7,
        label="High-flow events",
        zorder=5
    )

    # Highlight low-flow events
    low_mask = df["observed"] <= low_thresh

    plt.scatter(
        df.index[low_mask],
        df["observed"][low_mask],
        color="blue",
        s=7,
        label="Low-flow events",
        zorder=5
    )

    plt.title(f"Gauge {gauge_id}-{model_name}", fontsize=26)
    plt.xlabel("Date")
    plt.ylabel("Streamflow")
    
    # Format x-axis as Month Year
    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    
    # Rotate date labels for better readability
    plt.xticks(rotation=0, ha="right")
    
    plt.legend(fontsize=16, loc="upper right")
    plt.grid(False)

    plt.tight_layout()
    
    # 18. Save figure
    output_file = save_dir / f"Gauge_{gauge_id}.png"

    print(f"Saving plot to: {output_file}")

    plt.savefig(
        str(output_file),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()
    
    
def plot_all_gauges(
    all_gauges_dict,
    model_name,
    n=None,
    start_date=None,
    end_date=None,
    save_dir="plots"
):
        
    for gid, data in all_gauges_dict.items():
    
        df = data["dataframe"]
    
        print(f"\nGauge: {gid}")
        print(f"Original dataframe shape: {df.shape}")
        print(f"Date range: {df.index.min()} to {df.index.max()}")
    
        plot_gauge(
            df,
            gid,
            model_name,
            n=n,
            start_date=start_date,
            end_date=end_date,
            save_dir=save_dir
        )
#%%

def scatter_gauge(df, gauge_id):
    """
    Create a scatter plot of observed versus predicted streamflow for a
    single gauge station.
    
    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing observed and predicted streamflow.
    gauge_id : str or int
        Gauge station identifier.
    
    Returns
    -------
    None
    """

    plt.figure(figsize=(6,6))

    plt.scatter(
        df["observed"],
        df["predicted"],
        alpha=0.5
    )

    # 1:1 reference line
    min_val = min(df["observed"].min(), df["predicted"].min())
    max_val = max(df["observed"].max(), df["predicted"].max())

    plt.plot(
        [min_val, max_val],
        [min_val, max_val],
        linestyle="--"
    )

    plt.xlabel("Observed Streamflow")
    plt.ylabel("Predicted Streamflow")

    plt.title(f"Scatter Plot - Gauge {gauge_id}")

    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
def scatter_all_gauges(all_gauges_dict):
    """
    Generate scatter plots for all gauge stations.
    
    Parameters
    ----------
    all_gauges_dict : dict
        Dictionary containing per-gauge DataFrames.
    
    Returns
    -------
    None
    """

    for gid, data in all_gauges_dict.items():

        df = data["dataframe"]

        scatter_gauge(df, gid)
        
#%%
import os
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Sequence, Optional


def plot_loss_curve(
    train_losses: Sequence[float],
    val_losses: Optional[Sequence[float]] = None,
    plot_path: Optional[str | Path] = None,
    filename: str = "trainntest_vs_epoch.png",
    model_name: str = "Model",
    show: bool = True,
):
    """
    Plot training and validation/testing loss vs epochs.

    Parameters
    ----------
    train_losses : Sequence[float]
        Training loss values per epoch
    val_losses : Sequence[float], optional
        Validation or test loss values per epoch
    save_path : str or Path, optional
        Path to save the figure (e.g. 'loss_curve.png')
    show : bool, default=True
        Whether to display the plot
    """
    
    plt.rcParams.update({
    "font.size": 18,        # default text size
    "axes.titlesize": 24,   # title size
    "axes.labelsize": 20,   # x/y label size
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 18
})

    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_losses,linewidth=2)#, label="Training Loss", linewidth=2)

    if val_losses is not None:
        plt.plot(epochs, val_losses, linewidth=2)#, label="Validation/Test Loss", linewidth=2)
        
    plt.yscale("log")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Loss vs Epoch for {model_name}")
    
    plt.xticks
    plt.yticks
    
    plt.grid(False)

    if plot_path is not None:
        os.makedirs(plot_path, exist_ok=True)
        save_file = os.path.join(plot_path, filename)
        plt.savefig(save_file, dpi=300, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()
        
def plot_loss_curve_from_csv(loss_csv, plot_path, filename,model_name):
    
    import pandas as pd

    df = pd.read_csv(loss_csv)

    plot_loss_curve(
        train_losses=df["train_loss"].tolist(),
        val_losses=df["val_loss"].tolist(),
        plot_path=plot_path,
        filename=filename,
        model_name=model_name
    )

#%%
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_all_models_for_gauge(
    result_dir,
    basin_name,
    cluster_id,
    gauge_id,
    n_epochs=2000,
    total_samples=10000,
):
    """
    Plot observed and predicted streamflow for all models
    for a single gauge station.

    Parameters
    ----------
    result_dir : str or Path
        Root directory containing the Results folder.

    basin_name : str
        Basin name, e.g. "Subernarekha" or "Godavari".

    cluster_id : int
        Cluster number.

    gauge_id : int or str
        Gauge station ID.

    n_epochs : int
        Number of training epochs.

    total_samples : int
        Number of samples used for training.
    """
    
    models = [
        "LSTMOnlyDyn",
        "LSTMStatDyn",
        "EALSTM",
        "LSTMAttention",
        "Transformer"
    ]

    result_dir = Path(result_dir)

    prediction_dir = (
        result_dir
        / basin_name
        / "Predictions"
    )

    dfs = {}

    for model in models:

        csv_path = (
            prediction_dir
            / f"{model}_Gauge_{gauge_id}_"
              f"Predicted_Observed_{n_epochs}_{total_samples}.csv")

        if not csv_path.exists():

            print(f"File not found:\n{csv_path}")

            continue

        print(f"Reading: {csv_path.name}")

        df = pd.read_csv(csv_path)

        # Convert date
        df["Date"] = pd.to_datetime(df["Date"])

        # Sort by date
        df = (
            df
            .sort_values("Date")
            .reset_index(drop=True)
        )

        dfs[model] = df

    # Check loaded models
    print(
        f"\nModels successfully loaded: "
        f"{list(dfs.keys())}"
    )

    if len(dfs) == 0:

        print(
            f"No prediction files found for "
            f"Gauge {gauge_id}" )
        return None

#create figures
    fig, axes = plt.subplots(
        len(dfs),
        1,
        figsize=(15, 15),
        sharex=True)

    # If only one model is available
    if len(dfs) == 1:
        axes = [axes]

    # Plot each model

    for ax, model in zip(axes, dfs.keys()):

        df = dfs[model]

        x = df["Date"]

        observed = df["Observed_Streamflow"]
        predicted = df["Predicted_Streamflow"]

        low_thresh = np.percentile(observed, 5)
        high_thresh = np.percentile(observed, 95)


        obs_line, = ax.plot(
            x,
            observed,
            linewidth=1.5,
            label="Observed")

        pred_line, = ax.plot(
            x,
            predicted,
            linewidth=1.5,
            label="Predicted")

        p95_line = ax.axhline(
            high_thresh,
            linestyle="--",
            linewidth=1.2,
            label="95th percentile")

        p5_line = ax.axhline(
            low_thresh,
            linestyle="--",
            linewidth=1.2,
            label="5th percentile")

        high_mask = observed >= high_thresh

        high_pts = ax.scatter(
            x[high_mask],
            observed[high_mask],
            color="red",
            s=10,
            label="High-flow events",
            zorder=5)

        low_mask = observed <= low_thresh

        low_pts = ax.scatter(
            x[low_mask],
            observed[low_mask],
            color="blue",
            s=10,
            label="Low-flow events",
            zorder=5)

        ax.set_title(
            f"Gauge {gauge_id} - {model}",
            fontsize=20)
        ax.grid(False)

    fig.supxlabel("Dates",ontsize=18)

    fig.supylabel("Streamflow",fontsize=18)

    for ax in axes[:-1]:
        ax.tick_params(
            axis="x",
            labelbottom=False)

    for ax in axes:
        ax.tick_params(
            axis="y",
            labelsize=16)

    axes[-1].tick_params(
        axis="x",
        labelsize=16)

    handles = [
        obs_line,
        pred_line,
        p95_line,
        p5_line,
        high_pts,
        low_pts]

    labels = [
        "Observed",
        "Predicted",
        "95th percentile",
        "5th percentile",
        "High-flow events",
        "Low-flow events"]

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=20,
        frameon=True)

    plt.tight_layout(
        rect=[0.03, 0.03, 1, 0.96])

    save_dir = (
        result_dir
        / basin_name
        / f"Cluster_{cluster_id}"
        / "Combined_Plots")

    save_dir.mkdir(
        parents=True,
        exist_ok=True)

    save_path = (
        save_dir
        / f"Gauge_{gauge_id}_All_Models.png")

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight")

    print(f"\nFigure saved to:\n{save_path}")
    plt.show()

    # Close figure after showing/saving
    plt.close(fig)

    return save_path


#%%
def plot_mc_dropout_comparison(
    result_dir,
    basin_name,
    cluster_id,
    gauge_id,
    models=None,
):
    """
    Plot observed and predicted streamflow with epistemic
    uncertainty from MC Dropout for multiple models.

    Parameters
    ----------
    result_dir : str or Path
        Path to the Results directory.

    basin_name : str
        Name of the basin, e.g. "Subernarekha".

    cluster_id : int
        Cluster number.

    gauge_id : int or str
        Gauge station ID.

    models : list, optional
        List of model names.
    """

    if models is None:

        models = [
            "LSTMOnlyDyn",
            "LSTMStatDyn",
            "EALSTM",
            "LSTMAttention",
            "Transformer",
        ]

    # Convert to Path
    result_dir = Path(result_dir)

    dfs = {}

    for model in models:

        csv_path = (
            result_dir
            / basin_name
            / f"Cluster_{cluster_id}"
            / model
            / "MC_Dropout"
            / "New"
            / f"{gauge_id}_mc_uncertainty.csv")

        if not csv_path.exists():

            print(f"{csv_path} not found")
            continue

        print(f"Reading: {csv_path.name}")

        df = pd.read_csv(csv_path)

        # Convert date
        df["date"] = pd.to_datetime(
            df["date"])

        # Sort by date
        df = (
            df
            .sort_values("date")
            .reset_index(drop=True))

        dfs[model] = df

    print(
        f"\nModels successfully loaded: "
        f"{list(dfs.keys())}")

    if len(dfs) == 0:
        print(
            f"No MC Dropout files found "
            f"for Gauge {gauge_id}")
        return None

    fig, axes = plt.subplots(
        len(dfs),
        1,
        figsize=(15, 15),
        sharex=True)

    # Handle single model
    if len(dfs) == 1:
        axes = [axes]

    for ax, model in zip(axes, dfs.keys()):

        df = dfs[model]

        low_thresh = np.percentile(df["observed"],5)

        high_thresh = np.percentile(df["observed"],95)

        obs, = ax.plot(
            df["date"],
            df["observed"],
            linewidth=2,
            label="Observed")

        pred, = ax.plot(
            df["date"],
            df["predicted"],
            linewidth=2,
            label="Predicted")

        unc = ax.fill_between(
            df["date"],
            df["lower_ci"],
            df["upper_ci"],
            alpha=0.30,
            label="Epistemic Uncertainty")
        
        p95 = ax.axhline(
            high_thresh,
            color="red",
            linestyle="--",
            label="95th percentile")
        
        p5 = ax.axhline(
            low_thresh,
            color="blue",
            linestyle="--",
            label="5th percentile")
        
        high_mask = (df["observed"] >= high_thresh)

        high_pts = ax.scatter(
            df.loc[high_mask, "date"],
            df.loc[high_mask, "observed"],
            color="red",
            s=10,
            label="High-flow events",
            zorder=5)

        low_mask = (
            df["observed"] <= low_thresh)

        low_pts = ax.scatter(
            df.loc[low_mask, "date"],
            df.loc[low_mask, "observed"],
            color="blue",
            s=10,
            label="Low-flow events",
            zorder=5)
        
        ax.set_title(
            f"Gauge {gauge_id} - {model}",
            fontsize=16)

        ax.tick_params(
            axis="y",
            labelsize=16)

        ax.grid(False)

    fig.supxlabel(
        "Dates",
        fontsize=18)

    fig.supylabel(
        "Streamflow",
        fontsize=18)
    
    for ax in axes[:-1]:

        ax.tick_params(
            axis="x",
            labelbottom=False)
        
    handles = [
        obs,
        pred,
        unc,
        p95,
        p5,
        high_pts,
        low_pts,]

    labels = [
        "Observed",
        "Predicted",
        "Epistemic Uncertainty",
        "95th percentile",
        "5th percentile",
        "High-flow events",
        "Low-flow events",]

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        fontsize=18,
        frameon=True,)

    plt.tight_layout(
        rect=[0.03, 0.03, 1, 0.96])
    
    save_dir = (
        result_dir
        / basin_name
        / f"Cluster_{cluster_id}"
        / "Combined_Plots")

    save_dir.mkdir(
        parents=True,
        exist_ok=True)

    save_path = (
        save_dir
        / f"Gauge_{gauge_id}_MC_Dropout_Comparison.png")

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight")

    print(f"\nFigure saved to:\n{save_path}")
    plt.show()
    plt.close(fig)

    return save_path

#%%
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_aleatoric_comparison(
    result_dir,
    basin_name,
    cluster_id,
    gauge_id,
    models=None,
):
    """
    Plot observed and predicted streamflow with aleatoric
    uncertainty for multiple models for one gauge station.

    Parameters
    ----------
    result_dir : str or Path
        Path to the Results directory.

    basin_name : str
        Name of the basin, e.g. "Godavari".

    cluster_id : int
        Cluster number.

    gauge_id : int or str
        Gauge station ID.

    models : list, optional
        List of model names.
    """

    if models is None:
        models = [
            "LSTMOnlyDyn",
            "LSTMStatDyn",
            "EALSTM",
            "LSTMAttention",
            "Transformer",
        ]

    # Convert to Path
    result_dir = Path(result_dir)

    dfs = {}

    for model in models:

        csv_path = (
            result_dir
            / basin_name
            / f"Cluster_{cluster_id}"
            / model
            / "Aleatoric"
            / "X"
            / f"Gauge_{gauge_id}_Aleatoric.csv")

        if not csv_path.exists():

            print(f"File not found:\n{csv_path}")
            continue

        print(f"Reading: {csv_path.name}")

        df = pd.read_csv(csv_path)

        # Convert date
        df["date"] = pd.to_datetime(
            df["date"])

        # Sort by date
        df = (
            df
            .sort_values("date")
            .reset_index(drop=True))

        dfs[model] = df

    # Check whether files were loaded

    print(
        f"\nModels successfully loaded: "
        f"{list(dfs.keys())}")

    if len(dfs) == 0:

        print(
            f"No aleatoric prediction files found "
            f"for Gauge {gauge_id}")

        return None

    fig, axes = plt.subplots(
        len(dfs),
        1,
        figsize=(15, 15),
        sharex=True)

    # Handle single model case
    if len(dfs) == 1:
        axes = [axes]

    # Plot each model

    for ax, model in zip(axes, dfs.keys()):

        df = dfs[model]

        x = df["date"]

        observed = df["observed"]
        predicted = df["predicted"]

        low_thresh = np.percentile(observed,5)

        high_thresh = np.percentile(observed,95)

        obs, = ax.plot(
            x,
            observed,
            linewidth=2,
            label="Observed")

        pred, = ax.plot(
            x,
            predicted,
            linewidth=2,
            label="Predicted")

        unc = ax.fill_between(
            x,
            df["lower_ci"],
            df["upper_ci"],
            alpha=0.30,
            label="Aleatoric uncertainty")

        p95 = ax.axhline(
            high_thresh,
            color="red",
            linestyle="--",
            label="95th percentile")

        p5 = ax.axhline(
            low_thresh,
            color="blue",
            linestyle="--",
            label="5th percentile" )

        high_mask = (
            observed >= high_thresh)

        high_pts = ax.scatter(
            x[high_mask],
            observed[high_mask],
            color="red",
            s=10,
            label="High-flow events",
            zorder=5)

        low_mask = (
            observed <= low_thresh)

        low_pts = ax.scatter(
            x[low_mask],
            observed[low_mask],
            color="blue",
            s=10,
            label="Low-flow events",
            zorder=5)

        ax.set_title(
            f"Gauge {gauge_id} - {model}",
            fontsize=18)

        ax.grid(False)

    fig.supxlabel("Dates",fontsize=13)

    fig.supylabel("Streamflow",fontsize=13)

    for ax in axes[:-1]:

        ax.tick_params(
            axis="x",
            labelbottom=False)

    handles = [
        obs,
        pred,
        unc,
        p95,
        p5,
        high_pts,
        low_pts,]

    labels = [
        "Observed",
        "Predicted",
        "Aleatoric uncertainty",
        "95th percentile",
        "5th percentile",
        "High-flow events",]

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        fontsize=16,
        frameon=True,)

    plt.tight_layout(
        rect=[0.03, 0.03, 1, 0.96])

    save_dir = (
        result_dir
        / basin_name
        / f"Cluster_{cluster_id}"
        / "Combined_Plots")

    save_dir.mkdir(
        parents=True,
        exist_ok=True)

    save_path = (save_dir/ f"Gauge_{gauge_id}_Aleatoric_Comparison.png")

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight")

    print( f"\nFigure saved to:\n{save_path}")

    plt.show()

    # Close figure
    plt.close(fig)

    return save_path
#%%
def plot_nse_cdf(
    result_dir,
    basin_name,
    n_epochs=2000,
):
    """
    Plot the cumulative distribution function (CDF)
    of NSE values across gauges for all models.

    Parameters
    ----------
    result_dir : str or Path
        Directory containing the station-wise metric CSV files.

    basin_name : str
        Basin name, e.g. "Godavari" or "Subernarekha".

    n_epochs : int
        Number of training epochs used for the model.
    """

    result_dir = Path(result_dir)

    # Output directory

    save_dir = (
        result_dir
        / basin_name
        / "Metrics"
    )

    save_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Model names

    model_names = {
        f"LSTMOnlyDyn_StationWiseMetrics_{n_epochs}":
            "LSTM (Dynamic Only)",

        f"LSTMStatDyn_StationWiseMetrics_{n_epochs}":
            "LSTM (Static + Dynamic)",

        f"EALSTM_StationWiseMetrics_{n_epochs}":
            "EA-LSTM",

        f"LSTMAttention_StationWiseMetrics_{n_epochs}":
            "LSTM + Attention",

        f"Transformer_StationWiseMetrics_{n_epochs}":
            "Transformer",
    }

    # Find CSV files

    csv_files = result_dir.glob("*.csv")

    # Create figure

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    files_found = False

    # Read each model's metrics

    for file in csv_files:

        if file.stem not in model_names:
            continue

        files_found = True

        df = pd.read_csv(file)

        if "nse" not in df.columns:
            print(
                f"'nse' column not found in {file.name}"
            )
            continue

        # Remove NaN values
        nse = (
            df["nse"]
            .dropna()
            .values
        )

        if len(nse) == 0:
            print(
                f"No valid NSE values in {file.name}"
            )
            continue

        # Sort NSE
        nse_sorted = np.sort(nse)

        # Calculate CDF
        cdf = (
            np.arange(1, len(nse_sorted) + 1)
            / len(nse_sorted)
        )

        model_name = model_names[
            file.stem
        ]

        # Plot
        ax.plot(
            nse_sorted,
            cdf,
            linewidth=2,
            label=model_name
        )

    # Check whether files were found

    if not files_found:

        print(
            f"No matching station-wise metric files "
            f"found in:\n{result_dir}")

        plt.close(fig)

        return None

    ax.set_xlabel(
        "NSE",
        fontsize=16)

    ax.set_ylabel(
        "CDF",
        fontsize=16)

    ax.set_title(
        "CDF of NSE Across Gauges",
        fontsize=18)

    ax.grid(False)

    ax.tick_params(
        axis="both",
        labelsize=14)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
        frameon=False,
        fontsize=12)

    plt.tight_layout()
    
    save_path = (save_dir/ "CDF_Vs_nse.png")

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight")

    print(f"\nCDF plot saved to:\n{save_path}")
    plt.show()
    plt.close(fig)

    return save_path