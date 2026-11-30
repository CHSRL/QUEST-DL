import numpy as np
import pandas as pd

def generate_simulated_forcings(
    forcings_,
    forcing_cols,
    n_sim=10
):
    """
    Generate perturbed meteorological forcings
    for aleatoric uncertainty analysis.
    """

    all_simulated_forcings = {}

    for gauge_id, df in forcings_.items():

        print(f"\nProcessing gauge: {gauge_id}")

        df = df.copy()

        if not isinstance(df.index, pd.DatetimeIndex):
            df["date"] = pd.to_datetime(
                df[["year","month","day"]],
                errors="coerce"
            )

            df = df.set_index("date").sort_index()

        df = df.dropna()

        df["day_of_year"] = df.index.dayofyear

        std_dict = {}

        for col in forcing_cols:

            if col not in df.columns:
                raise ValueError(f"{col} not found")

            std_doy = df.groupby("day_of_year")[col].std()

            std_dict[col] = (
                df["day_of_year"]
                .map(std_doy)
                .fillna(0)
            )

        sim_dict = {}

        for sim in range(n_sim):

            df_sim = df.copy()

            for col in forcing_cols:

                std = std_dict[col].values
                safe_std = std + 1e-6

                noise = np.random.normal(
                    loc=0,
                    scale=std
                )

                if "prcp" in col or "pet" in col:

                    df_sim[col] = (
                        df_sim[col]
                        * (1 + noise / safe_std)
                    )

                    df_sim[col] = (
                        df_sim[col]
                        .clip(lower=0)
                    )

                else:

                    df_sim[col] = (
                        df_sim[col] + noise
                    )

            df_sim = df_sim.drop(
                columns=["day_of_year"],
                errors="ignore"
            )

            sim_dict[f"sim_{sim+1}"] = df_sim

        all_simulated_forcings[gauge_id] = sim_dict

    return all_simulated_forcings

def reformat_simulations(
    all_simulated_forcings
):
    """
    Reorganize simulated forcings from:
    gauge -> simulation

    into:
    simulation -> gauge
    """

    sim_first_forcings = {}

    example_gauge = next(
        iter(all_simulated_forcings)
    )

    sim_names = (
        all_simulated_forcings[
            example_gauge
        ].keys()
    )

    for sim_name in sim_names:

        sim_dict = {}

        for gauge_id, sim_data in (
            all_simulated_forcings.items()
        ):

            sim_dict[str(gauge_id)] = (
                sim_data[sim_name]
            )

        sim_first_forcings[sim_name] = sim_dict

    return sim_first_forcings

def prepare_simulation_data(
    sim_first_forcings,
    preprocessor,
    CID,
    observed,
    static
):
    """
    Prepare model-ready datasets
    for all forcing simulations.
    """

    all_sim_data = {}

    for sim_name, sim_forcings_dict in (
        sim_first_forcings.items()
    ):

        print(f"Processing {sim_name}")

        (
            X_dyn_dict,
            X_stat_dict,
            y_dict,
            dates_dict
        ) = preprocessor.prepare_data(
            CID,
            observed,
            sim_forcings_dict,
            static
        )

        all_sim_data[sim_name] = {

            "X_dyn": X_dyn_dict,
            "X_stat": X_stat_dict,
            "y": y_dict,
            "dates": dates_dict
        }

    return all_sim_data
