"""Default settings for QuestRun.

Every key can be overridden in QuestRun(...), load_data(...) or setup(...).
Folders have no defaults: data_dir, results_dir and model_dir must be given.
"""

CONFIG = {
    # folders (required)
    "data_dir": None,
    "results_dir": None,
    "model_dir": None,

    # run
    "run_tag": "v2",                 # names saved models and results
    "basin_name": "Subernarekha",
    "model_name": "EALSTM",          # see QuestDL.processing.initiate_model.MODEL_REGISTRY

    # data
    "data_format": "camels_ind",     # camels_ind | generic | a DataAdapter instance (QuestDL.preprocessing.adapters)
    "data_schema": None,             # generic format: file and column names, area unit (see adapters.DEFAULT_SCHEMA)
    "log_dyn_vars": None,            # forcings log1p-transformed (None: the data format's default)
    "log_static_vars": None,         # static attributes log1p-transformed (None: the data format's default)
    "discharge_unit": "m3s",         # m3s | cfs | l_s | m3_day | mm_day
    "train_scope": None,             # None: use the options below | one-line choice of what the model trains on:
                                     #   "group"   the evaluated group (basin/region) only
                                     #   "all"     every group in the data, evaluated on the chosen group
                                     #   "holdout" every group except the evaluated gauges (prediction in ungauged places)
                                     #   "gauge"   the listed gauges only (needs gauges=[...])
    "gauges": None,                  # None: whole basin; else station numbers to evaluate
    "train_on": "basin",             # with gauges: basin | gauge
    "train_basins": None,            # None: [basin_name] | list of basins | "ALL"
    "holdout_target": False,         # exclude evaluated gauges from training
    "exclude_gauges": None,          # gauges removed before training and scoring (see qc_gauges.py)
    "data_end": None,                # cut every series after this date, e.g. "2013-12-31"
    "dyn_vars": None,                # forcing variables (None: format default)
    "static_vars": None,             # static attributes (None: format default)
    "timestep": "daily",             # daily | monthly (monthly mean of daily rates; then window counts months, e.g. 12)
    "min_days": 25,                  # monthly: valid days a month needs
    "window": 365,                   # input length, days (months when timestep="monthly")
    "train_end": "2000-12-31",
    "val_end": "2007-12-31",         # test period follows val_end
    "target_transform": "sqrt",      # none | sqrt | log, applied to mm/day
    "target_scaling": "pooled",      # pooled: one mean/std for all training gauges | gauge: each gauge uses its own

    # clustering
    "use_clusters": False,
    "n_clusters": None,              # None: best k by silhouette in [k_min, k_max]
    "cluster_features": None,        # None: the model's static attributes | list of any CAMELS-IND attributes to cluster on
    "cluster_map": None,             # None: cluster by k-means | {gauge_id: cluster} fixed assignment (no k-means, no merging)
    "k_min": 2,
    "k_max": 6,
    "min_cluster_gauges": 5,         # smaller clusters merge into the nearest larger one

    # training
    "train_model": True,
    "n_epochs": 2,
    "batch_size": 256,
    "learning_rate": 1e-3,
    "weight_decay": 1e-5,
    "loss": "MSE",                   # MSE | NSE | KGE (all models)
    "lr_scheduler": "plateau",
    "lr_patience": 3,
    "early_stopping_patience": 10,
    "clip_grad_norm": 1.0,
    "finetune": False,               # train on all training gauges, then continue on the evaluated gauges only
    "finetune_epochs": 20,
    "finetune_lr": 1e-4,
    "samples_per_epoch": 50000,      # random windows per epoch, None for all
    "val_samples": 20000,
    "n_seeds": 1,                    # >1 averages an ensemble
    "seed": 42,
    "num_workers": 0,
    "progress_bar": True,
    "device": "auto",                # "auto" (GPU if available) | "cpu" | "cuda" | "cuda:1" | "mps"

    # architecture
    "hidden_size": 128,
    "dropout": 0.3,
    "initial_forget_bias": 3.0,
    "tcn_kernel": 3,                 # receptive field = 1 + 2(kernel-1)(2^levels - 1) days
    "tcn_levels": 7,
    "d_model": 64,                   # Transformer
    "nhead": 4,
    "num_layers": 2,
    "dim_feedforward": 128,

    # outputs (None: under results_dir/<basin>/...)
    "figures_dir": None,
    "metrics_dir": None,
    "predictions_dir": None,
    "figures": ["overview", "performance", "diagnostics", "clusters"],
    "fig_format": "png",             # png | pdf | svg | jpg
    "fig_dpi": 140,
    "show_figures": True,
    "save_predictions": True,
    "save_metrics": True,
    "save_config": True,

    # optional analyses
    "run_mc_dropout": False,
    "mc_samples": 50,
    "run_aleatoric": False,          # perturb the forcings and predict again (input uncertainty)
    "aleatoric_samples": 50,
    "aleatoric_scale": 1.0,          # spread of the perturbation relative to the day-of-year spread of each variable
    "aleatoric_seed": 0,
    "plot_start": "2012-07-01",
    "plot_end": "2012-11-01",
    "plot_gauge": None,              # gauge for the all-models plot
}
