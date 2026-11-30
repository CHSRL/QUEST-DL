import numpy as np
import torch
from QuestDL.post_processing.metrics import nse, r2, rmse, kge, mae, pbias

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

def evaluate_model(
    model,
    loader,
    model_path: str,
    dates=None,
    metrics_list=("nse", "kge", "r2"),
    return_targets: bool = True,
    mc_dropout: bool = False,
    mc_samples=False,
    n_samples: int = 50,
    scaler_y=None
):

    """
    Evaluate a trained deep learning model on a dataset and compute
    performance metrics. The function supports both deterministic
    inference and epistemic uncertainty estimation using Monte Carlo
    (MC) Dropout.

    Parameters
    ----------
    model : BaseModel
        Trained model wrapper implementing the methods ``load()``,
        ``to_device()``, ``_unpack_batch()``, and containing the
        PyTorch model in ``model.model``.

    loader : torch.utils.data.DataLoader
        DataLoader containing the evaluation dataset.

    model_path : str
        Path to the saved model checkpoint.

    dates : array-like, optional, default=None
        Sequence of dates corresponding to the evaluation samples.
        If provided, they are included in the returned results.

    metrics_list : tuple of str, optional, default=("nse", "kge", "r2")
        List of evaluation metrics to compute. Currently retained for
        compatibility, although all implemented metrics are calculated.

    return_targets : bool, optional, default=True
        If True, include the target values in the returned results.

    mc_dropout : bool, optional, default=False
        If True, perform Monte Carlo Dropout inference to estimate
        epistemic uncertainty by enabling dropout layers during
        evaluation.

    mc_samples : bool, optional, default=False
        If True, store predictions from all MC Dropout forward passes
        in the returned dictionary.

    n_samples : int, optional, default=50
        Number of stochastic forward passes used for MC Dropout.

    scaler_y : object, optional, default=None
        Target variable scaler implementing an ``inverse_transform()``
        method. If provided, predictions and targets are converted back
        to their original streamflow units before computing evaluation
        metrics.

    Returns
    -------
    dict
        Dictionary containing model predictions, evaluation metrics,
        and optionally uncertainty estimates.

        The returned dictionary may contain the following keys:

        - ``predictions`` : ndarray
            Predicted values in normalized space.

        - ``targets`` : ndarray
            Observed target values in normalized space.

        - ``predictions_actual`` : ndarray
            Predictions transformed back to original units.

        - ``targets_actual`` : ndarray
            Targets transformed back to original units.

        - ``metrics`` : dict
            Performance metrics including:

            * NSE
            * R²
            * MAE
            * RMSE
            * KGE
            * PBIAS

            Additionally, metrics are computed separately for low-flow
            (≤5th percentile) and high-flow (≥95th percentile) events.

        - ``dates`` : array-like, optional
            Dates corresponding to the predictions.

        When ``mc_dropout=True``, the following additional outputs are
        included:

        - ``uncertainty`` : ndarray
            Standard deviation of MC predictions representing epistemic
            uncertainty.

        - ``lower_ci`` : ndarray
            5th percentile prediction interval.

        - ``upper_ci`` : ndarray
            95th percentile prediction interval.

        - ``all_runs`` : ndarray, optional
            Predictions from all stochastic forward passes with shape
            ``(n_samples, n_observations)`` when ``mc_samples=True``.

    Notes
    -----
    The function automatically loads the trained model from
    ``model_path`` before evaluation.

    For deterministic inference, a single forward pass is performed.

    For MC Dropout, dropout layers are activated during evaluation,
    multiple stochastic forward passes are executed, and the mean
    prediction is used for metric computation while the variability
    across predictions is used to quantify epistemic uncertainty.

    Extreme-flow performance is evaluated separately for:

    - Low flows (≤5th percentile of observed streamflow)
    - High flows (≥95th percentile of observed streamflow)

    Metrics are computed using streamflow values transformed back to
    their original units whenever ``scaler_y`` is provided.
    """
    # Load model
    model.load(model_path)

    # 🔥 MC DROPOUT PATH
    # MC DROPOUT EVALUATION
    if mc_dropout:
    
        model.model.eval()
        model.enable_dropout()
    
        all_preds = []
    
        with torch.no_grad():
    
            for _ in range(n_samples):
    
                preds_list = []
    
                for batch in loader:
    
                    X, y = model._unpack_batch(batch)
                    X, y = model.to_device(X, y)
    
                    if isinstance(X, (list, tuple)):
                        preds_batch = model.model(*X)
                    else:
                        preds_batch = model.model(X)
    
                    if isinstance(preds_batch, tuple):
                        preds_batch = preds_batch[0]
    
                    preds_list.append(preds_batch.cpu().numpy())
    
                preds_run = np.concatenate(preds_list, axis=0).squeeze()
    
                all_preds.append(preds_run)
    
        # shape: [n_samples, N]
        all_preds = np.stack(all_preds, axis=0)
    
        # Mean prediction
        preds = np.mean(all_preds, axis=0)
    
        # Uncertainty
        uncertainty = np.std(all_preds, axis=0)
    
        # Confidence intervals
        lower_ci = np.percentile(all_preds, 5, axis=0)
        upper_ci = np.percentile(all_preds, 95, axis=0)
    
        # Targets
        targets_list = []
    
        with torch.no_grad():
            for batch in loader:
    
                _, y = model._unpack_batch(batch)
    
                targets_list.append(y.numpy())
    
        targets = np.concatenate(targets_list, axis=0).squeeze()
        
        results = {
            "predictions": preds,
            "targets": targets,
            "uncertainty": uncertainty,
            "lower_ci": lower_ci,
            "upper_ci": upper_ci,
            "all_runs": all_preds
        }
    
    # NORMAL DETERMINISTIC
    else:
    
        model.model.eval()
    
        preds_list = []
        targets_list = []
    
        with torch.no_grad():
    
            for batch in loader:
    
                X, y = model._unpack_batch(batch)
                X, y = model.to_device(X, y)
    
                if isinstance(X, (list, tuple)):
                    preds_batch = model.model(*X)
                else:
                    preds_batch = model.model(X)
    
                if isinstance(preds_batch, tuple):
                    preds_batch = preds_batch[0]
    
                preds_list.append(preds_batch.cpu().numpy())
                targets_list.append(y.cpu().numpy())
    
        preds = np.concatenate(preds_list, axis=0).squeeze()
        targets = np.concatenate(targets_list, axis=0).squeeze()
    
        results = {
            "predictions": preds,
            "targets": targets
        }

    # METRICS (always on mean prediction)
    # Convert to original streamflow units
    
    if scaler_y is not None:
    
        preds_metric = scaler_y.inverse_transform(
            np.asarray(preds).reshape(-1, 1)
        ).flatten()
    
        targets_metric = scaler_y.inverse_transform(
            np.asarray(targets).reshape(-1, 1)
        ).flatten()
    
    else:
    
        preds_metric = preds
        targets_metric = targets
    
    # METRICS
    
    metrics = {
        "nse": nse(targets_metric, preds_metric),
        "r2": r2(targets_metric, preds_metric),
        "mae": mae(targets_metric, preds_metric),
        "rmse": rmse(targets_metric, preds_metric),
        "kge": kge(targets_metric, preds_metric),
        "pbias": pbias(targets_metric, preds_metric),
    }
    
    # Extreme Flow Metric Computation
    def compute_extreme_metrics(targets, preds, low_pct=5, high_pct=95):
    
        low_thresh = np.percentile(targets, low_pct)
        high_thresh = np.percentile(targets, high_pct)
    
        low_mask = targets <= low_thresh
        high_mask = targets >= high_thresh
    
        extreme_metrics = {}
    
        # Low Flow Metrics
        if np.sum(low_mask) > 5:
            extreme_metrics["nse_low"] = nse(targets[low_mask], preds[low_mask])
            extreme_metrics["r2_low"] = r2(targets[low_mask], preds[low_mask])
            extreme_metrics["mae_low"] = mae(targets[low_mask], preds[low_mask])
            extreme_metrics["rmse_low"] = rmse(targets[low_mask], preds[low_mask])
            extreme_metrics["kge_low"] = kge(targets[low_mask], preds[low_mask])
            extreme_metrics["pbias_low"] = pbias(targets[low_mask], preds[low_mask])
        else:
            for m in ["nse", "r2", "mae", "rmse", "kge", "pbias"]:
                extreme_metrics[f"{m}_low"] = np.nan
    
        # High Flow Metrics
        if np.sum(high_mask) > 5:
            extreme_metrics["nse_high"] = nse(targets[high_mask], preds[high_mask])
            extreme_metrics["r2_high"] = r2(targets[high_mask], preds[high_mask])
            extreme_metrics["mae_high"] = mae(targets[high_mask], preds[high_mask])
            extreme_metrics["rmse_high"] = rmse(targets[high_mask], preds[high_mask])
            extreme_metrics["kge_high"] = kge(targets[high_mask], preds[high_mask])
            extreme_metrics["pbias_high"] = pbias(targets[high_mask], preds[high_mask])
        else:
            for m in ["nse", "r2", "mae", "rmse", "kge", "pbias"]:
                extreme_metrics[f"{m}_high"] = np.nan
    
        return extreme_metrics
    
    extreme_metrics = compute_extreme_metrics(targets_metric,preds_metric)
    metrics.update(extreme_metrics)

    results["metrics"] = metrics
    results["predictions_actual"] = preds_metric
    results["targets_actual"] = targets_metric
    
    if mc_dropout:

        # Standard deviation uncertainty
        results["uncertainty"] = uncertainty
    
        # Percentile-based confidence intervals
        lower_ci = np.percentile(all_preds, 5, axis=0)
        upper_ci = np.percentile(all_preds, 95, axis=0)
    
        # Store bounds
        results["lower_ci"] = lower_ci
        results["upper_ci"] = upper_ci

    if mc_samples:
        results["all_runs"] = all_preds
    
    if return_targets:
        results["targets"] = targets

    if dates is not None:
        results["dates"] = dates[: len(preds)]
        
    return results