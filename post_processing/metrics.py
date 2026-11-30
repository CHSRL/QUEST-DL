import numpy as np

eps = 1e-6

def nse(y_obs, y_pred):
    """
    Compute the Nash–Sutcliffe Efficiency (NSE) coefficient.
    
    Parameters
    ----------
    y_obs : array-like
        Observed values.
    y_pred : array-like
        Predicted values.
    
    Returns
    -------
    float
        Nash–Sutcliffe Efficiency coefficient.
    """
    y_obs = np.asarray(y_obs)
    y_pred = np.asarray(y_pred)
    return 1 - np.sum((y_pred - y_obs) ** 2) / (np.sum((y_obs - y_obs.mean()) ** 2)+ eps)


def rmse(y_obs, y_pred):
    """
    Compute the Root Mean Square Error (RMSE).
    
    Parameters
    ----------
    y_obs : array-like
        Observed values.
    y_pred : array-like
        Predicted values.
    
    Returns
    -------
    float
        Root Mean Square Error.
    """
    y_obs = np.asarray(y_obs)
    y_pred = np.asarray(y_pred)
    return np.sqrt(np.mean((y_pred - y_obs) ** 2)+ eps)


def mae(y_obs, y_pred):
    """
    Compute the Mean Absolute Error (MAE).
    
    Parameters
    ----------
    y_obs : array-like
        Observed values.
    y_pred : array-like
        Predicted values.
    
    Returns
    -------
    float
        Mean Absolute Error.
    """
    y_obs = np.asarray(y_obs)
    y_pred = np.asarray(y_pred)
    return np.mean(np.abs(y_pred - y_obs))


def r2(y_obs, y_pred):
    """
    Compute the coefficient of determination (R²).
    
    Parameters
    ----------
    y_obs : array-like
        Observed values.
    y_pred : array-like
        Predicted values.
    
    Returns
    -------
    float
        Coefficient of determination (R²).
    """
    y_obs = np.asarray(y_obs)
    y_pred = np.asarray(y_pred)
    std_obs = np.std(y_obs) + eps
    std_pred = np.std(y_pred) + eps
    
    corr = np.cov(y_obs, y_pred)[0, 1] / (std_obs * std_pred)
    return corr ** 2


def kge(y_obs, y_pred):
    """
    Compute the Kling–Gupta Efficiency (KGE).
    
    Parameters
    ----------
    y_obs : array-like
        Observed values.
    y_pred : array-like
        Predicted values.
    
    Returns
    -------
    float
        Kling–Gupta Efficiency coefficient.
    """
    y_obs = np.asarray(y_obs)
    y_pred = np.asarray(y_pred)
    
    std_obs = np.std(y_obs) + eps
    mean_obs = np.mean(y_obs) + eps
    
    r = np.cov(y_obs, y_pred)[0, 1] / ((std_obs) * (np.std(y_pred) + eps))
    alpha = (np.std(y_pred) + eps) / std_obs
    beta = (np.mean(y_pred) + eps) / mean_obs

    return 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)


def pbias(y_obs, y_pred):
    """
    Percent Bias (PBIAS)
    Positive  -> Overestimation
    Negative  -> Underestimation
    """
    y_obs = np.asarray(y_obs)
    y_pred = np.asarray(y_pred)

    return 100 * np.sum(y_pred - y_obs) / (np.sum(y_obs) + eps)


# Extreme Flow Evaluation
def compute_extreme_metrics(y_obs, y_pred, low_pct=5, high_pct=95):
    """
    Compute overall, low-flow and high-flow metrics
    using percentile splitting.

    Parameters
    ----------
    y_obs : array-like
    y_pred : array-like
    low_pct : percentile for low flow (default=5)
    high_pct : percentile for high flow (default=95)

    Returns
    -------
    dict with overall, low, high metrics
    """

    y_obs = np.asarray(y_obs)
    y_pred = np.asarray(y_pred)

    results = {}

    # Overall Metrics
    results["NSE"] = nse(y_obs, y_pred)
    results["RMSE"] = rmse(y_obs, y_pred)
    results["MAE"] = mae(y_obs, y_pred)

    # Percentile Thresholds
    low_thresh = np.percentile(y_obs, low_pct)
    high_thresh = np.percentile(y_obs, high_pct)

    low_mask = y_obs <= low_thresh
    high_mask = y_obs >= high_thresh

    # Low Flow Metrics
    if np.sum(low_mask) > 5:
        results["NSE_low"] = nse(y_obs[low_mask], y_pred[low_mask])
        results["RMSE_low"] = rmse(y_obs[low_mask], y_pred[low_mask])
        results["MAE_low"] = mae(y_obs[low_mask], y_pred[low_mask])
    else:
        results["NSE_low"] = np.nan
        results["RMSE_low"] = np.nan
        results["MAE_low"] = np.nan

    # High Flow Metrics
    if np.sum(high_mask) > 5:
        results["NSE_high"] = nse(y_obs[high_mask], y_pred[high_mask])
        results["RMSE_high"] = rmse(y_obs[high_mask], y_pred[high_mask])
        results["MAE_high"] = mae(y_obs[high_mask], y_pred[high_mask])
    else:
        results["NSE_high"] = np.nan
        results["RMSE_high"] = np.nan
        results["MAE_high"] = np.nan

    return results

def log_nse(y_obs, y_pred, eps_frac=0.01):
    """
    NSE computed on log-transformed flows (sensitive to low flows).
    A small offset (eps_frac * mean observed flow) avoids log(0).
    """
    y_obs = np.asarray(y_obs, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    off = eps_frac * np.mean(y_obs) + eps
    return nse(np.log(y_obs + off), np.log(y_pred + off))


def fhv(y_obs, y_pred, top=0.02):
    """Percent bias of the top `top` fraction (default 2 %) of observed flows."""
    y_obs = np.asarray(y_obs, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    k = max(1, int(np.ceil(top * len(y_obs))))
    idx = np.argsort(y_obs)[-k:]
    return 100 * np.sum(y_pred[idx] - y_obs[idx]) / (np.sum(y_obs[idx]) + eps)


def flv(y_obs, y_pred, low=0.3, eps_frac=0.01):
    """
    Bias of the low-flow segment (lowest `low` fraction) of the log flow
    duration curve (Yilmaz et al., 2008). Closer to 0 is better.
    """
    y_obs = np.asarray(y_obs, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    off = eps_frac * np.mean(y_obs) + eps
    k = max(2, int(np.ceil(low * len(y_obs))))
    o = np.log(np.sort(y_obs)[:k] + off)
    s = np.log(np.sort(y_pred)[:k] + off)
    o = o - o.min()
    s = s - s.min()
    if np.sum(o) < 1e-3:   # low-flow segment is flat (e.g. many zero-flow days)
        return np.nan
    return -100 * (np.sum(s) - np.sum(o)) / (np.sum(o) + eps)


def compute_all_metrics(y_obs, y_pred):
    """
    Standard set of daily streamflow metrics (NSE, log-NSE, KGE, R2, PBIAS,
    FHV, FLV, RMSE, MAE) for one station / period.
    """
    y_obs = np.asarray(y_obs, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ok = np.isfinite(y_obs) & np.isfinite(y_pred)
    y_obs, y_pred = y_obs[ok], y_pred[ok]
    if len(y_obs) < 10:
        keys = ["nse", "log_nse", "kge", "r2", "pbias", "fhv", "flv", "rmse", "mae"]
        return {k: np.nan for k in keys}
    return {
        "nse": nse(y_obs, y_pred),
        "log_nse": log_nse(y_obs, y_pred),
        "kge": kge(y_obs, y_pred),
        "r2": r2(y_obs, y_pred),
        "pbias": pbias(y_obs, y_pred),
        "fhv": fhv(y_obs, y_pred),
        "flv": flv(y_obs, y_pred),
        "rmse": rmse(y_obs, y_pred),
        "mae": mae(y_obs, y_pred),
    }
