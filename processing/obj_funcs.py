import torch
import torch.nn as nn
import numpy as np

#%% Custom Evaluation Metrics

def KGE_obj(sim, obs):
    """
    Kling-Gupta Efficiency (KGE) loss function.

    Computes the KGE metric between simulated and observed values,
    considering correlation (r), variability ratio (alpha), and
    bias ratio (beta). Returns (1 - mean KGE) so it can be minimized
    during model training.

    Parameters
    ----------
    sim : torch.Tensor
        Simulated/predicted streamflow.
    obs : torch.Tensor
        Observed streamflow.

    Returns
    -------
    torch.Tensor
        Scalar loss value (1 - mean KGE).
    """
    sim_mean = torch.mean(sim, axis=0)
    obs_mean = torch.mean(obs, axis=0)
    r = torch.sum((sim - sim_mean) * (obs - obs_mean), axis=0) / (
        torch.sqrt(torch.sum((sim - sim_mean) ** 2, axis=0)) *
        torch.sqrt(torch.sum((obs - obs_mean) ** 2, axis=0))
    )
    alpha = torch.std(sim, axis=0) / torch.std(obs)
    beta = torch.sum(sim, axis=0) / torch.sum(obs)
    kge_ = 1 - torch.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)
    return 1 - kge_.mean()

def R2_obj(sim, obs):
    """
    Coefficient of Determination (R²) loss function.

    Computes the correlation-based R² metric between simulated
    and observed values. Returns (1 - mean R²) for minimization.

    Parameters
    ----------
    sim : torch.Tensor
        Simulated/predicted streamflow.
    obs : torch.Tensor
        Observed streamflow.

    Returns
    -------
    torch.Tensor
        Scalar loss value (1 - mean R²).
    """

    sim_mean = torch.mean(sim, axis=0)
    obs_mean = torch.mean(obs, axis=0)
    r = torch.sum((sim - sim_mean) * (obs - obs_mean), axis=0) / (
        torch.sqrt(torch.sum((sim - sim_mean) ** 2, axis=0)) *
        torch.sqrt(torch.sum((obs - obs_mean) ** 2, axis=0))
    )
    return 1 - r.mean()

def NSE_obj(sim, obs):
    """
    Nash-Sutcliffe Efficiency (NSE) loss function.

    Computes the NSE metric comparing simulated and observed
    streamflow. Returns (1 - mean NSE) so it can be minimized
    during training.

    Parameters
    ----------
    sim : torch.Tensor
        Simulated/predicted streamflow.
    obs : torch.Tensor
        Observed streamflow.

    Returns
    -------
    torch.Tensor
        Scalar loss value (1 - mean NSE).
    """
    obs_mean = torch.mean(obs, axis=0)
    nse = 1 - torch.sum((obs - sim) ** 2) / torch.sum((obs - obs_mean) ** 2)
    return 1 - nse.mean()