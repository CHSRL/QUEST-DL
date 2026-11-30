def train_model(
    model,
    train_loader,
    val_loader=None,
    n_epochs: int = 50,
    clip_grad_norm: float | None = None,
    model_path= 'str',
    loss_path= 'str'
):
    """
    Train a model.

    Parameters
    ----------
    model : BaseModel
        Initialized model
    train_loader : DataLoader
        Training data loader
    val_loader : DataLoader, optional
        Validation data loader
    n_epochs : int
        Number of epochs
    clip_grad_norm : float, optional
        Gradient clipping value

    Returns
    -------
    history : dict
        Training history
    """

    history = model.fit(
        train_loader,
        val_loader,
        n_epochs=n_epochs,
        checkpoint_path = model_path,
        clip_grad_norm=clip_grad_norm,
        )


    loss_history = history["history"]
    
    import pandas as pd
    import os

    df = pd.DataFrame({
        "epoch": range(1, len(loss_history["train_loss"]) + 1),
        "train_loss": loss_history["train_loss"],
        "val_loss": loss_history["val_loss"],
    })
    
    if loss_path is not None:
         os.makedirs(os.path.dirname(loss_path), exist_ok=True)
         df.to_csv(loss_path, index=False)
    
    df.to_csv(loss_path, index=False)
    
    return history
        
