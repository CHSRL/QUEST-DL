from QuestDL.model_container.lstm_onlydyn import LSTMOnlyDyn
from QuestDL.model_container.lstm_statdyn import LSTMStatDyn
from QuestDL.model_container.ea_lstm import EALSTM
from QuestDL.model_container.lstm_withAttention import LSTMAttention
from QuestDL.model_container.Transformers import Transformer
from QuestDL.model_container.gru_models import GRUOnlyDyn, GRUStatDyn, GRUAttention, EAGRU
from QuestDL.model_container.tcn import TCN

MODEL_REGISTRY = {
    "LSTMOnlyDyn": LSTMOnlyDyn,
    "LSTMStatDyn": LSTMStatDyn,
    "EALSTM": EALSTM,
    "LSTMAttention": LSTMAttention,
    "Transformer": Transformer,
    "GRUOnlyDyn": GRUOnlyDyn,
    "GRUStatDyn": GRUStatDyn,
    "GRUAttention": GRUAttention,
    "EAGRU": EAGRU,
    "TCN": TCN,}

def initiate_model(
    model_name: str,
    hyperparams: dict,
    dim_in: dict,):
    
    """
    Initialize a model from QuestDL.model_container.

    Parameters
    ----------
    model_name : str
        Name of the model (e.g., 'Transformer', 'LSTMOnlyDyn')
    hyperparams : dict
        Model hyperparameters
    dim_in : dict
        Input dimensions (n_dyn, n_stat)

    Returns
    -------
    model : BaseModel
        Initialized model object
    """

    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Available models: {list(MODEL_REGISTRY.keys())}"
        )

    model_class = MODEL_REGISTRY[model_name]

    # Merge dimensions + hyperparameters
    config = {**dim_in, **hyperparams}

    model = model_class(config)
    return model
