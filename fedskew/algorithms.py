"""The server step shared by the federated runs: FedAvg aggregation of the client state dicts, and the zero control
variates SCAFFOLD starts from."""
import copy

import torch


def zeros_like_params(model):
    return [torch.zeros_like(p) for p in model.parameters()]


def aggregate(global_model, client_states, weights):
    """Weighted average of the client state dicts into the global model (FedAvg aggregation)."""
    w = torch.tensor(weights, dtype=torch.float32)
    w = w / w.sum()
    new = copy.deepcopy(client_states[0])
    for k in new:
        new[k] = sum(wi * s[k].float() for wi, s in zip(w.tolist(), client_states)).to(new[k].dtype)
    global_model.load_state_dict(new)
