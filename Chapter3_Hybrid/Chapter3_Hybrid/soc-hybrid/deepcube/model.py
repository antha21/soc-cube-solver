# deepcube/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from deepcube.soc_env import ENV_VERSION, STATE_DIM, NUM_ACTIONS

PESSIMISTIC_VALUE_BIAS = -14.0


def indices_to_onehot(idx):
    """(..., 21) int64 tensor of active positions -> (..., 484) float32 one-hot (on idx.device)."""
    lead = idx.shape[:-1]
    flat = idx.reshape(-1, idx.shape[-1])
    out = torch.zeros(flat.shape[0], STATE_DIM, dtype=torch.float32, device=idx.device)
    out.scatter_(1, flat, 1.0)
    return out.reshape(*lead, STATE_DIM)


class DeepCubeSOCNet(nn.Module):
    """
    Shared torso (484 -> 4096 -> 2048, ELU) with a policy head (18 HTM actions) and a
    scalar value head v(s) = estimated *negative* cost-to-go (solved state ~ 0).

    Pessimistic initialisation: value_out.weight = 0 and value_out.bias = -14, so every
    state initially looks "far from solved".  Without this, never-visited states get
    arbitrary (often positive) values and the Bellman max() in ADI latches onto those
    hallucinated optimistic children and the values blow up.
    """

    def __init__(self, input_dim=STATE_DIM, action_dim=NUM_ACTIONS,
                 hidden1=4096, hidden2=2048, head_dim=512,
                 value_bias_init=PESSIMISTIC_VALUE_BIAS):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)

        self.policy_fc = nn.Linear(hidden2, head_dim)
        self.policy_out = nn.Linear(head_dim, action_dim)

        self.value_fc = nn.Linear(hidden2, head_dim)
        self.value_out = nn.Linear(head_dim, 1)

        self._init_weights(value_bias_init)

    def _init_weights(self, value_bias_init):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)          # Glorot, as in the paper
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.value_out.weight)
        nn.init.constant_(self.value_out.bias, float(value_bias_init))

    def forward(self, x):
        x = F.elu(self.fc1(x))
        x = F.elu(self.fc2(x))
        policy_logits = self.policy_out(F.elu(self.policy_fc(x)))
        value = self.value_out(F.elu(self.value_fc(x)))
        return value, policy_logits


def net_config(model):
    return dict(input_dim=model.fc1.in_features, action_dim=model.policy_out.out_features,
                hidden1=model.fc1.out_features, hidden2=model.fc2.out_features,
                head_dim=model.policy_fc.out_features)


def save_checkpoint(path, model, target_model=None, **meta):
    payload = {"model": model.state_dict(), "env_version": ENV_VERSION,
               "net_config": net_config(model), **meta}
    if target_model is not None:
        payload["target_model"] = target_model.state_dict()
    torch.save(payload, path)


def load_checkpoint(path, device, strict_env=True):
    """Returns (model, meta). Accepts legacy raw state_dict files too (treated as env v1)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if not (isinstance(ckpt, dict) and "model" in ckpt):
        ckpt = {"model": ckpt, "env_version": 1}
    ver = ckpt.get("env_version", 1)
    if strict_env and ver != ENV_VERSION:
        raise RuntimeError(
            f"{path} was trained against SOC env v{ver}, but this code is env v{ENV_VERSION} "
            f"(the corner-twist convention was fixed). Retrain: the old weights encode a "
            f"different (non-physical) puzzle.")
    model = DeepCubeSOCNet(**ckpt.get("net_config", {})).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k not in ("model", "target_model")}
    return model, meta
