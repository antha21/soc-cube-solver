"""Lazy checkpoint loading: exact-only calls do not import Torch or load weights."""
import numpy as np


class TorchGuide:
    def __init__(self, checkpoint, device="cpu", microbatch=1024):
        if microbatch < 1:
            raise ValueError("microbatch must be positive")
        self.checkpoint = checkpoint
        self.device = device
        self.microbatch = microbatch
        self.model = None
        self.meta = None
        self.calls = 0
        self.states = 0

    def __call__(self, states):
        import torch
        from deepcube.model import load_checkpoint, indices_to_onehot
        from deepcube.soc_env import slot_indices
        if self.model is None:
            self.model, self.meta = load_checkpoint(self.checkpoint, self.device, strict_env=True)
        values, priors = [], []
        with torch.inference_mode():
            for i in range(0, len(states), self.microbatch):
                s = states[i:i+self.microbatch]
                idx = slot_indices(s[:, :8], s[:, 8:16], s[:, 16:28], s[:, 28:40], s[:, 40])
                active = torch.from_numpy(idx).to(self.device)
                v, logits = self.model(indices_to_onehot(active))
                values.append(v[:, 0].cpu().numpy())
                priors.append(torch.softmax(logits, dim=1).cpu().numpy())
                self.calls += 1
                self.states += len(s)
        return np.concatenate(values), np.concatenate(priors)
