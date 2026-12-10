# deepcube/adi_train.py
"""
Autodidactic Iteration (ADI) for the SOC-Cube (G x Z_4), fully vectorised.

Per iteration
  1. NumPy: `num_walks` random scrambles of length `k` from the solved state (non-repeating
     faces) -> B = num_walks*k parent states, each with its scramble depth D(x) in 1..k.
     All 18 children of every parent are produced in one fancy-indexing call.
  2. Only the compact (B*18, 21) active-index arrays go to the GPU; the 484-d one-hot
     encoding is built there with scatter_.
  3. Target net (Polyak-averaged, tau) scores the children:
        q(s,a) = -1                      if child is the solved state
               = -1 + v_target(child)    otherwise            (clamped to [-22, -1])
        y_v = max_a q,  y_pi = argmax_a q                     (y_v = 0 if s itself is solved)
  4. Online net: Huber loss on v, cross-entropy on pi, both weighted 1/D(x).
"""
import copy
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from deepcube.soc_env import (CORNER_PERM, CORNER_TWIST, EDGE_PERM, EDGE_FLIP, CENTER_DELTA,
                              STATE_DIM, INVERSE_MOVE, expand_children, is_solved_batch, slot_indices)
from deepcube.model import DeepCubeSOCNet, indices_to_onehot, save_checkpoint, load_checkpoint, restore_training_state

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

V_MIN, V_MAX = -22.0, -1.0           # clamp range for value targets
NUM_ACTIONS = 18


def _structured_move_sequences(n, k, rng, repeat_prob=0.3):
    """
    (n, k) move sequences made of random commutator blocks  X Y X' Y'  (X, Y on different axes),
    each block repeated from the previous one with prob `repeat_prob` (-> [X,Y]^2 double
    commutators etc.).  Prefix states of such words are "sparse" (few pieces displaced) yet far
    from solved -- a region plain random walks almost never visit at large depth.
    Only the *start-state distribution* is shaped; targets still come from the ADI backup.
    """
    nb = -(-k // 4)
    X = rng.integers(0, 18, size=(n, nb))
    y_axis = (X // 6 + 1 + rng.integers(0, 2, size=(n, nb))) % 3          # axis of face f is f // 2 = move // 6
    Y = (y_axis * 2 + rng.integers(0, 2, size=(n, nb))) * 3 + rng.integers(0, 3, size=(n, nb))
    for b in range(1, nb):
        rep = rng.random(n) < repeat_prob
        X[:, b] = np.where(rep, X[:, b - 1], X[:, b])
        Y[:, b] = np.where(rep, Y[:, b - 1], Y[:, b])
    blocks = np.stack([X, Y, INVERSE_MOVE[X], INVERSE_MOVE[Y]], axis=2)    # (n, nb, 4)
    return blocks.reshape(n, nb * 4)[:, :k]


def generate_adi_trajectories_vec(num_walks=256, max_k=12, rng=None, device=None, structured_frac=0.0):
    """
    Returns
      states_t        (B, 484)      parents, B = num_walks * max_k  (depth-major order)
      children_t      (B, 18, 484)  all 18 children of every parent
      dists_t         (B, 1)        scramble depth D(x) in [1, max_k]
      solved_t        (B, 18) bool  child is the solved state
      parent_solved_t (B,)    bool  parent itself is the solved state (walk returned home)
    """
    device = device or DEVICE
    rng = rng or np.random.default_rng()

    corners = np.tile(np.arange(8, dtype=np.int64), (num_walks, 1))
    c_twist = np.zeros((num_walks, 8), dtype=np.int64)
    edges = np.tile(np.arange(12, dtype=np.int64), (num_walks, 1))
    e_flip = np.zeros((num_walks, 12), dtype=np.int64)
    u_center = np.zeros(num_walks, dtype=np.int64)
    last_face = np.full(num_walks, -1, dtype=np.int64)

    n_struct = int(round(structured_frac * num_walks))
    struct_seq = _structured_move_sequences(n_struct, max_k, rng) if n_struct > 0 else None

    hist = [[], [], [], [], []]
    for step in range(max_k):
        # a face different from the previous one, without rejection loops
        offset = rng.integers(0, 5, size=num_walks)
        faces = np.where(last_face < 0, rng.integers(0, 6, size=num_walks),
                         (last_face + 1 + offset) % 6)
        moves = faces * 3 + rng.integers(0, 3, size=num_walks)
        if n_struct > 0:                                   # first n_struct walks follow commutator words
            moves[:n_struct] = struct_seq[:, step]
        last_face = moves // 3

        mcp = CORNER_PERM[moves]
        mep = EDGE_PERM[moves]
        corners = np.take_along_axis(corners, mcp, axis=1)
        c_twist = (np.take_along_axis(c_twist, mcp, axis=1) + CORNER_TWIST[moves]) % 3
        edges = np.take_along_axis(edges, mep, axis=1)
        e_flip = (np.take_along_axis(e_flip, mep, axis=1) + EDGE_FLIP[moves]) % 2
        u_center = (u_center + CENTER_DELTA[moves]) % 4

        for h, a in zip(hist, (corners, c_twist, edges, e_flip, u_center)):
            h.append(a)

    B_c, B_ct, B_e, B_ef, B_uc = (np.concatenate(h, axis=0) for h in hist)
    B = B_c.shape[0]
    dists = np.repeat(np.arange(1, max_k + 1, dtype=np.float32), num_walks)

    parent_solved = is_solved_batch(B_c, B_ct, B_e, B_ef, B_uc)

    # (B, 18, ...) children for all parents at once
    c, ct, e, ef, uc = expand_children(B_c, B_ct, B_e, B_ef, B_uc)
    child_solved = is_solved_batch(c, ct, e, ef, uc)                      # (B, 18)

    parent_idx = slot_indices(B_c, B_ct, B_e, B_ef, B_uc)                 # (B, 21)
    child_idx = slot_indices(c.reshape(B * 18, 8), ct.reshape(B * 18, 8),
                             e.reshape(B * 18, 12), ef.reshape(B * 18, 12),
                             uc.reshape(B * 18)).reshape(B, 18, 21)

    states_t = indices_to_onehot(torch.from_numpy(parent_idx).to(device))
    children_t = indices_to_onehot(torch.from_numpy(child_idx).to(device))
    dists_t = torch.from_numpy(dists).unsqueeze(1).to(device)
    solved_t = torch.from_numpy(child_solved).to(device)
    parent_solved_t = torch.from_numpy(parent_solved).to(device)
    return states_t, children_t, dists_t, solved_t, parent_solved_t


@torch.no_grad()
def _value_only(net, x, chunk=32768):
    """Forward in chunks to cap peak GPU memory on large child batches."""
    outs = []
    for i in range(0, x.shape[0], chunk):
        outs.append(net(x[i:i + chunk])[0])
    return torch.cat(outs, dim=0)


def curriculum_k(it, iterations, start_k, max_k, ramp_frac=0.7):
    """Linear ramp start_k -> max_k over the first `ramp_frac` of training, then hold max_k."""
    ramp = max(1, int(ramp_frac * iterations))
    steps = max_k - start_k + 1
    return int(min(max_k, start_k + ((it - 1) * steps) // ramp))


def compute_targets(target_model, children, solved, parent_solved):
    """Bellman targets from the (frozen) target network."""
    B = children.shape[0]
    v_child = _value_only(target_model, children.reshape(B * NUM_ACTIONS, -1)).reshape(B, NUM_ACTIONS)
    q = torch.where(solved, torch.full_like(v_child, -1.0), -1.0 + v_child)
    q = q.clamp(V_MIN, V_MAX)
    y_v, y_a = q.max(dim=1)
    y_v = torch.where(parent_solved, torch.zeros_like(y_v), y_v)          # v(solved) = 0
    return y_v, y_a


def train(iterations=3000, num_walks=256, max_k=14, lr=2e-4, tau=0.05,
          save_path="deepcube_soc_checkpoint.pt", resume=True,
          start_k=2, ramp_frac=0.7, grad_clip=10.0, policy_coef=1.0,
          log_every=50, save_every=250, seed=None, net_kwargs=None, device=None,
          tf32=True, structured_frac=0.0, stop_after=None):
    device = torch.device(device) if device is not None else DEVICE
    if seed is not None:
        torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if tf32 and device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    model = DeepCubeSOCNet(**(net_kwargs or {})).to(device)      # pessimistic value init inside
    meta = {}
    first_it = 1
    if resume and os.path.exists(save_path):
        print(f"Resuming from existing checkpoint: {save_path}")
        model, meta = load_checkpoint(save_path, device)          # raises on stale env version
        start_k = int(meta.get("k", 10))
        first_it = int(meta.get("iteration", 0)) + 1
        print(f"  -> checkpoint iteration {first_it - 1}, saved curriculum K={start_k} (schedule restored below when available)")
    model.train()

    target_model = copy.deepcopy(model).to(device)
    target_model.eval()
    for p in target_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    if resume and meta:
        restore_training_state(meta, target_model, optimizer, rng)
    schedule = meta.get("training_schedule", {})
    offset = 0
    if schedule and schedule["completed"] < schedule["iterations"]:
        offset = schedule["completed"]
        iterations, start_k, max_k, ramp_frac = (schedule[x] for x in
                                                ("iterations", "start_k", "max_k", "ramp_frac"))
        for key, value in schedule.get("settings", {}).items():
            current = {"num_walks": num_walks, "tau": tau, "grad_clip": grad_clip,
                       "policy_coef": policy_coef, "structured_frac": structured_frac, "tf32": tf32}[key]
            if current != value:
                raise ValueError("Resume setting changed: " + key)
    huber = nn.SmoothL1Loss(reduction="none")

    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Training on: {device} ({gpu})")
    print(f"Vectorized walks/iter: {num_walks} | max K: {max_k} | tau: {tau} | lr: {lr} | "
          f"structured walks: {structured_frac:.0%}")

    t0 = time.perf_counter()
    k = start_k
    it = first_it - 1
    run_it = 0
    completed = offset
    def checkpoint():
        save_checkpoint(save_path, model, target_model, optimizer=optimizer, rng=rng,
                        k=k, iteration=it, max_k=max_k,
                        training_schedule={"iterations": iterations, "completed": completed,
                            "start_k": start_k, "max_k": max_k, "ramp_frac": ramp_frac,
                            "settings": {"num_walks": num_walks, "tau": tau, "grad_clip": grad_clip,
                                "policy_coef": policy_coef, "structured_frac": structured_frac, "tf32": tf32}})
    try:
        for run_it in range(1, iterations - offset + 1):
            it = first_it - 1 + run_it
            k = curriculum_k(offset + run_it, iterations, start_k, max_k, ramp_frac)

            states, children, dists, solved, parent_solved = generate_adi_trajectories_vec(
                num_walks, k, rng=rng, device=device, structured_frac=structured_frac)

            y_v, y_a = compute_targets(target_model, children, solved, parent_solved)

            v_pred, logits = model(states)
            v_pred = v_pred.squeeze(1)
            w = 1.0 / dists.squeeze(1)
            v_loss = (w * huber(v_pred, y_v)).sum() / w.sum()
            pol_w = w * (~parent_solved).float()
            p_loss = (pol_w * F.cross_entropy(logits, y_a, reduction="none")).sum() / pol_w.sum().clamp_min(1e-8)
            loss = v_loss + policy_coef * p_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            with torch.no_grad():                                   # soft Polyak target update
                for tp, p in zip(target_model.parameters(), model.parameters()):
                    tp.lerp_(p, tau)

            if run_it % log_every == 0 or run_it == 1:
                with torch.no_grad():
                    d = dists.squeeze(1)
                    def mv(depth):
                        m = d == depth
                        return float(v_pred[m].mean()) if m.any() else float("nan")
                    acc = float((logits.argmax(1) == y_a)[~parent_solved].float().mean())
                    el = time.perf_counter() - t0
                    print(f"it {it:6d} | K {k:2d} | Lv {float(v_loss):7.4f} | Lpi {float(p_loss):6.4f} | "
                          f"pi-acc {acc:5.1%} | v@d1 {mv(1):6.2f} v@d{max(2, k // 2)} {mv(max(2, k // 2)):6.2f} "
                          f"v@d{k} {mv(k):6.2f} | v[min,max] [{float(v_pred.min()):6.2f},{float(v_pred.max()):6.2f}] | "
                          f"{run_it / el:5.2f} it/s")
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite loss -- training diverged")

            completed = offset + run_it
            if save_every and run_it % save_every == 0:
                checkpoint()
            if stop_after is not None and run_it >= stop_after:
                break
    except KeyboardInterrupt:
        print("Interrupted; preserving the last complete checkpoint. Partial iteration not saved.")
        return model.eval()
    else:
        if run_it > 0:
            checkpoint()
            print(f"Saved checkpoint -> {save_path} (iteration {it}, K={k})")

    model.eval()
    return model


if __name__ == "__main__":
    train()
