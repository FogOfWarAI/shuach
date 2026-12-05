"""Train a small sequential policy against the released basketball win predictor."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from glomatch_search import environment


def episode(x, W, bias, strength, *, sample):
    batch, n, _ = x.shape
    ids = torch.arange(batch)
    slots = [0, 3, 1, 4, 2, 5]
    contributions = x @ W.T
    available = torch.ones((batch, n), dtype=torch.bool)
    actions = []
    log_probs = []
    rewards = []
    for turn in range(n):
        step = turn % 6
        if step == 0:
            current = torch.full((batch, 1), bias)
        now = contributions[:, :, slots[step]]
        # Estimate the unfinished team's logit contribution using the mean
        # among available profiles. The score for each action excludes itself.
        if step < 5:
            future = contributions[:, :, slots[step + 1 :]].sum(2)
            future = ((future * available).sum(1, keepdim=True) - future) / (n - turn - 1)
        else:
            future = 0.0
        margin = (current + now + future).abs()
        logits = (-strength[step] * margin).masked_fill(~available, -torch.inf)
        if sample:
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_probs.append(dist.log_prob(action))
        else:
            action = logits.argmax(dim=1)
        actions.append(action)
        current = current + now[ids, action, None]
        available = available.clone()
        available[ids, action] = False
        if step == 5:
            rewards.append(-abs(current.squeeze(1).sigmoid() - 0.5))
    return torch.stack(rewards, dim=1), actions, log_probs


def run(release):
    env = environment(release)
    torch.set_num_threads(2)
    torch.manual_seed(129)
    rng = np.random.default_rng(129)
    # Keep the simulator's released preprocessing and predictor unchanged.
    # Separate player identities used by the new policy during training and replay.
    profile = np.asarray(env.data)
    split = rng.permutation(len(profile))
    train, test = np.split(split, [800])
    W = env.model.fc.weight.detach().reshape(6, 19)
    bias = env.model.fc.bias.item()
    strength = torch.nn.Parameter(torch.zeros(6))
    opt = torch.optim.Adam([strength], lr=0.15)
    curve = []
    for _ in range(64):
        pool = np.array([rng.choice(train, 120, replace=False) for _ in range(16)])
        x = torch.tensor(profile[pool], dtype=torch.float32)
        rewards, _, logs = episode(x, W, bias, strength, sample=True)
        # Return-to-go carries later games' rewards into the selection of
        # earlier players. Use a leave-one-out baseline for independent pools.
        returns = rewards.flip(1).cumsum(1).flip(1)
        baseline = (returns.sum(0) - returns) / (len(returns) - 1)
        advantage = (returns - baseline).repeat_interleave(6, dim=1)
        loss = -(torch.stack(logs, dim=1) * advantage.detach()).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append(float(-rewards.mean()))
    env.data = profile[test]
    env.all_players = len(test)
    margins = {}
    max_error = 0.0
    for seed in range(100):
        for name in ("uniform_random", "learned_stochastic", "learned_greedy"):
            np.random.seed(seed)
            torch.manual_seed(129000 + seed)
            env.reset()
            if name == "uniform_random":
                actions = np.random.permutation(120)
                expected = None
            else:
                x = torch.tensor(env.x[None], dtype=torch.float32)
                with torch.no_grad():
                    reward, chosen, _ = episode(
                        x, W, bias, strength, sample=name == "learned_stochastic"
                    )
                actions = [int(a.item()) for a in chosen]
                expected = -reward.numpy().ravel()
            assert sorted(actions) == list(range(120))
            actual = []
            for i, a in enumerate(actions):
                _, reward, done, _ = env.step(a)
                if i % 6 == 5:
                    actual.append(-float(reward))
            assert done
            if expected is not None:
                max_error = max(max_error, float(np.max(abs(expected - actual))))
            margins.setdefault(name, []).append(np.mean(actual))
    assert max_error < 1e-5
    return dict(
        seed=129,
        train_profiles=len(train),
        heldout_profiles=len(test),
        train_pools=64 * 16,
        games_per_test_arm=2000,
        reward="published LR absolute predicted probability margin",
        coefficients_by_pick=strength.detach().tolist(),
        max_replay_error=max_error,
        training_mean_margin_by_update=curve,
        mean_test_margin={k: float(np.mean(v)) for k, v in margins.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a.release.resolve()), indent=2) + "\n", encoding="utf8")
