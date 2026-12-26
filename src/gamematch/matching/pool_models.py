# SPDX-License-Identifier: Apache-2.0
"""Learned pool-assignment components. Install the neural extra for these models."""

import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F


class MonotoneWaitPredictor(nn.Module):
    """Predict success by ordered timeouts from a past player/queue sequence.

    A Transformer encodes interaction history in chronological order. Positive
    context-dependent logit increments guarantee nondecreasing success. This
    is an independently specified adaptation of PTOM's disclosed monotonicity.
    """

    def __init__(self, feature_dim, history_length, wait_options, width=16):
        super().__init__()
        if min(feature_dim, history_length, wait_options) < 1 or width < 2 or width % 2:
            raise ValueError("invalid history, features, options or attention width")
        self.input = nn.Linear(feature_dim, width)
        self.position = nn.Embedding(history_length, width)
        self.encoder = nn.TransformerEncoderLayer(width, 2, 2*width, dropout=0., batch_first=True)
        self.output = nn.Linear(width, wait_options)

    def forward(self, history):
        """Map a batch of history sequences (batch, steps, features) to ordered outputs via
        nonnegative cumulative increments."""
        if history.ndim != 3 or not 1 <= history.size(1) <= self.position.num_embeddings:
            raise ValueError("invalid history length")
        time = torch.arange(history.size(1), device=history.device)
        state = self.encoder(self.input(history) + self.position(time))[:, -1]
        raw = self.output(state)
        return torch.cat((raw[:, :1], F.softplus(raw[:, 1:])), -1).cumsum(-1)


class TeamComparison(nn.Module):
    """OptMatch-Net team2vec and relative-score heads for caller-supplied views.

    Each view contains (batch, 2, team_size, features) player embeddings. Relative
    score targets are (score_left - score_right) / (score_left + score_right).
    """

    def __init__(self, view_dims, width=16):
        super().__init__()
        if not view_dims or any(d < 1 for d in view_dims) or width < 2 or width % 2:
            raise ValueError("positive view dimensions and even attention width required")
        self.input = nn.ModuleList(nn.Linear(d, width) for d in view_dims)
        self.attn = nn.ModuleList(nn.MultiheadAttention(width, 2, batch_first=True)
                                  for _ in view_dims)
        self.team = nn.ModuleList(nn.Sequential(nn.Linear(width, width), nn.ReLU())
                                  for _ in view_dims)
        self.compare = nn.ModuleList(nn.Linear(width, 1, bias=False) for _ in view_dims)
        self.weight = nn.Parameter(torch.full((len(view_dims),), 1 / len(view_dims)))

    def forward(self, views):
        """Return one signed comparison per batch row from configured views shaped (batch, 2,
        players, features)."""
        if len(views) != len(self.input):
            raise ValueError("expected one tensor per configured view")
        estimates = []
        for x, project, attn, team, compare in zip(
                views, self.input, self.attn, self.team, self.compare):
            if x.ndim != 4 or x.size(1) != 2 or not x.size(2):
                raise ValueError("expected two nonempty equal-size teams")
            z = project(x.flatten(0, 1))
            values = attn(z, z, z, need_weights=False)[0].mean(1)
            a, b = team(values).reshape(x.size(0), 2, -1).unbind(1)
            estimates.append(compare(a - b).squeeze(-1).tanh())
        return torch.stack(estimates, -1) @ self.weight


class AssignmentGraph(nn.Module):
    """MGMatch-style probability predictor for capacity and eligibility constraints.

    Assignment variables communicate through their player and team constraint
    nodes. Each team also pools eligible player embeddings with a learned query.
    Additional constraints can be enforced when projecting the neural scores.
    """

    def __init__(self, feature_dim, team_count, width=24):
        super().__init__()
        self.players = nn.Linear(feature_dim, width)
        self.teams = nn.Embedding(team_count, width)
        self.project = nn.Linear(2 * width + 1, width)
        self.message = nn.Sequential(nn.Linear(3 * width, width), nn.ReLU())
        self.readout = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, players, allowed):
        # Inputs (batch, player, feature), (batch, player, team).
        """Score player/team edges from player features and a boolean eligibility tensor
        (batch, players, teams). Returns one score per edge."""
        b, n, _ = players.shape
        d = self.teams.num_embeddings
        if allowed.shape != (b, n, d) or allowed.dtype != torch.bool:
            raise ValueError("expected a boolean player-team eligibility matrix")
        z = self.players(players)
        team_ids = self.teams.weight.expand(b, n, d, -1)
        player_z = z.unsqueeze(2).expand(-1, -1, d, -1)
        edges = allowed.unsqueeze(-1)
        var = self.project(torch.cat((player_z, team_ids, edges.to(z.dtype)), -1)).relu()
        active = var * edges
        by_player = active.sum(2, keepdim=True) / edges.sum(2, keepdim=True).clamp_min(1)
        by_team = active.sum(1, keepdim=True) / edges.sum(1, keepdim=True).clamp_min(1)
        msg = self.message(torch.cat((var, by_player.expand_as(var), by_team.expand_as(var)), -1))
        scores = (player_z * team_ids).sum(-1) / z.shape[-1]**.5
        weights = scores.masked_fill(~allowed, -torch.inf).softmax(1).nan_to_num()
        context = (weights.unsqueeze(-1) * player_z).sum(1, keepdim=True)
        return self.readout(torch.cat((msg, context.expand_as(var)), -1)).squeeze(-1)


class PoolPolicy(nn.Module):
    """Autoregressive pool policy returning a permutation of players without replacement.

    A slot-specific query attends to the remaining pool and previously chosen
    players. Graph mode adds pairwise masked attention and a nearest-key shortlist
    as in EnMatch. Replay accepts stored orders for likelihood-ratio updates.
    """

    def __init__(self, feature_dim, team_size, width=24, *, graph=False, neighbors=4):
        super().__init__()
        if team_size < 1 or width < 2 or width % 2 or neighbors < 1:
            raise ValueError("invalid team size, attention width or shortlist length")
        self.embed = nn.Linear(feature_dim, width)
        self.graph = nn.MultiheadAttention(width, 2, batch_first=True) if graph else None
        self.slot = nn.Embedding(2 * team_size, width)
        self.query = nn.Linear(3 * width, width)
        self.memory = nn.GRUCell(width, width)
        self.neighbors = neighbors
        self.team_size = team_size

    def forward(self, pool, *, order=None, greedy=False, graph_mask=None):
        """Roll out or replay a player permutation. Return the selected indices and their
        per-step log probabilities, both shaped (batch, pool size)."""
        b, n, _ = pool.shape
        if not n or n % (2 * self.team_size):
            raise ValueError("pool must contain a whole number of matches")
        if order is not None and (order.shape != (b, n)
                                  or not (order.sort(1).values == torch.arange(n, device=pool.device)).all()):
            raise ValueError("stored actions must permute the pool")
        keys = self.embed(pool).tanh()
        if self.graph is not None:
            if graph_mask is not None:
                if graph_mask.shape != (b, n, n) or not graph_mask.any(-1).all():
                    raise ValueError("each graph node needs at least one visible neighbor")
                mask = (~graph_mask).repeat_interleave(self.graph.num_heads, 0)
            else:
                mask = None
            keys = keys + self.graph(keys, keys, keys, attn_mask=mask, need_weights=False)[0]
        used = torch.zeros(b, n, dtype=torch.bool, device=pool.device)
        memory = keys.new_zeros((b, keys.shape[-1]))
        ids = torch.arange(b, device=pool.device)
        actions, logp = [], []
        for step in range(n):
            remaining = keys.masked_fill(used.unsqueeze(-1), 0).sum(1) / (n - step)
            slot = self.slot.weight[step % (2 * self.team_size)].expand(b, -1)
            query = self.query(torch.cat((remaining, memory, slot), 1)).tanh()
            if self.graph is None:
                logits = (keys * query.unsqueeze(1)).sum(-1) / keys.size(-1)**.5
            else:
                logits = -(keys - query.unsqueeze(1)).square().mean(-1)
            logits = logits.masked_fill(used, -torch.inf)
            if self.graph is not None:
                # Soft support outside the shortlist during training permits replay
                # even when a PPO update changes the nearest-neighbor ordering.
                top = logits.topk(min(self.neighbors, n-step)).indices
                keep = torch.zeros_like(used).scatter(1, top, True)
                logits = logits.masked_fill(~keep, -torch.inf) if greedy else logits - (~keep) * 8.
            dist = Categorical(logits=logits)
            action = (dist.probs.argmax(-1) if greedy else dist.sample()) if order is None else order[:, step]
            actions.append(action)
            logp.append(dist.log_prob(action))
            used = used.scatter(1, action[:, None], True)
            memory = self.memory(keys[ids, action], memory)
        return torch.stack(actions, 1), torch.stack(logp, 1)
