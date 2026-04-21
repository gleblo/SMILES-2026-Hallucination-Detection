"""
aggregation.py — Token aggregation strategy and feature extraction
               (student-implemented).

Converts per-token, per-layer hidden states from the extraction loop in
``solution.py`` into flat feature vectors for the probe classifier.

Two stages can be customised independently:

  1. ``aggregate`` — select layers and token positions, pool into a vector.
  2. ``extract_geometric_features`` — optional hand-crafted features
     (enabled by setting ``USE_GEOMETRIC = True`` in ``solution.py``).

Both stages are combined by ``aggregation_and_feature_extraction``, the
single entry point called from the notebook.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def aggregate(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Convert per-token hidden states into a single feature vector.

    Args:
        hidden_states:  Tensor of shape ``(n_layers, seq_len, hidden_dim)``.
                        Layer index 0 is the token embedding; index -1 is the
                        final transformer layer.
        attention_mask: 1-D tensor of shape ``(seq_len,)`` with 1 for real
                        tokens and 0 for padding.

    Returns:
        A 1-D feature tensor of shape ``(hidden_dim,)`` or
        ``(k * hidden_dim,)`` if multiple layers are concatenated.

    Student task:
        Replace or extend the skeleton below with alternative layer selection,
        token pooling (mean, max, weighted), or multi-layer fusion strategies.
    """
    valid_len = int(attention_mask.sum().item())
    valid_hidden = hidden_states[:, :valid_len, :]
    tail_len = max(4, valid_len // 4)
    tail_hidden = valid_hidden[:, -tail_len:, :]

    selected_layers = (-1, -2, -4)
    features: list[torch.Tensor] = []

    for layer_idx in selected_layers:
        layer_hidden = valid_hidden[layer_idx]
        tail_layer_hidden = tail_hidden[layer_idx]
        last_token = layer_hidden[-1]
        tail_mean = tail_layer_hidden.mean(dim=0)
        features.extend([last_token, tail_mean])

    final_layer = valid_hidden[-1]
    final_tail = tail_hidden[-1]
    full_mean = final_layer.mean(dim=0)
    tail_std = final_tail.std(dim=0, correction=0)
    tail_gap = final_tail[-1] - tail_mean
    features.extend([full_mean, tail_std, tail_gap])

    return torch.cat(features, dim=0)


def extract_geometric_features(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Extract hand-crafted geometric / statistical features from hidden states.

    Called only when ``USE_GEOMETRIC = True`` in ``solution.ipynb``.  The
    returned tensor is concatenated with the output of ``aggregate``.

    Args:
        hidden_states:  Tensor of shape ``(n_layers, seq_len, hidden_dim)``.
        attention_mask: 1-D tensor of shape ``(seq_len,)`` with 1 for real
                        tokens and 0 for padding.

    Returns:
        A 1-D float tensor of shape ``(n_geometric_features,)``.  The length
        must be the same for every sample.

    Student task:
        Replace the stub below.  Possible features: layer-wise activation
        norms, inter-layer cosine similarity (representation drift), or
        sequence length.
    """
    valid_len = int(attention_mask.sum().item())
    valid_hidden = hidden_states[:, :valid_len, :]
    tail_len = max(4, valid_len // 4)
    tail_hidden = valid_hidden[:, -tail_len:, :]

    final_layer = valid_hidden[-1]
    penultimate_layer = valid_hidden[-2]
    deeper_layer = valid_hidden[-4]

    final_tail = tail_hidden[-1]
    penultimate_tail = tail_hidden[-2]
    deeper_tail = tail_hidden[-4]

    final_last = final_layer[-1]
    penultimate_last = penultimate_layer[-1]
    deeper_last = deeper_layer[-1]
    final_tail_mean = final_tail.mean(dim=0)

    token_norms = final_layer.norm(dim=1)
    tail_norms = final_tail.norm(dim=1)

    features = torch.tensor(
        [
            float(valid_len),
            float(tail_len),
            float(token_norms.mean().item()),
            float(token_norms.std(correction=0).item()),
            float(tail_norms.mean().item()),
            float(tail_norms.std(correction=0).item()),
            float(F.cosine_similarity(final_last, final_tail_mean, dim=0).item()),
            float(F.cosine_similarity(final_last, penultimate_last, dim=0).item()),
            float(F.cosine_similarity(final_last, deeper_last, dim=0).item()),
            float(F.cosine_similarity(final_tail.mean(dim=0), penultimate_tail.mean(dim=0), dim=0).item()),
            float(F.cosine_similarity(final_tail.mean(dim=0), deeper_tail.mean(dim=0), dim=0).item()),
            float((final_last - penultimate_last).norm().item()),
            float((final_last - deeper_last).norm().item()),
            float((final_tail.mean(dim=0) - deeper_tail.mean(dim=0)).norm().item()),
        ],
        dtype=hidden_states.dtype,
    )

    return features


def aggregation_and_feature_extraction(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    use_geometric: bool = False,
) -> torch.Tensor:
    """Aggregate hidden states and optionally append geometric features.

    Main entry point called from ``solution.ipynb`` for each sample.
    Concatenates the output of ``aggregate`` with that of
    ``extract_geometric_features`` when ``use_geometric=True``.

    Args:
        hidden_states:  Tensor of shape ``(n_layers, seq_len, hidden_dim)``
                        for a single sample.
        attention_mask: 1-D tensor of shape ``(seq_len,)`` with 1 for real
                        tokens and 0 for padding.
        use_geometric:  Whether to append geometric features.  Controlled by
                        the ``USE_GEOMETRIC`` flag in ``solution.ipynb``.

    Returns:
        A 1-D float tensor of shape ``(feature_dim,)`` where
        ``feature_dim = hidden_dim`` (or larger for multi-layer or geometric
        concatenations).
    """
    agg_features = aggregate(hidden_states, attention_mask)  # (feature_dim,)

    if use_geometric:
        geo_features = extract_geometric_features(hidden_states, attention_mask)
        return torch.cat([agg_features, geo_features], dim=0)

    return agg_features
