"""Regression tests for Phase 2 rejected-resolution rollback via in-place engine rebuild."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from noethers_mandate.models import build_model
from noethers_mandate.training.checkpoints import RunCheckpointManager


def _make_wav_kan(basis_res: int) -> torch.nn.Module:
    torch.manual_seed(69)
    return build_model(
        arch="wav_kan",
        mode="symplectic",
        in_dim=4,
        config={"hidden_dims": [15, 15, 15], "num_wavelets": basis_res},
        mean=torch.zeros(4, dtype=torch.float64),
        scale=torch.ones(4, dtype=torch.float64),
    ).to(dtype=torch.float64)


def test_phase2_rollback_rebuilds_engine_and_restores_exact_weights(tmp_path: Path) -> None:
    """Loading a res=4 phase2_best.pt into an expanded res=6 WavKAN must rebuild cleanly."""
    mgr = RunCheckpointManager(tmp_path / "runs", "henon_heiles", "wav_kan", "symplectic", 69)

    # 1. Start at res=4 and save phase2_best.pt
    model = _make_wav_kan(basis_res=4)
    saved_params = {k: v.detach().clone() for k, v in model.state_dict().items()}
    mgr.save_best_checkpoint(
        filename="phase2_best.pt",
        model=model,
        phase=2,
        epoch=1,
        metrics={"val_mse": 2.903e-05},
    )

    # 2. Expand live model to res=6 (simulating a rejected Phase 2 jump)
    model.engine.expand_basis(6)
    assert model.engine.basis_resolution == 6

    # 3. Without rebuild_model_fn, shrinking still fails loudly
    with pytest.raises(ValueError, match="Cannot shrink"):
        mgr.load_best_checkpoint("phase2_best.pt", model, map_location="cpu")

    # 4. With rebuild_model_fn, rollback swaps model.engine in-place and restores exact weights
    payload = mgr.load_best_checkpoint(
        "phase2_best.pt",
        model,
        map_location="cpu",
        rebuild_model_fn=_make_wav_kan,
    )
    assert model.engine.basis_resolution == 4
    assert payload["basis_resolution"] == 4
    for key, expected in saved_params.items():
        assert torch.equal(model.state_dict()[key], expected), f"Mismatch in {key}"