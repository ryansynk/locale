"""The isotropy penalty added to the training loss (TrainConfig.iso_weight)."""

import torch
from lae.training.training import isotropy_penalty


def test_isotropy_penalty_is_zero_only_for_an_isotropic_batch():
    g = torch.Generator().manual_seed(0)
    x = torch.nn.functional.normalize(torch.randn(20000, 8, generator=g), dim=1)
    assert isotropy_penalty(x).item() < 1e-2
    flat = x.clone()
    flat[:, 4:] = 0  # variance in half the directions
    flat = torch.nn.functional.normalize(flat, dim=1)
    assert isotropy_penalty(flat).item() > 0.5
    assert isotropy_penalty(flat).item() > isotropy_penalty(x).item()
