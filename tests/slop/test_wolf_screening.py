import math

import torch

from hippynn.layers.physics import WolfScreening


def test_wolf_screening():
    screening = WolfScreening(alpha=0.2)
    dists = torch.tensor([1.0, 3.0, 10.0])
    expected = [math.erfc(0.2 * r) - r / 10 * math.erfc(2.0) for r in dists.tolist()]
    assert torch.allclose(screening(dists, 10.0), torch.tensor(expected))
