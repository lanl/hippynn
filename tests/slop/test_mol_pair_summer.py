import pytest
import torch

from hippynn.layers.pairs import MolPairSummer


@pytest.mark.parametrize("n_pairs", [0, 1, 3])
@pytest.mark.parametrize("feature_shape", [(), (1,), (3,)])
def test_sum_over_pairs(n_pairs, feature_shape):
    features = torch.ones(n_pairs, *feature_shape)
    system_index = torch.tensor([0, 1, 1])
    pair_first = torch.full((n_pairs,), 2)
    result = MolPairSummer()(features, system_index, 2, pair_first)

    expected = torch.zeros(2, *feature_shape)
    expected[1] = n_pairs
    torch.testing.assert_close(result, expected)
