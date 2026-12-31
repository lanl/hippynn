import pytest

from hippynn.graphs.nodes import loss


def test_regularization_value(neural_network_node):
    params = list(neural_network_node.torch_module.regularization_params())

    # The nodes for the loss refer to nodes in the model, which compute the value.
    l1 = loss.l1reg(neural_network_node).origin_node.torch_module()
    l2 = loss.l2reg(neural_network_node).origin_node.torch_module()
    assert l1.item() == pytest.approx(sum(x.abs().sum().item() for x in params))
    assert l2.item() == pytest.approx(sum((x**2).sum().item() for x in params))
