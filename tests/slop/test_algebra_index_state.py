import operator

import pytest

from hippynn.graphs import IdxType
from hippynn.graphs.nodes.base import InputNode


@pytest.mark.parametrize("operation", [operator.add, operator.sub, operator.mul, operator.truediv, operator.pow])
@pytest.mark.parametrize("index_state", [IdxType.Systems, IdxType.Atoms, IdxType.Pairs, IdxType.Unlabeled])
def test_number_keeps_index_state(operation, index_state):
    node = InputNode(db_name="x", index_state=index_state)
    assert operation(node, 2).index_state == index_state
    assert operation(2, node).index_state == index_state
