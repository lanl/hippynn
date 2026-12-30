import pytest

import torch
import hippynn
from conftest import ignore_pin_memory_mps_warning, ignore_sensitivity_warning


def test_local_charge_energy_uses_quadratic_layers():
    from hippynn.layers.targets import LocalChargeEnergy

    torch.manual_seed(0)
    module = LocalChargeEnergy(feature_sizes=(3, 4))
    features = [torch.randn(5, 3), torch.randn(5, 4)]
    charges = torch.randn(5, 1)
    system_index = torch.tensor([0, 0, 1, 1, 1])

    before, _ = module(charges, features, system_index, 2)
    with torch.no_grad():
        for layer in module.layers_quad:
            layer.weight.mul_(2)
    after, _ = module(charges, features, system_index, 2)
    assert not torch.allclose(before, after)


@pytest.mark.parametrize("operation", ["add", "sub", "mul", "truediv", "pow"])
def test_node_algebra(operation):
    from hippynn.graphs.nodes.base import ValueNode
    from hippynn.graphs import GraphModule
    import operator

    func = getattr(operator, operation)
    a = 2
    b = 3
    out = func(a, b)

    a_val = ValueNode(2)
    b_val = ValueNode(3)
    out_val = func(a_val, b_val)

    graph = GraphModule([], [out_val])
    out_check = graph()[0]

    assert out == out_check, f"Values not equal! {out} {operation} {out_check}"
    return


@ignore_sensitivity_warning
def test_run_targets(example_all_target_nodes, example_box):
    from hippynn.graphs import GraphModule, find_relatives, inputs

    targets = example_all_target_nodes

    graph_inputs = find_relatives(targets, inputs.InputNode)

    graph = GraphModule(graph_inputs, targets)

    input_values = [example_box[node.db_name] for node in graph_inputs]

    output_values = graph(*input_values)

    return


def test_build_predictor(example_all_target_nodes):

    from hippynn.graphs import GraphModule, Predictor, find_relatives, inputs

    # some children of the targets may not yet have suitable IdxType labels.
    targets = [t.main_output for t in example_all_target_nodes]
    graph_inputs = find_relatives(targets, inputs.InputNode)
    graph = GraphModule(graph_inputs, targets)
    predictor = Predictor.from_graph(graph)


@ignore_sensitivity_warning
def test_run_predictor(example_all_target_nodes, example_box):
    from hippynn.graphs import GraphModule, Predictor, find_relatives, inputs

    # some children of the targets may not yet have suitable IdxType labels.
    targets = [t.main_output for t in example_all_target_nodes]
    graph_inputs = find_relatives(targets, inputs.InputNode)
    graph = GraphModule(graph_inputs, targets)
    predictor = Predictor.from_graph(graph)

    outputs = predictor(**example_box)


@ignore_sensitivity_warning
def test_atomization_conversion(example_box, neural_network_node, tmp_path):
    from hippynn.graphs import targets, base

    energy = targets.AtomizationEnergyNode("HEnergy", neural_network_node, db_name="T")

    hen_equivalent = energy.create_henergy_equivalent()

    input_nodes = energy.find_relatives(base.InputNode)
    model = hippynn.GraphModule(input_nodes, [energy.system_energy, hen_equivalent.system_energy])
    file = str(tmp_path / "model.pt")
    hippynn.savegraph(model, file)
    loaded = hippynn.loadgraph(file).to(torch.float64)

    args = [example_box[node.db_name] for node in input_nodes]
    
    # convert dtypes for better precision
    args = [a.to(torch.float64 if a.dtype.is_floating_point else a.dtype) for a in args]
    model = model.to(torch.float64)

    en_1, en_2 = model(*args)

    assert torch.allclose(en_1, en_2)

    # The new node gives the same energies after saving and loading.
    for loaded_energy in loaded(*args):
        assert torch.allclose(loaded_energy, en_1)

@ignore_sensitivity_warning
@ignore_pin_memory_mps_warning
def test_predictor_apply_to_database(example_all_target_nodes, example_database):
    from hippynn.graphs import Predictor

    targets = [t.main_output for t in example_all_target_nodes]
    from hippynn.graphs import find_relatives, inputs
    graph_inputs = find_relatives(targets, inputs.InputNode)
    from hippynn.graphs import GraphModule
    # In double precision, because with several threads the rounding is different each time.
    graph = GraphModule(graph_inputs, targets).double()
    predictor = Predictor.from_graph(graph)

    input_names = [node.db_name for node in graph_inputs]
    input_names = list(reversed(input_names))

    for name, array in example_database.arr_dict.items():
        if array.is_floating_point():
            example_database.arr_dict[name] = array.double()
    arrays = dict(example_database.arr_dict)  # Splitting moves the arrays out of the database.
    example_database.make_trainvalidtest_split(test_size=0.25, valid_size=0.25)
    results = predictor.apply_to_database(example_database)
    batched = predictor.apply_to_database(example_database, batch_size=3)

    # A database which only holds the indices of each split, and reads the arrays for each batch.
    class OnDemandDatabase(hippynn.databases.Database):
        def make_generator(self, split_name, evaluation_mode, batch_size=None, subsample=False):
            for idx in torch.split(self.splits[split_name]["indices"], batch_size):
                yield [arrays[k][idx] for k in self.var_list]

    on_demand = OnDemandDatabase(arrays, example_database.inputs, example_database.targets, seed=0)
    on_demand.splits = {name: {"indices": split["indices"]} for name, split in example_database.splits.items()}

    for name, split in example_database.splits.items():
        split_inputs = {input_name: split[input_name] for input_name in input_names}
        expected = predictor(**split_inputs), predictor(**split_inputs, batch_size=3)
        for outputs, expected_outputs in zip((results, batched), expected, strict=True):
            assert outputs[name].keys() == expected_outputs.keys()
            for key in expected_outputs:
                torch.testing.assert_close(outputs[name][key], expected_outputs[key], rtol=1e-4, atol=1e-4)

    # The batches of a stream are the same predictions, in the same order.
    streamed = list(predictor.db_split_iterator(example_database, "train", batch_size=3))
    assert len(streamed) > 1
    for target in targets:
        joined = torch.cat([outputs[target] for outputs in streamed])
        torch.testing.assert_close(joined, batched["train"][target], rtol=1e-4, atol=1e-4)

    for batch_size, expected in (None, results), (3, batched):
        generated = predictor.apply_to_database(on_demand, batch_size=batch_size)
        assert generated.keys() == expected.keys()
        for name in expected:
            assert generated[name].keys() == expected[name].keys()
            for key in expected[name]:
                torch.testing.assert_close(generated[name][key], expected[name][key], rtol=1e-4, atol=1e-4)
