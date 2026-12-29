import torch

from hippynn.graphs import GraphModule, Predictor, make_ensemble
from hippynn.graphs.nodes import inputs, networks, physics, targets


def make_model():
    species = inputs.SpeciesNode(db_name="Z")
    positions = inputs.PositionsNode(db_name="R")
    params = dict(
        possible_species=[0, 1, 8],
        n_features=4,
        n_sensitivities=4,
        dist_soft_min=0.8,
        dist_soft_max=2.0,
        dist_hard_max=3.0,
        n_atom_layers=1,
        n_interaction_layers=1,
    )
    network = networks.Hipnn("hipnn", (species, positions), module_kwargs=params)
    energy = targets.HEnergyNode("energy", network)
    energy.main_output.db_name = "E"
    force = physics.GradientNode("force", (energy, positions), sign=-1)
    force.db_name = "F"
    return GraphModule([species, positions], [energy.main_output, force])


def test_members_keep_their_order():
    """Column i of every output of the ensemble is the prediction of model i."""
    models = [make_model() for _ in range(6)]
    batch = dict(Z=torch.tensor([[8, 1, 1]]), R=torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.1, 0.0]]]))
    expected = [Predictor.from_graph(m)(**batch) for m in models]
    ensemble, _ = make_ensemble(models, quiet=True)
    result = Predictor.from_graph(ensemble)(**batch)
    for name in "E", "F":
        torch.testing.assert_close(result[f"{name}_all"], torch.stack([e[name] for e in expected], dim=1))
