import torch

from hippynn.graphs import GraphModule, Predictor, inputs
from hippynn.graphs.nodes.indexers import acquire_encoding_padding
from hippynn.graphs.nodes.pairs import MinDistNode, OpenPairIndexer
from hippynn.layers.pairs.analysis import min_dist_info


def test_predict_min_dist_atom():
    species = inputs.SpeciesNode(db_name="species")
    positions = inputs.PositionsNode(db_name="coordinates")
    encoder, padding = acquire_encoding_padding(species, species_set=[0, 1])
    pairfinder = OpenPairIndexer("pairs", (positions, encoder, padding), dist_hard_max=10.0)
    min_dist_atom = MinDistNode("min_dist", pairfinder).min_dist_atom

    coordinates = torch.zeros(2, 3, 3)
    coordinates[0, :, 0] = torch.tensor([0.0, 1.0, 3.0])
    coordinates[1, :, 0] = torch.tensor([0.0, 4.0, 0.0])
    predictor = Predictor([species, positions], [min_dist_atom])
    outputs = predictor(species=torch.tensor([[1, 1, 1], [1, 1, 0]]), coordinates=coordinates)
    torch.testing.assert_close(outputs[min_dist_atom.name], torch.tensor([[1.0, 1.0, 2.0], [4.0, 4.0, 0.0]]))


def test_min_dist_gradient():
    species = inputs.SpeciesNode(db_name="species")
    positions = inputs.PositionsNode(db_name="coordinates")
    encoder, padding = acquire_encoding_padding(species, species_set=[0, 1])
    pairfinder = OpenPairIndexer("pairs", (positions, encoder, padding), dist_hard_max=10.0)
    min_dist = MinDistNode("min_dist", pairfinder)
    model = GraphModule([species, positions], [min_dist.min_dist_mol, min_dist.min_dist_atom])

    coordinates = torch.zeros(2, 3, 3)
    coordinates[0, :, 0] = torch.tensor([0.0, 1.0, 3.0])
    coordinates[1, :, 0] = torch.tensor([0.0, 4.0, 0.0])
    coordinates.requires_grad_()
    min_dist_mol, min_dist_atom = model(torch.tensor([[1, 1, 1], [1, 1, 0]]), coordinates)

    (mol_grad,) = torch.autograd.grad(min_dist_mol.sum(), coordinates, retain_graph=True)
    torch.testing.assert_close(mol_grad[..., 0], torch.tensor([[-1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]]))
    (atom_grad,) = torch.autograd.grad(min_dist_atom.sum(), coordinates)
    torch.testing.assert_close(atom_grad[..., 0], torch.tensor([[-2.0, 1.0, 1.0], [-2.0, 2.0, 0.0]]))


def test_shapes_without_pairs():
    n_atoms, n_systems, n_atoms_max = 3, 2, 2
    no_neighbors = torch.zeros(n_atoms, 0, dtype=torch.int64)
    min_dist_mol, locations, _, _ = min_dist_info(
        torch.zeros(n_atoms, 0, 3),
        no_neighbors,
        torch.tensor([0, 0, 1]),
        torch.tensor([0, 1, 0]),
        torch.tensor([0, 1, 2, 0]),
        n_atoms_max,
        n_systems,
    )
    assert min_dist_mol.shape == (n_systems,)
    assert locations.shape == (n_systems, 2)
