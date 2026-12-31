import io

import torch

from hippynn.graphs import GraphModule, inputs
from hippynn.graphs.nodes.indexers import acquire_encoding_padding
from hippynn.graphs.nodes.pairs import RDFBins
from hippynn.serializer import loadgraph, savegraph


def test_rdf_bins_counts_pairs():
    species = inputs.SpeciesNode(db_name="species")
    positions = inputs.PositionsNode(db_name="coordinates")
    acquire_encoding_padding(species, species_set=[0, 1, 6])
    rdf = RDFBins("rdf", (positions, species), bins=[0.5, 1.5, 2.5, 3.5])
    model = GraphModule([species, positions], [rdf])

    coordinates = torch.zeros(1, 3, 3)
    coordinates[0, :, 0] = torch.tensor([0.0, 1.0, 3.0])
    arrays = torch.tensor([[1, 6, 6]]), coordinates
    expected = torch.tensor([[[[0.0, 0.0, 0.0], [1.0, 0.0, 1.0]], [[1.0, 0.0, 1.0], [0.0, 2.0, 0.0]]]])
    torch.testing.assert_close(model(*arrays)[0], expected)

    file = io.BytesIO()
    savegraph(model, file, filetype="pt")
    file.seek(0)
    torch.testing.assert_close(loadgraph(file, filetype="pt")(*arrays)[0], expected)
