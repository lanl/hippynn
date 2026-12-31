from hippynn.graphs import inputs, networks, targets


def test_same_settings_for_two_networks():
    settings = {"first_is_interacting": True}
    species, positions = inputs.SpeciesNode(db_name="Z"), inputs.PositionsNode(db_name="R")
    for n_features in (8, 16):
        params = dict(
            possible_species=[0, 1, 8],
            n_features=n_features,
            n_sensitivities=4,
            dist_soft_min=0.8,
            dist_soft_max=2.5,
            dist_hard_max=3.0,
            n_interaction_layers=1,
            n_atom_layers=1,
        )
        network = networks.Hipnn(f"network_{n_features}", (species, positions), module_kwargs=params)
        node = targets.HChargeNode(f"charges_{n_features}", network, module_kwargs=settings)
        assert list(node.torch_module.feature_sizes) == list(network.torch_module.feature_sizes)
    assert settings == {"first_is_interacting": True}
