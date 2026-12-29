Predictor
=========

The :class:`~hippynn.graphs.Predictor` is a class for making predictions on an entire database.

Often you'll want to make predictions based on the model. For this,
use the :meth:`~hippynn.graphs.Predictor.from_graph`. method. Let's assume you have a :class:`~hippynn.GraphModule` called ``model``::

    predictor = hippynn.graphs.Predictor.from_graph(model)

If you just want to make a predictor directly from nodes without having compiled a model for training, it is easy::

    predictor = hippynn.graphs.Predictor(list_of_input_nodes,list_of_output_nodes))

If this fails, it is likely because the inputs do not determine the outputs,
and the error message should say so.

The predictor is callable for making predictions. If all the inputs to the graph
have a db_name, then it is as easy as using them as kwargs.

Let's assume you have a torch tensor z_array for species,
with db_name ``"Z"``, and positions, r_array, with db_name ``"R"``::

    outputs = predictor(Z=z_array,R=r_array)

You can batch the predictions to reduce memory cost with the ``batch_size`` keyword::

    outputs = predictor(Z=z_array,R=r_array,batch_size=128)

To predict for every split of a database, use::

    outputs = predictor.apply_to_database(database, batch_size=128)

which returns a dictionary of outputs for each split. If a database does not hold its arrays in memory,
the batches are taken from its ``make_generator`` method, and ``batch_size`` is required.
See ``examples/predict_database_example.py`` for a complete script.

The output of the predictor is a dictionary, with values of pytorch tensors.
The keys are strings and `Node`s.
To access outputs, you can use the ``db_name`` of the node,
the ``name`` of the node, or the ``Node`` object itself.

If we have a node for molecule energy called ``molecule_energy``
with db_name ``"T"`` and name ``"mol_en"``, this::

    t_predicted_array = outputs['T']

is equivalent to this::

    t_predicted_array = outputs['mol_en']

is equivalent to this::

    t_predicted_array = outputs[molecule_energy]

By default, the predictor pads the values of atoms and pairs, so that the first axis of each output is the system.
For pairs this can take a lot of memory. It also only has room for one value per pair of atoms, so in a periodic
system you lose the values of the other images. If you want some of the values without padding, list them in
``keep_index_states``::

    pair_outputs = [pairs.pair_dist, pairs.pair_first, pairs.pair_second]
    predictor = hippynn.graphs.Predictor(inputs, [energy, *pair_outputs], keep_index_states=pair_outputs)

Here ``pairs`` is the pair finder of your model, and each of its outputs has one entry per pair. The outputs ``pair_first`` and
``pair_second`` tell you which atoms the pair is made of. If you use ``batch_size``, these count from the first atom of each batch.

The other outputs are still converted. If you don't want to convert any of them, use ``keep_index_states=True``.

Scalar outputs, which have a single value for the whole batch, are returned as they are. If you use ``batch_size``,
you get one value per batch.
