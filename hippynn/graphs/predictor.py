"""
Predictor object which builds a graph for predictions with
a simple user interface.
"""
import torch

from ..tools import arrdict_len, progress_bar

from .graph import GraphModule
from .gops import search_by_name
from .indextypes import IdxType, db_form

# Values with these index states have no axis for the systems of the batch. Atoms and pairs of all systems are in one list.
NO_BATCH_AXIS = IdxType.Unlabeled, IdxType.Scalar, IdxType.Atoms, IdxType.Pairs


class Predictor:
    """
    The predictor is a dressed-up GraphModule which gives access
    to the outputs of individual nodes.

    In many cases you may simply want to use the ``from_graph`` method to generate a predictor.

    The predictor will take the model graph, convert the output nodes into
    a padded index state, and build a new graph for these operations.

    """

    def __init__(self, inputs, outputs, return_device=torch.device("cpu"), model_device=None, requires_grad=False,
                 name=None, keep_index_states=False):
        """

        :param inputs: nodes to use as inputs
        :param outputs: nodes to use as outputs
        :param return_device: device to place results on; does nothing if None
        :param model_device: where the model and input should be placed, does nothing if None
        :param requires_grad: Default false -- detach predicted tensors. If true, do not detach predicted
         tensors -- this may lead to memory leaks if not done carefully.
        :param name: Optional name for formatting progress bars.
        :param keep_index_states: Default false -- convert outputs to the form used in databases, which pads the values of
         atoms and pairs. If true, all outputs keep the index state of their node, without padding.
         A list of nodes applies this to only those outputs.
         This is useful for pairs, because the padded form can take a lot of memory, and only has room for one value
         per pair of atoms, so in a periodic system it has the value of the nearest image, and the others are lost.

        """

        outputs = [search_by_name(inputs, o) if isinstance(o, str) else o for o in outputs]
        requested_nodes = outputs
        outputs = [o.main_output for o in outputs] # Make sure not to directly include a MultiNode as an output.
        outputs = list(set(outputs))  # Remove any redundancies -- they will screw up the output name map.

        self.out_names = [o.name for o in outputs]
        self.out_dbnames = [o.db_name for o in outputs]

        self.keep_index_states = keep_index_states
        kept_nodes = outputs if keep_index_states is True else [node.main_output for node in keep_index_states or ()]
        computed_nodes = [o if o in kept_nodes else db_form(o) for o in outputs]
        self.graph = GraphModule(inputs, computed_nodes)

        # Values can be looked up with the nodes that were asked for, including multi-output nodes.
        self.out_nodes = dict(zip(outputs, computed_nodes))
        self.out_nodes |= {node: self.out_nodes[node.main_output] for node in requested_nodes}

        # User can supply kwargs using the node's name or db_name, the latter takes priority
        self.argmap = {
            **{node.name: node for node in self.graph.input_nodes},
            **{node.db_name: node for node in self.graph.input_nodes},
        }

        self.return_device = return_device
        self.model_device = model_device
        self.requires_grad = requires_grad
        self.name = name or "Predictor"

    @classmethod
    def from_graph(cls, graph, additional_outputs=None, **kwargs):
        """
        Construct a new predictor from an existing GraphModule.

        :param graph:  graph to create predictor for. The predictor makes a shallow copy of this graph. e.g. it may move
           parameters from that graph to the model_device.
        :param additional_outputs: List of additional nodes to include in outputs
        :param kwargs: passed to ``__init__``

        :return: predictor instance
        """
        inputs = graph.input_nodes
        outputs = graph.nodes_to_compute
        if additional_outputs is not None:
            outputs = outputs + list(additional_outputs)

        return cls(inputs, outputs, **kwargs)

    def to(self, *args, **kwargs):
        self.graph.to(*args, **kwargs) # returns graph
        return self

    @property
    def inputs(self):
        return self.graph.input_nodes

    @property
    def outputs(self):
        return self.graph.nodes_to_compute

    @property
    def model_device(self):
        return self._model_device

    @model_device.setter
    def model_device(self, device):
        self.graph.to(device)
        self._model_device = device

    def add_output(self, node, keep_index_state=False):
        """
        Add a node which the graph already computes to the outputs.

        :param node: node or name of the node
        :param keep_index_state: if True, do not convert the node to the form used in databases.
         This is always the case if the predictor was created with ``keep_index_states=True``.
        """
        if isinstance(node, str):
            node = self.graph.node_from_name(node)

        source = node
        keep_index_state = keep_index_state or self.keep_index_states is True
        node = node.main_output if keep_index_state else db_form(node)
        if node not in self.graph.forward_output_list:
            raise ValueError(
                "Node {} is not computed in graph. We suggest you make a ".format(node)
                + "new predictor with this node in the additional_outputs list."
            )

        self.outputs.append(node)
        self.out_nodes[source] = node
        self.out_names.append(source.name)
        self.out_dbnames.append(source.db_name)

    def wrap_outputs(self, out_dict):
        for (node, tensor), dbname, name in zip(out_dict.copy().items(), self.out_dbnames, self.out_names, strict=True):
            out_dict[name] = tensor
            out_dict[dbname] = tensor
        for node, computed_node in self.out_nodes.items():
            out_dict[node] = out_dict[computed_node]
        return out_dict

    def __call__(self, *, node_values=None, single_prediction=False, batch_size=None, **kwargs):
        """

        :param node_values: dict[node->tensor]
        :param single_prediction: (default false) if True, wrap a batch axis onto the input and off of the output
        :param batch_size: batch over groups of examples by splitting the inputs along the batch axis.
                           does all computation as one batch if batch_size=None.
                           Scalar outputs then have one value per batch, along a new first axis. Outputs which are
                           indices of atoms or systems, such as ``pair_first``, count from the start of their batch.
        :param kwargs: values for arguments, using either the input's name or dbname attribute
        :return: dictionary of output values. Contains db_name:value, name:value, and node:value pairs.
        """

        if node_values is not None:
            if len(kwargs) != 0:
                raise ValueError("Cannot call Predictor with both node_values and kwargs")
            pass
        else:
            node_values = {self.argmap[k]: v for k, v in kwargs.items()}

        if len(node_values) != len(self.inputs):
            raise ValueError(
                "Wrong number of node inputs. {} distinct inputs supplied, "
                " {} inputs required".format(len(node_values), len(self.inputs))
            )

        if single_prediction:
            node_values = {n: v.unsqueeze(0) for n, v in node_values.items()}

        if batch_size is not None:
            out = self.predict_batched(node_values, batch_size)
        else:
            out = self.predict_all(node_values)

        if single_prediction:
            out = {n: v if n.index_state in NO_BATCH_AXIS else v.squeeze(0) for n, v in out.items()}

        out = self.wrap_outputs(out)

        return out

    def predict_batched(self, node_values, batch_size):

        # Split the input into batches
        node_values = {n: torch.split(t, batch_size) for n, t in node_values.items()}

        n_batches = arrdict_len(node_values)

        # Make a dictionary for each batch
        batched_inputs = [{n: t[i] for n, t in node_values.items()} for i in range(n_batches)]

        return self.predict_and_concatenate(progress_bar(batched_inputs, desc=self.name, unit="batch"))

    def predict_and_concatenate(self, batched_inputs):
        # Predict for each batch
        batched_outputs = [self.predict_all(b) for b in batched_inputs]

        # Concatenate the full set of outputs.
        full_outputs = {}
        for node in batched_outputs[0]:
            combine = torch.stack if node.index_state is IdxType.Scalar else torch.cat
            full_outputs[node] = combine([output[node] for output in batched_outputs])
        return full_outputs

    def apply_to_database(self, db, *, batch_size=None):
        """
        Predict for every split of a database.

        :param db: database to predict for, which must have the inputs of the graph in its ``inputs`` or ``targets``
        :param batch_size: number of systems per batch. If None, each split is one batch.
                           Scalar outputs have one value per batch, along a new first axis.
        :return: dictionary of split name to dictionary of output values
        """
        results = {}
        for split_name in db.splits:
            batches = progress_bar(self._database_batches(db, split_name, batch_size), desc=self.name, unit="batch")
            results[split_name] = self.wrap_outputs(self.predict_and_concatenate(batches))
        return results

    def db_split_iterator(self, db, split_name, batch_size):
        """
        Predict for one split of a database, one batch at a time, for outputs which don't fit in memory together.

        Outputs which are indices of atoms or systems, such as ``pair_first``, count from the start of their batch.

        :param db: database to predict for, as in :meth:`apply_to_database`
        :param split_name: name of the split
        :param batch_size: number of systems per batch
        :return: generator of dictionaries of output values, one for each batch in the order of the split
        """
        for node_values in self._database_batches(db, split_name, batch_size):
            yield self.wrap_outputs(self.predict_all(node_values))

    def _database_batches(self, db, split_name, batch_size):
        # Yield the inputs of the graph for one batch at a time. If batch_size is None, the whole split is one batch.
        if batch_size is None:
            batch_size = arrdict_len(db.splits[split_name])
        for batch in db.make_generator(split_name, "eval", batch_size):
            arrays = dict(zip(db.var_list, batch, strict=True))
            yield {node: arrays[node.db_name] for node in self.inputs}

    def predict_all(self, node_values):

        input_values = [node_values[n] for n in self.inputs]

        if self.model_device is not None:
            input_values = [inp.to(self.model_device) for inp in input_values]

        out_values = self.graph(*input_values)

        # Scalars can be python numbers.
        out_dict = {k: torch.as_tensor(v) for k, v in zip(self.outputs, out_values, strict=True)}

        if not self.requires_grad:
            out_dict = {k: v.detach() for k, v in out_dict.items()}

        if self.return_device is not None:
            out_dict = {k: v.to(self.return_device) for k, v in out_dict.items()}

        return out_dict
