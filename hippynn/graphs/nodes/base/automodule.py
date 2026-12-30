import warnings
from typing import Optional, Union, Tuple, Dict

from .serializable import SerializableNode

class AutoModule(SerializableNode):
    """
    Helper mixin class for piping keyword arguments into an nn.module class.

    Using AutoModule is required for text-based graph serialization.

    Keyword Argument sources (lower precedence first):

        - module_kwargs argument to init.
        - kwarg-source pairs from self.auto_module_kwargs,
          where the value for the source is popped from the kwargs to the node.
        - self.module_kwargs.

    Note: If self.auto_module_kwargs is not a dict, it will then be interpreted
      as a list of keys for a dictionary with the identity for key-value mapping.

    After constructing the kwargs, they are saved as self.module_kwargs. The module is built after the rest of the
    initialization, so if this class comes before ExpandParents, the parent expansion can add to self.module_kwargs.

    """
    # developer note: dictionary form is a bit sensitive for node serialization, handle with care.
    # For this reason, an AutoModule node MUST allow passing of all auto_module_kwargs
    # in at the node level
    auto_module_kwargs: Optional[Union[Tuple[str], Dict[str, str]]] = None
    serialization_attributes = ("module_kwargs",)

    def __init__(self, *args, module="auto", module_kwargs=None, **kwargs):

        # Copied, because the dictionary may be used for several nodes.
        module_kwargs = dict(module_kwargs or {})

        auto_module_kwargs = self.auto_module_kwargs

        # if automatic keyword translation is enabled,
        # set that up
        if auto_module_kwargs is None:
            auto_module_kwargs = {}
        elif not isinstance(auto_module_kwargs, dict):
            # Assume list of keys-values which are identical.
            auto_module_kwargs = dict(zip(auto_module_kwargs, auto_module_kwargs))

        # Pipe auto-forward keywords from node kwargs
        # into module creation kwargs
        for k, v in auto_module_kwargs.items():
            if v in kwargs:
                module_kwargs[k] = kwargs.pop(v)

        # Add any that have been saved via self.module_kwargs
        self.module_kwargs = module_kwargs | getattr(self, "module_kwargs", {})

        self._auto_module_captured = module == "auto"
        if not self._auto_module_captured:
            super().__init__(*args, module=module, **kwargs)
            return

        super().__init__(*args, module=None, **kwargs)
        try:
            self.torch_module = self.auto_module_class(**self.module_kwargs)
        except Exception:
            # Don't leave an unfinished node in the graph.
            for parent in self.parents:
                parent.children = tuple(child for child in parent.children if child is not self)
            raise

    # @classmethod
    # def translation_map(cls):


    def to_record(self):
        # Nodes from older saved models may not have this attribute.
        if not getattr(self, "_auto_module_captured", True):
            warnings.warn(
                f"{self} was given its own module. Its settings are saved as {self.module_kwargs}. "
                "If they don't match the module, the loaded graph will be different.",
                stacklevel=2,
            )
        record = super().to_record()
        record["state_dict"] = self.torch_module.state_dict(keep_vars=True)
        return record

    @classmethod
    def from_record(cls, name, parents, module_kwargs, db_name, state_dict, index_state=None):

        # auto module kwargs k: module name: v: node name
        auto_module_kwargs = cls.auto_module_kwargs
        if not auto_module_kwargs:
            auto_module_kwargs = {}
        elif isinstance(auto_module_kwargs, dict):
            pass
        else:
            auto_module_kwargs = dict(zip(auto_module_kwargs, auto_module_kwargs))

        node_kwargs = {}
        leftover_module_kwargs = {}
        for k, v in module_kwargs.items():
            if k in auto_module_kwargs:
                node_kwargs[auto_module_kwargs[k]] = v
            else:
                leftover_module_kwargs[k] = v

        node = cls(name, parents, module_kwargs=leftover_module_kwargs, **node_kwargs)
        node.torch_module.load_state_dict(state_dict)
        node.db_name = db_name
        # index_state only present in SingleNodes
        if index_state is not None:
            node.index_state = index_state
        return node
