"""
A base node that provides several output tensors.
"""
from ....layers.algebra import Idx
from .base import SingleNode, Node
from . import AutoModule
from ...indextypes import IdxType
from ...._deprecations import _DeprecatedNamesMixin


class IndexNode(AutoModule, SingleNode):
    """
    One of the outputs of its parent. There is only one of these for each parent and index: if it exists already,
    ``IndexNode(...)`` returns the existing node, unchanged.
    """

    input_names = ("parent",)
    auto_module_class = Idx
    # _repr_info required so this node can be serailized cleanly;
    # auto-modules must allow the keywords to be passed at the node level.
    auto_module_kwargs = {"repr_info": "_repr_info", "index": "index"}

    def __new__(cls, name=None, parents=(), index=None, **kwargs):
        # don't propagate copies of index nodes; if one already exists,
        # then just get it.
        # (Copying and unpickling call this without arguments, and get a new node.)
        for parent in parents:
            for child in parent.children:
                if isinstance(child, IndexNode) and child.torch_module.index == index:
                    return child

        return super().__new__(cls)

    def __init__(self, name, parents, index, index_state=None, _repr_info=None, module_kwargs=None):
        if len(parents) != 1:
            raise TypeError("Index node takes exactly one parent.")

        # Python also calls __init__ if __new__ returns an existing node, which has its parent already.
        if not self.parents:
            if _repr_info is None:
                _repr_info = {"parent_name": parents[0].name, "index": f"<{index}>"}
            self.index_state = IdxType.Unlabeled if index_state is None else index_state
            super().__init__(name, parents, _repr_info=_repr_info, index=index, module="auto")

    @classmethod
    def from_record(cls, name, parents, module_kwargs, db_name, index_state, state_dict):
        # `state_dict` is ignored because the `Idx` torch module holds no weights.
        node = cls(name, parents, index=module_kwargs["index"], _repr_info=module_kwargs["repr_info"])
        # The parent may have made this node with other values.
        node.name = name
        node.db_name = db_name
        node.index_state = index_state
        return node


class MultiNode(Node,_DeprecatedNamesMixin):  # Multinode
    output_names = NotImplemented
    output_index_states = NotImplemented  # optional?
    main_output_name = NotImplemented
    _DEPRECATED_NAMES = {
    "_main_output" : "main_output_name",
    "_output_names": "output_names",
    "_output_index_states": "output_index_states"
}

    def __init__(self, name, parents, module="auto", *args, db_name=None, **kwargs):

        super().__init__(name, parents, *args, module=module, **kwargs)

        if self.output_index_states is NotImplemented:
            raise TypeError(f"no defined output index in {self.__class__.__name__}")
        
        if self.output_names is NotImplemented:
            raise TypeError(f"no defined output names in {self.__class__.__name__}")

        self.children = tuple(
            IndexNode(name + "." + cn, (self,), index=i, index_state=cidx, _repr_info={"parent_name": name, "index": cn})
            for i, (cn, cidx) in enumerate(zip(self.output_names, self.output_index_states, strict=True))
        )
    
        if db_name is not None:
            self.db_name = db_name


    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Enforce _child_index_states has same length as output_names
        if cls.output_index_states is not NotImplemented:
            if len(cls.output_index_states) != len(cls.output_names):
                raise AssertionError(
                    "Lengths of _child_index_states {} doesn't match lengths of ouput_names {}".format(
                        cls.output_index_states, cls.output_names
                    )
                )

        # Enforce no name conflict between input names and output names
        if cls.input_names is not NotImplemented:
            if any(o in cls.input_names for o in cls.output_names):
                raise ValueError(
                    "Multi-node output names {} conflict with input names {}".format(
                        cls.output_names, cls.input_names
                    )
                )
            
    @property
    def pred(self):
        return self.main_output.pred
    
    @property
    def true(self):
        return self.main_output.true
    
    @property
    def db_name(self):
        return None
        
    @db_name.setter
    def db_name(self, value):
        if value is not None:
            self.main_output.db_name = value

    def __dir__(self):
        dir_ = super().__dir__()
        if self.output_names is not NotImplemented:
            dir_ = dir_ + list(self.output_names)
        return dir_

    def __getattr__(self, item):

        if item in ("children", "output_names"):  # Guard against recursion
            raise AttributeError("Attribute {} not yet present.".format(item))        
        
        try:
            return self.children[self.output_names.index(item)]
        except (AttributeError, ValueError):
            pass

        return super().__getattr__(item)

    @property
    def main_output(self):
        if self.main_output_name is NotImplemented:
            raise TypeError(f"Main output not implemented for node type: {type(self)!r}")
        return getattr(self, self.main_output_name)

