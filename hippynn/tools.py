"""
Misc. helpful functions which are not part of the library organization per se.

"""
# Dev Note: functions placed here should not have any dependency on internal
# hippynn packages. This is the place for misc. pytorch/numpy/pure-python code.
import sys, os, pathlib, traceback, warnings, functools, math
import collections
import contextlib
from contextvars import ContextVar
from typing import Optional, Union

import numpy as np
import torch

from . import settings


class TeedFileOutput:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, *arg, **kwargs):
        for stream in self.streams:
            stream.write(*arg, **kwargs)

    def flush(self, *arg, **kwargs):
        for stream in self.streams:
            stream.flush(*arg, **kwargs)


class _ContextLocalFile:
    """
    Writes to `file`, but only from contexts (thread, or task in asyncio) where `file` is active.
    """

    active_files = ContextVar("hippynn.log_terminal", default=())

    def __init__(self, file):
        self.file = file

    def write(self, *arg, **kwargs):
        if self.file in self.active_files.get():
            self.file.write(*arg, **kwargs)

    def flush(self, *arg, **kwargs):
        if self.file in self.active_files.get():
            self.file.flush(*arg, **kwargs)


@contextlib.contextmanager
def log_terminal(file, *args, **kwargs):
    """
    :param: file: filename or string; relative filenames are placed in the ``active_directory``.
    :param: args:   piped to ``open(file,*args,**kwargs)`` if file is a string
    :param: kwargs: piped to ``open(file,*args,**kwargs)`` if file is a string

    Context manager where stdout and stderr are redirected to the specified file
    in addition to the usual stdout and stderr.
    The manager yields the file. Writes to the opened file object with
    "with log_terminal(...) as <file>" will not automatically
    be piped into the terminal.

    Only output from the current context (thread, or task in asyncio) is logged.
    """
    if getattr(file, "write", None) is None:
        file_context = open(active_directory / file, *args, **kwargs)
    else:
        file_context = contextlib.nullcontext(file)

    with file_context as file, _ContextLocalFile.active_files.set((*_ContextLocalFile.active_files.get(), file)):
        with contextlib.redirect_stdout(TeedFileOutput(_ContextLocalFile(file), sys.stdout)):
            with contextlib.redirect_stderr(TeedFileOutput(_ContextLocalFile(file), sys.stderr)):
                try:
                    yield file
                except:
                    print("Uncaught exception, logging interrupted.", file=sys.stderr)
                    traceback.print_exc(file=file)
                    raise


class ContextDirectory:
    """
    A directory which can be switched for a block of code with ``with directory(dirname):``.
    This does not change the working directory, and only applies to the current context
    (thread, or task in asyncio).

    It can be used as a path (``directory / "file.pt"``, ``os.fspath(directory)``), which evaluates
    to the directory at the time of use. By default, this is the current working directory.
    Not hashable, because the value changes; use ``directory.resolve()`` for a fixed path.

    :param name: name of the underlying :class:`~contextvars.ContextVar`. Like context variables,
      instances should be created at module level.
    """

    def __init__(self, name: str):
        self.directory = ContextVar(name, default=None)

    def resolve(self) -> pathlib.Path:
        return self.directory.get() or pathlib.Path.cwd()

    @contextlib.contextmanager
    def __call__(self, dirname: Optional[Union[str, os.PathLike]], create: Optional[bool] = None, chdir: bool = False):
        """
        Context manager for temporarily switching the directory.

        If create is None, always succeed.
        If create is True, only succeed if the directory does not exist, and create one.
        If create is False, only succeed if the directory does exist, and switch to it.

        In other words, use create=True if you want to force that it's a new directory.
        Use create=False if you want to switch to an existing directory.
        Use create=None create a directory if you are okay with either alternative.

        :param dirname: directory to enter, relative to the current directory of this object.
          If None, the directory is not changed.
        :param create: (None,True,False)
        :param chdir: Also change the working directory. This affects all relative paths, such as dataset paths.

        :return: context manager yielding the directory
        :raises: If directory status not compatible with `create` constraints.
        """
        if dirname is None:
            yield self.resolve()
            return

        dirname = self.resolve() / dirname

        if create not in (None, True, False):
            raise ValueError("Argument 'create' must be one of None, True, or False")
        exists = os.path.exists(dirname)

        if create is True and exists:
            raise FileExistsError(
                f"Directory '{dirname}' exists already. Pass create=False or create=None to "
                "allow switching to an existing directory."
            )
        if create is False and not exists:
            raise FileNotFoundError(
                f"Directory '{dirname}' not found. Pass create=True or create=None to allow creation of the directory."
            )
        if not exists and create in (None, True):
            os.makedirs(dirname)

        with self.directory.set(dirname), (contextlib.chdir(dirname) if chdir else contextlib.nullcontext()):
            yield dirname


    def __fspath__(self) -> str:
        return str(self.resolve())

    __str__ = __fspath__

    def __truediv__(self, other: Union[str, os.PathLike]) -> pathlib.Path:
        return self.resolve() / other

    def __eq__(self, other) -> bool:
        if isinstance(other, (str, os.PathLike)):
            return self.resolve() == pathlib.Path(other)
        return NotImplemented

    def __hash__(self):
        raise TypeError(f"{type(self).__name__} is not hashable; use .resolve() to get a fixed path.")


# Directory where hippynn writes and reads its own files, such as checkpoints, logs, and plots.
# Use as a context manager to set a temporary active directory.
# under the hood, thread-safe via ContextVars
active_directory = ContextDirectory("hippynn.active_directory")


@contextlib.contextmanager
def open_if_needed(file, mode="r"):
    """
    Context manager yielding an open file object.

    If `file` is already an open file object, it is yielded as-is (`mode` is ignored, and it is
    not closed on exit); otherwise `file` is treated as a filename, opened with `mode`, and closed
    on exit.

    :param file: filename (str or path-like) or an already-open file object
    :param mode: passed to ``open()`` if `file` is a filename
    """
    if isinstance(file, (str, os.PathLike)):
        with open(file, mode) as fh:
            yield fh
    else:
        yield file


def infer_filetype(file, filetype, filetypes, aliases=None):
    """
    Resolve the file format to use: `filetype` if given, else inferred from `file`'s extension.

    :param file: filename (`str`) or an already-open file object; the format is only inferred
        when this is a string.
    :param filetype: explicit format to use; returned as-is if not None.
    :param filetypes: allowed format strings; the inferred (possibly alias-resolved) extension
        must be one of these.
    :param aliases: optional mapping from alternate extension spellings to a canonical entry in
        `filetypes` (e.g. ``{"yaml": "yml"}``).
    """
    if filetype is not None:
        return filetype
    if isinstance(file, (str, os.PathLike)):
        suffix = pathlib.Path(file).suffix.lstrip(".").lower()
        suffix = (aliases or {}).get(suffix, suffix)
        if suffix in filetypes:
            return suffix
    raise ValueError(f"Could not infer a filetype from {file!r}; pass `filetype` explicitly, one of {filetypes}.")


# TODO: several other places in the library infer a file format from a filename's extension
# (e.g. checkpoint/database loading) - look for call sites that could be migrated to use this
# helper instead of reimplementing the same pattern.


def progress_bar(iterable, *args, **kwargs):
    """
    Wrap an iterable in a progress bar according to hippynn's current progress bar settings.

    for args and kwargs, see tqdm documentation.

    :param iterable:
    :param args:
    :param kwargs:
    :return:
    """
    if settings.PROGRESS is None:
        return iterable
    else:
        return settings.PROGRESS(iterable, *args, **kwargs)



def param_print(module):
    count = 0
    for pname, p in module.named_parameters():
        count += p.numel()
        req_grad = "Learned" if p.requires_grad else "Fixed"
        print(p.device, req_grad, p.dtype, p.shape, pname)
    print("Total Count:", count)


def device_fallback():
    if torch.cuda.is_available():
        device = torch.device(torch.cuda.current_device())
    else:
        device = torch.get_default_device()
    print("Device was not specified. Attempting to default to device:", device)
    device = torch.device(device.type)
    return device


def check_valid_unit(unit):
    """Raise ``ValueError`` unless ``unit`` is ``None`` or a positive, finite number."""
    if unit is not None and not (math.isfinite(unit) and unit > 0):
        raise ValueError(f"A unit must be a positive, finite number, not {unit!r}.")


def arrdict_len(array_dictionary):
    """
    Return the length of one of the arrays in a dictionary. Under the assumption that they are all the same.
    :param array_dictionary:
    :return:
    """
    return len(next(iter(array_dictionary.values())))


def print_lr(optimizer, print_=print):
    for i, param_group in enumerate(optimizer.param_groups):
        print_("Learning rate:{:>10.5g}".format(param_group["lr"]))


def isiterable(obj):
    return isinstance(obj, collections.abc.Iterable)


def pad_np_array_to_length_with_zeros(array, length, axis=0):
    n = array.shape[axis]
    m = length - n
    if m < 0:
        raise ValueError(f"Cannot pad array to negative length! Array length: {n}, Total length requested: {length}")
    pad_width = [[0, 0] for _ in array.shape]
    pad_width[axis][1] = m
    return np.pad(array, pad_width, mode="constant")

def unsqueeze_multiple(tensor, dims: tuple):
    """
    Adds unsqueezing dimensions dimensions
    :param tensor:
    :param dims:
    :return:
    """
    if len(dims)==0:
        return tensor
    dims = tuple(sorted(dims))
    while dims:
        d, *rest = dims
        tensor = tensor.unsqueeze(d)
        dims = tuple(d+1 for d in rest)
    return tensor


def np_of_torchdefaultdtype():
    return torch.ones(1, dtype=torch.get_default_dtype()).numpy().dtype


def is_equal_state_dict(d1, d2, raise_where=False):
    """
    Checks if two pytorch state dictionaries are equal. Calls itself recursively
    if the value for a parameter is a dictionary.


    :param d1:
    :param d2:
    :param raise_where: if not equal, use an assertion to fail.
    :return:
    """
    if set(d1.keys()) != set(d2.keys()):
        if raise_where:
            raise AssertionError(f"State dictionaries not equal keys: {set(d1.keys())=}, {d2.keys()=}")
        # They have different sets of keys.
        return False
    for k in d1:
        v1 = d1[k]
        v2 = d2[k]
        if type(v1) != type(v2):
            if raise_where:
                raise AssertionError(f"State dictionaries not equal at key {k}; {v1} != {v2})")
            return False
        if isinstance(v1, torch.Tensor):
            if torch.equal(v1, v2):
                continue
            else:

                if raise_where:
                    if v1.shape!=v2.shape:
                        raise AssertionError(f"State dictionaries not equal at key {k}" +
                                             f" due to shapes: {v1.shape=},{v2.shape=}")
                    where_not_equal = torch.where(torch.ne(v1,v2))
                    raise AssertionError(f"State dictionaries not equal at key {k}" +
                                         f" at locations {where_not_equal};" +
                                         f" {v1[where_not_equal]} != {v2[where_not_equal]})")
                return False
        elif isinstance(v1, dict):
            # call recursive:
            return is_equal_state_dict(v1, v2, raise_where=raise_where)
        elif v1 != v2:
            if raise_where:
                raise AssertionError(f"State dictionaries not equal at key {k}; {v1} != {v2})")
            return False

    return True


def recursive_param_count(state_dict, n=0):
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor):
            n += v.numel()
        elif isinstance(v, dict):
            n += recursive_param_count(v)
        elif isinstance(v, (list, tuple)):
            n += recursive_param_count({i: x for i, x in enumerate(v)})
        elif isinstance(v, (float, int)):
            n += 1
        elif v is None:
            pass
        else:
            raise TypeError(f'Unknown type {type(v)=}, value={v}')
    return n


# Backwards-compatible alias.
add_safe_globals = torch.serialization.add_safe_globals


class SetStateMixin:
    """So that you can safely call super().__setstate__()."""
    def __setstate__(self, state: dict):
        parent_setstate = getattr(super(), "__setstate__", None)
        if parent_setstate is not None:
            parent_setstate(state)
        else:
            self.__dict__.update(state)

class GetAttrMixin:
    """So that you can safely call super().__getattr__()."""
    def __getattr__(self, name):
        parent_getattr = getattr(super(), "__getattr__", None)
        if parent_getattr is not None:
            return parent_getattr(name)
        else:
            raise AttributeError(
               f"{type(self).__name__!r} object has no attribute {name!r}"
            )
