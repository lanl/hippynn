"""
Compares the speed of the implementations of indexmul in each of the operations of
:mod:`~hippynn.custom_kernels.indexmul_operations`.

We use the configurations of the envsum speed tests. As there, envsum, sensesum and featsum
use the outer product of the tensor components and sensitivities of each pair, i.e. n_alpha * n_nu
sensitivities. These three operations are closed under differentiation. For mixmsg and angsum
we keep the tensor components separate, as in the premix order of the interaction sum in HIP-HOP-NN,
with n_dist = n_nu radial sensitivities and n_features input and output features. Their derivatives
have different shapes from the forward calculation, so we also time the call for the derivative
with respect to each input. Training to forces also needs the derivatives of these calls. We time
those whose shapes are not already timed, named for the input of the first derivative call;
the gradients of the outputs of mixmsg and angsum have the shapes of the messages and the tensor features.

The options are those of ``test_speed_env``, for example::

    python -m hippynn.custom_kernels.indexed_bilinear.test_speed_indexmul triton numba --large 5
"""

import torch

from ..env import test_speed_env
from ..env.test_env import TEST_LARGE_PARAMS, TimerHolder, get_simulated_tensor_data, speed_summary, tensor_sensitivities
from ..indexmul_operations import angdot, angsum, envsum, featsum, mixmsg, sensesum
from ..registry import IndexMulKernels
from ..utils import clear_pair_cache


def speed_calls(pair_tensors, pair_sense, features, pair_first, pair_second):
    """
    Operations to time and their arguments, using random tensors in place of the
    environment, the premixed features and the gradients of the outputs.

    :param pair_tensors: (n_pairs, n_alpha) floating point tensor
    :param pair_sense: (n_pairs, n_nu) floating point tensor
    :param features: (n_atoms, n_features) floating point tensor
    :param pair_first: (n_pairs,) index tensor indicating first atom of pair
    :param pair_second: (n_pairs,) index tensor indicating second atom of pair
    :return: dictionary of (operation, arguments) by name
    """
    n_atoms, n_features = features.shape
    n_pairs, n_alpha = pair_tensors.shape
    like = dict(dtype=features.dtype, device=features.device)
    flat_sense = tensor_sensitivities(pair_tensors, pair_sense)
    env = torch.rand(n_atoms, flat_sense.shape[1], n_features, **like)
    premixed = torch.rand(n_atoms, pair_sense.shape[1], n_features, **like)
    messages = torch.rand(n_pairs, n_features, **like)  # Also the shape of the gradient of mixmsg.
    tensor_features = torch.rand(n_atoms, n_alpha, n_features, **like)  # The gradient of angsum.
    return {
        "envsum": (envsum, (flat_sense, features, pair_first, pair_second)),
        "sensesum": (sensesum, (env, features, pair_first, pair_second)),
        "featsum": (featsum, (env, flat_sense, pair_first, pair_second)),
        "mixmsg": (mixmsg, (pair_sense, premixed, pair_second)),
        "mixmsg_grad_sense": (mixmsg, (messages, premixed.transpose(1, 2), pair_second)),
        # As in the backwards pass, we compute the transpose of the gradient of the premixed features.
        "mixmsg_grad_premixed": (angsum, (messages, pair_sense, pair_second, n_atoms)),
        "angsum": (angsum, (pair_tensors, messages, pair_first, n_atoms)),
        "angsum_grad_angular": (angdot, (tensor_features, messages, pair_first)),
        "angsum_grad_messages": (angdot, (tensor_features.transpose(1, 2), pair_tensors, pair_first)),
        # Second derivatives. The others have the shapes of calls above.
        "mixmsg_grad_premixed_grad_messages": (angdot, (premixed.transpose(1, 2), pair_sense, pair_second)),
        "mixmsg_grad_premixed_grad_sense": (angdot, (premixed, messages, pair_second)),
        "angsum_grad_angular_grad_messages": (mixmsg, (pair_tensors, tensor_features, pair_first)),
        "angsum_grad_messages_grad_tensor_features": (angsum, (messages, pair_tensors, pair_first, n_atoms)),
        "angsum_grad_messages_grad_angular": (mixmsg, (messages, tensor_features.transpose(1, 2), pair_first)),
    }


class IndexMulOpsTester:
    registry = IndexMulKernels
    # Implementations for the --all-gpu and --all-cpu options of test_speed_env.
    gpu_implementations = ("sparse", "numba", "triton")
    cpu_implementations = ("sparse", "pytorch", "numba")

    def __init__(self, name: str):
        self.indexmul = IndexMulKernels.get_implementation(name).indexmul
        self.name = name

    def check_speed(self, n_repetitions=10, device=torch.device("cpu"), data_size=TEST_LARGE_PARAMS, compare_against="pytorch"):
        """As for :meth:`~hippynn.custom_kernels.env.test_env.EnvOpsTester.check_speed`, with the operations of speed_calls."""
        comparison = IndexMulKernels.get_implementation(compare_against).indexmul

        print(f"Repetitions: {n_repetitions}")
        with torch.autograd.no_grad():
            # Warming up by running on data of this specific size
            calls = speed_calls(*get_simulated_tensor_data(**data_size, dtype=torch.float32, device=device))
            for indexmul in (comparison, self.indexmul):
                for op, args in calls.values():
                    op(*args, indexmul=indexmul)
            comparison_timers, timers = (
                [TimerHolder(f"{name}_{label}", device=device) for label in calls] for name in (compare_against, self.name)
            )

            for i in range(n_repetitions):
                print(".", end="", flush=True)
                calls = speed_calls(*get_simulated_tensor_data(**data_size, dtype=torch.float32, device=device))
                for indexmul, holders in ((comparison, comparison_timers), (self.indexmul, timers)):
                    # Each implementation sorts the pairs itself. The first call to use each
                    # index pays for the sort, i.e. envsum for pair_first and featsum for pair_second.
                    clear_pair_cache()
                    for timer, (op, args) in zip(holders, calls.values(), strict=True):
                        with timer.add():
                            op(*args, indexmul=indexmul)
        print()  # Newline to terminate the '...' printing
        return speed_summary(timers, comparison_timers, compare_against)


def main(args=None):
    if args is None:
        args = test_speed_env.parse_args(file="speed_tests_indexmul.json")
    return test_speed_env.main(args, tester_class=IndexMulOpsTester)


if __name__ == "__main__":
    main()
