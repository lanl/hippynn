"""
Metal implementation of indexmul for Apple GPUs, using ``torch.mps.compile_shader``.

We follow the triton implementation in dividing each row of the output among
the threads, so that each element is written by one thread and we don't need
atomic adds. For sums over neighbors, e.g. envsum, we sort the pairs according
to gamma and loop over the neighbors of each atom. For sums such as sensesum we
have one result for each pair and no loop over neighbors.

There are two kernels, which we choose between in python according to the
layout of the inputs, much as triton chooses a tile shape::

    parallel for row, SIMD group in the output grid:
        for each block of 32 pairs in order[starts[row]:starts[row + 1]]:
            each lane looks up the rows of X and Z for one pair
            for each pair in the block:
                share its rows with the other lanes using simd_shuffle
                indexmul_lanes:   each thread adds the products for BU values of u
                                  and one combination of v and c, summing over k
                indexmul_split_k: each group of S lanes computes one output,
                                  each lane summing over every S-th value of k
        indexmul_split_k: add up each group of S lanes using simd_shuffle_xor
        store the result

The first kernel corresponds to a triton tile of BU values of u by one value of
v and c, so a thread loads each element of Z once for BU products. The second
follows triton's tiles of several outputs by a block of k, for when K is long,
as in sensesum and featsum. Sharing the lookups means
each lane loads the indices of only one pair in each block of 32, rather than
every lane loading the indices of every pair.

We pass in the strides of the inputs rather than making contiguous copies,
since the backwards pass gives us transposed views of the same tensors. As in
triton, we use 32-bit offsets unless the inputs are too large. Metal has no
double precision, so we support single and half precision and bfloat16,
accumulating in single precision.
"""

from functools import partial

import torch

from ..indexmul_operations import envsum as indexmul_envsum
from ..indexmul_operations import featsum as indexmul_featsum
from ..indexmul_operations import sensesum as indexmul_sensesum
from ..registry import IndexMulKernels, MessagePassingKernels, TensorMessagePassingKernels
from ..tensor_env.tensor_env_pytorch import tensor_envsum
from ..utils import csr_pointers_cached
from .autograd_wrapper import _empty_output, wrap_indexmul
from .indexmul_pytorch import indexmul as pytorch_indexmul

try:
    from .indexmul_numba import numba_indexmul as cpu_indexmul
except ImportError:
    try:
        from .indexmul_sparse import sparse_indexmul as cpu_indexmul
    except ImportError:
        cpu_indexmul = None  # Use dense pytorch on the CPU.


# Bits of the flags argument saying which index tensors were given.
_HAS_ALPHA, _HAS_BETA, _HAS_GAMMA = 1, 2, 4

_LANES = 32  # Threads in a SIMD group on Apple GPUs. We check this after compiling.
_BLOCK_U = (1, 2, 4, 8, 16)  # Values of u per thread in indexmul_lanes.
_SPLIT_K = (2, 4, 8, 16, 32)  # Lanes per output in indexmul_split_k.
_MAX_GROUP = 256  # Threads per threadgroup.
_MAX_ROWS = 2**31  # Rows of the output per launch, within the 32-bit grid.

_SOURCE = """
#include <metal_stdlib>
using namespace metal;

constant constexpr int LANES = 32;

// simd_shuffle does not take 64-bit integers, so we move them as pairs of 32-bit integers.
inline int share(int value, ushort lane) { return simd_shuffle(value, lane); }
inline long share(long value, ushort lane) { return as_type<long>(simd_shuffle(as_type<int2>(value), lane)); }

template <typename I>
inline I smaller(I a, I b) { return a < b ? a : b; }

// Finds the offsets of the rows of X and Z for one pair. Lanes past the end of the
// neighbor list get offset zero, which is always in bounds, but don't use it.
template <typename I>
inline void lookup_rows(
    long edge, long stop, long flags, device const long* alpha, device const long* beta, device const long* order,
    I sx, I sz, thread I& x_row, thread I& z_row) {
    x_row = z_row = 0;
    if (edge < stop) {
        const long p = (flags & 4) ? order[edge] : edge;
        x_row = I((flags & 1) ? alpha[p] : p) * sx;
        z_row = I((flags & 2) ? beta[p] : p) * sz;
    }
}

// The pairs contributing to one row of the output. If gamma is None, the row is
// the pair number. If an atom has no neighbors, start == stop and we store zero.
inline long first_pair(device const long* starts, long row, long flags) { return (flags & 4) ? starts[row] : row; }
inline long last_pair(device const long* starts, long row, long flags) { return (flags & 4) ? starts[row + 1] : row + 1; }

// sizes holds U, W = V * C, C, K and the first row for this launch.
// strides holds the four strides of X followed by the four strides of Z.
template <typename T, typename I, int BU>
kernel void indexmul_lanes(
    device T* y [[buffer(0)]],
    device const T* x [[buffer(1)]],
    device const T* z [[buffer(2)]],
    device const long* alpha [[buffer(3)]],
    device const long* beta [[buffer(4)]],
    device const long* starts [[buffer(5)]],
    device const long* order [[buffer(6)]],
    constant long* sizes [[buffer(7)]],
    constant long* strides [[buffer(8)]],
    constant long& flags [[buffer(9)]],
    uint2 position [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const I U = I(sizes[0]), W = I(sizes[1]), C = I(sizes[2]), K = I(sizes[3]);
    const I SX0 = I(strides[0]), SX1 = I(strides[1]), SX2 = I(strides[2]), SX3 = I(strides[3]);
    const I SZ0 = I(strides[4]), SZ1 = I(strides[5]), SZ2 = I(strides[6]), SZ3 = I(strides[7]);
    const long row = sizes[4] + position.y;

    // We number the threads in each row as if they were a (ceil(U/BU), W) array, with
    // w varying fastest, so that neighboring lanes read neighboring elements of Z.
    // The grid is padded to whole SIMD groups, since every lane takes part in the
    // shuffles. Threads past the end read valid elements but store nothing.
    const I n_threads = (U + BU - 1) / BU * W;
    const bool active = I(position.x) < n_threads;
    const I q = smaller(I(position.x), n_threads - 1);
    const I w = q % W, u0 = q / W * BU;
    const I c = w % C, v = w / C;
    I x_offsets[BU];
    for (int i = 0; i < BU; ++i) {
        x_offsets[i] = smaller(u0 + i, U - 1) * SX1 + c * SX2;
    }
    const I z_offset = v * SZ1 + c * SZ2;

    float acc[BU] = {};
    const long start = first_pair(starts, row, flags), stop = last_pair(starts, row, flags);
    for (long block = start; block < stop; block += LANES) {
        I x_row, z_row;
        lookup_rows(block + lane, stop, flags, alpha, beta, order, SX0, SZ0, x_row, z_row);
        const int count = int(smaller(stop - block, long(LANES)));
        for (int j = 0; j < count; ++j) {
            device const T* xx = x + share(x_row, j);
            device const T* zz = z + share(z_row, j) + z_offset;
            for (I k = 0; k < K; ++k) {
                const float zk = float(zz[k * SZ3]);
                for (int i = 0; i < BU; ++i) {
                    acc[i] += float(xx[x_offsets[i] + k * SX3]) * zk;
                }
            }
        }
    }

    // Y is contiguous, with c varying fastest.
    if (active) {
        device T* out = y + row * long(U) * long(W) + w;
        for (int i = 0; i < BU; ++i) {
            if (u0 + i < U) {
                out[long(u0 + i) * long(W)] = T(acc[i]);
            }
        }
    }
}

template <typename T, typename I, int S>
kernel void indexmul_split_k(
    device T* y [[buffer(0)]],
    device const T* x [[buffer(1)]],
    device const T* z [[buffer(2)]],
    device const long* alpha [[buffer(3)]],
    device const long* beta [[buffer(4)]],
    device const long* starts [[buffer(5)]],
    device const long* order [[buffer(6)]],
    constant long* sizes [[buffer(7)]],
    constant long* strides [[buffer(8)]],
    constant long& flags [[buffer(9)]],
    uint2 position [[thread_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
    const I U = I(sizes[0]), W = I(sizes[1]), C = I(sizes[2]), K = I(sizes[3]);
    const I SX0 = I(strides[0]), SX1 = I(strides[1]), SX2 = I(strides[2]), SX3 = I(strides[3]);
    const I SZ0 = I(strides[4]), SZ1 = I(strides[5]), SZ2 = I(strides[6]), SZ3 = I(strides[7]);
    const long row = sizes[4] + position.y;

    // Each group of S lanes computes one element (u, w) of the row, so a SIMD group
    // computes LANES / S elements, like a triton tile of LANES / S by S values of k.
    const I n_outputs = U * W;
    const ushort part = lane % S;
    const bool active = I(position.x / S) < n_outputs;
    const I o = smaller(I(position.x / S), n_outputs - 1);
    const I u = o / W, w = o % W;
    const I c = w % C, v = w / C;
    const I x_offset = u * SX1 + c * SX2, z_offset = v * SZ1 + c * SZ2;

    float acc = 0;
    const long start = first_pair(starts, row, flags), stop = last_pair(starts, row, flags);
    for (long block = start; block < stop; block += LANES) {
        I x_row, z_row;
        lookup_rows(block + lane, stop, flags, alpha, beta, order, SX0, SZ0, x_row, z_row);
        const int count = int(smaller(stop - block, long(LANES)));
        for (int j = 0; j < count; ++j) {
            device const T* xx = x + share(x_row, j) + x_offset;
            device const T* zz = z + share(z_row, j) + z_offset;
            for (I k = part; k < K; k += S) {
                acc += float(xx[k * SX3]) * float(zz[k * SZ3]);
            }
        }
    }
    // Add up the S lanes for each element. The exchanges stay within each group of S lanes.
    for (ushort offset = S / 2; offset > 0; offset /= 2) {
        acc += simd_shuffle_xor(acc, offset);
    }
    if (active && part == 0) {
        y[row * long(n_outputs) + o] = T(acc);
    }
}
"""


def _instantiations():
    """Explicit instantiations of the kernels for each floating point type, offset type and block size."""
    lines = []
    for value in ("float", "half", "bfloat"):
        signature = (
            f"device {value}*, device const {value}*, device const {value}*, device const long*, device const long*, "
            "device const long*, device const long*, constant long*, constant long*, constant long&, uint2, ushort"
        )
        if value == "bfloat":
            lines.append("#if __METAL_VERSION__ >= 310  // bfloat requires Metal 3.1.")
        for offset in ("int", "long"):
            for bu in _BLOCK_U:
                name = f"indexmul_lanes_{value}_{offset}_{bu}"
                lines.append(f'template [[host_name("{name}")]] kernel void indexmul_lanes<{value}, {offset}, {bu}>({signature});')
            for s in _SPLIT_K:
                name = f"indexmul_split_k_{value}_{offset}_{s}"
                lines.append(f'template [[host_name("{name}")]] kernel void indexmul_split_k<{value}, {offset}, {s}>({signature});')
        if value == "bfloat":
            lines.append("#endif")
    return "\n".join(lines)


# Compile when the module is imported so that any errors go through the usual import warning.
# Without an Apple GPU, e.g. when building the documentation, there is nothing to compile.
_library = torch.mps.compile_shader(_SOURCE + _instantiations()) if torch.backends.mps.is_available() else None

_VALUE_TYPES = {torch.float32: "float", torch.float16: "half", torch.bfloat16: "bfloat"}
_SUPPORTED = {dtype for dtype, value in _VALUE_TYPES.items() if hasattr(_library, f"indexmul_lanes_{value}_int_1")}

if _library is not None and _library.indexmul_lanes_float_int_1.thread_execution_width != _LANES:
    raise ImportError(f"The mps indexmul kernels require SIMD groups of {_LANES} threads.")


def _choose_kernel(x, z, u, w):
    """
    Chooses a kernel based on the layout of the inputs, as triton chooses a tile shape.

    :param x: (Nx, U, C, K) floating point tensor
    :param z: (Nz, V, C, K) floating point tensor
    :param u: number of values of u in each row of the output
    :param w: number of combinations of v and c in each row of the output
    :return: kernel name, ``"lanes"`` or ``"split_k"``, and the number of values of u
        per thread or the number of lanes per output, respectively
    """
    # Note (Dec 2026): we chose these rules by timing every kernel for each operation of
    # test_speed_indexmul at the large, mega, ultra and giga sizes on an Apple GPU. They
    # were within 10% of the fastest kernel in each case. For shorter sums over k, it was
    # faster for each thread to sum over k by itself.
    k = x.shape[3]
    if k >= 64:
        if x.stride(3) == 1 and z.stride(3) == 1:
            # When k varies fastest in both inputs, as in sensesum, the lanes read consecutive
            # elements. There are few outputs in each row, so we use enough lanes for each
            # output to fill a SIMD group, but at least one for each 128 values of k.
            lanes = max(2, _round_down(max(1, _LANES // (u * w))), _round_up(-(-k // 128)))
        else:
            # Otherwise, as in featsum, leave each lane about 16 values of k.
            lanes = _round_down(k // 16)
        return "split_k", min(_LANES, lanes)
    # Each thread computes several values of u for each element of Z that it loads. With
    # few values of w, as in the gradients of angsum, fewer values of u were faster. We
    # use 16 values of u only if that pads u by less than a quarter.
    if w < 16:
        most = 4
    elif u % 16 == 0 or u >= 64:
        most = 16
    else:
        most = 8
    return "lanes", min(most, _round_up(u))


def _round_down(n):
    """The largest power of two no greater than n."""
    return 1 << (n.bit_length() - 1)


def _round_up(n):
    """The smallest power of two no less than n."""
    return 1 << (n - 1).bit_length()


def _offset_type(*tensors):
    """Use 32-bit offsets if we can reach every element of every tensor with them."""
    reach = max(sum((n - 1) * s for n, s in zip(t.shape, t.stride(), strict=True)) for t in tensors)
    return "int" if reach < 2**31 else "long"


def mps_indexmul(x, z, alpha, beta, gamma, output_size):
    if x.dtype not in _SUPPORTED:
        return pytorch_indexmul(x, z, alpha, beta, gamma, output_size)
    y = _empty_output(x, z, alpha, beta, gamma, output_size)
    if not x.numel() or not z.numel() or not y.numel() or (gamma is not None and not len(gamma)):
        return y.zero_()
    rows, u, v, c = y.shape
    w = v * c

    # Use a placeholder for any missing index tensor. The flags tell the kernel not to read it.
    # We read all indices as 64-bit integers, so convert int32 indices here.
    placeholder = torch.zeros(1, dtype=torch.int64, device=x.device)
    flags = 0
    if alpha is not None:
        alpha = alpha.long()
        flags |= _HAS_ALPHA
    if beta is not None:
        beta = beta.long()
        flags |= _HAS_BETA
    if gamma is not None:
        order, _, starts = csr_pointers_cached(gamma, rows)
        flags |= _HAS_GAMMA
    else:
        order = starts = placeholder

    name, block = _choose_kernel(x, z, u, w)
    value, offset = _VALUE_TYPES[x.dtype], _offset_type(x, z, y)
    kernel = getattr(_library, f"indexmul_{name}_{value}_{offset}_{block}")
    per_row = u * w * block if name == "split_k" else -(-u // block) * w
    # Each threadgroup works on one row. Pad the row to a whole number of groups.
    group = min(_MAX_GROUP, -(-per_row // _LANES) * _LANES)
    width = -(-per_row // group) * group

    # The stride along an axis of length one is immaterial.
    strides = [operand.stride(axis) if size > 1 else 0 for operand in (x, z) for axis, size in enumerate(operand.shape)]
    for first in range(0, rows, _MAX_ROWS):
        kernel(
            y,
            x,
            z,
            placeholder if alpha is None else alpha,
            placeholder if beta is None else beta,
            starts,
            order,
            [u, w, c, x.shape[3], first],
            strides,
            flags,
            threads=(width, min(_MAX_ROWS, rows - first)),
            group_size=(group, 1),
        )
    return y


indexmul = wrap_indexmul("mps", cpu=cpu_indexmul, mps=mps_indexmul)
mps_indexmul_kernels = IndexMulKernels("mps", indexmul)

# Select the mps implementation here, independently of USE_INDEXMUL_KERNELS.
# The numba environment sums assume that any other device is a CUDA GPU, so
# these are what we recommend for the environment sums on Apple GPUs.
mps_envsum = partial(indexmul_envsum, indexmul=indexmul)
mps_sensesum = partial(indexmul_sensesum, indexmul=indexmul)
mps_featsum = partial(indexmul_featsum, indexmul=indexmul)
mps_indexmul_env_kernels = MessagePassingKernels("mps_indexmul", mps_envsum, mps_sensesum, mps_featsum, wrap=False)
mps_indexmul_tensor_kernels = TensorMessagePassingKernels("mps_indexmul", partial(tensor_envsum, envsum=mps_envsum))
