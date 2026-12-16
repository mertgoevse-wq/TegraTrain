# Architecture

`src/train.cpp` implements the portable FP32 training core, including learnable token and absolute position embeddings, pre-normalized transformer blocks, causal multi-head self-attention, GELU MLPs, residual streams, a language-model logits projection and cross-entropy. Backward propagation follows the same architecture and computes real gradients for the supported training paths. The core accepts next-token sequences and exposes loss and greedy generation to front ends.

`st::LinearBackend` accepts contiguous FP32 row-major operands. On Switch `src/deko.cpp` implements `Y = XW`, `dX = dY Wᵀ` and `dW = Xᵀ dY` using a single tiled shader configured with transpose bits. The backend reuses one bounded shared-memory staging allocation and waits for each submission before reading results. The model recomputes outputs on CPU when a backend declines an operation. Attention, normalization, activation, reductions and optimizer updates run on CPU. For GPU enablement, the RomFS shader must parse and a scalar comparison must pass for all three products on uneven dimensions.

`switch/source` holds the libnx application and its native control and rendering logic. The application builds a bounded byte-token dataset window, records live metrics, and advances work in discrete steps so it can observe lifecycle changes between updates. The checkpoint layer tracks dataset identity and training position across sessions.

## Checkpoint v1

The little-endian `.stnx` file starts with `STNXCKPT` and a `u32` version. It stores six `u32` dimensions in the order vocabulary, context, width, heads, hidden width and layers. Then come the `u32` optimizer ID and six FP32 optimizer fields in the order learning rate, decay, clip norm, beta 1, beta 2 and epsilon. The training step, epoch, dataset position and dataset identity are `u64`. RNG state and validation-presence flag are `u32`, followed by the FP32 validation loss and a `u64` parameter count. The weights and the two optimizer state arrays use FP32, followed by a standard CRC-32 of preceding bytes. The byte-token vocabulary is implicit in this format's native model architecture.

The writer uses a same-directory temporary file, syncs its contents, then publishes it by rename. When Horizon refuses to replace an existing destination, the writer rotates the prior checkpoint to `.prev` and publishes the synchronized new file. The reader can recover the prior snapshot if the primary is lost or corrupt. File size, format, parameter dimensions, allocation budget, optimizer options and finite state are validated during loading.

## Adapter v1

The little-endian `.stna` format uses `STNXLORA`, a `u32` version and a `u64` FNV-1a fingerprint of the six base dimensions and base FP32 weights. Then come `u32` rank, FP32 alpha, `u32` projection ID and `u32` layer. Projection IDs `0` through `4` correspond to QKV, attention output, feed-forward expansion, feed-forward contraction and vocabulary head. The optimizer, cursor, adapter parameter arrays and CRC-32 follow the base checkpoint conventions. Given the exact base model, the module trains `Y = XW + (alpha/rank) × (XA)B` and updates only the two factor matrices.
