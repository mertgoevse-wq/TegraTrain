#!/usr/bin/env python3
"""Convert SwitchTrain NX FP32 model weights with the standard SafeTensors container.

The architecture uses the native row-major layout. Matrices that act on hidden
states are stored as [input, output]. Token and learned position embeddings are
stored as [vocab, width] and [context, width]. The remaining tensors are:

  layers.{i}.attn.norm.weight    [width]
  layers.{i}.attn.qkv.weight     [width, 3 * width] (Q, K, V packed in that order)
  layers.{i}.attn.out.weight     [width, width]
  layers.{i}.ffn.norm.weight     [width]
  layers.{i}.ffn.up.weight       [width, hidden]
  layers.{i}.ffn.down.weight     [hidden, width]
  final_norm.weight             [width]
  lm_head.weight                [width, vocab]

Metadata identifies our decoder architecture, dimensions, and position encoding.
The position tensor is retained for native layout parity when rotary encoding
is selected. Import initializes default AdamW and clears training progress.
"""

import argparse
import json
import math
import os
import struct
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

MODEL_MAGIC = b"STNXCKPT"
ARCHITECTURE = "switchtrain-decoder-v1"
MAX_HEADER_BYTES = 1024 * 1024
DEFAULT_WEIGHT_BYTES = 64 * 1024 * 1024
CHUNK_BYTES = 64 * 1024
HEADER = struct.Struct("<8sI6I")
STATE = struct.Struct("<I6f4Q2IfQ")
F32 = struct.Struct("<f")
U32 = struct.Struct("<I")
U64 = struct.Struct("<Q")


@dataclass(frozen=True)
class Config:
    vocab: int
    context: int
    width: int
    heads: int
    hidden: int
    layers: int
    position_encoding: str

    def __post_init__(self):
        if not (
            2 <= self.vocab <= 65536
            and 1 <= self.context <= 2048
            and 1 <= self.width <= 4096
            and 1 <= self.heads <= self.width
            and self.width % self.heads == 0
            and 1 <= self.hidden <= 16384
            and 1 <= self.layers <= 32
        ):
            raise ValueError("Invalid SwitchTrain architecture dimensions")
        if self.position_encoding not in ("absolute", "rotary"):
            raise ValueError("Unknown position encoding")
        if self.position_encoding == "rotary" and (self.width // self.heads) % 2:
            raise ValueError("Rotary position encoding requires even head width")

    def tensors(self):
        width, hidden = self.width, self.hidden
        yield "token_embedding.weight", (self.vocab, width)
        yield "position_embedding.weight", (self.context, width)
        for layer in range(self.layers):
            name = f"layers.{layer}"
            yield f"{name}.attn.norm.weight", (width,)
            yield f"{name}.attn.qkv.weight", (width, 3 * width)
            yield f"{name}.attn.out.weight", (width, width)
            yield f"{name}.ffn.norm.weight", (width,)
            yield f"{name}.ffn.up.weight", (width, hidden)
            yield f"{name}.ffn.down.weight", (hidden, width)
        yield "final_norm.weight", (width,)
        yield "lm_head.weight", (width, self.vocab)

    def dimensions(self):
        return (
            self.vocab,
            self.context,
            self.width,
            self.heads,
            self.hidden,
            self.layers,
        )

    def metadata(self):
        return {
            "architecture": ARCHITECTURE,
            "vocab": str(self.vocab),
            "context": str(self.context),
            "width": str(self.width),
            "heads": str(self.heads),
            "hidden": str(self.hidden),
            "layers": str(self.layers),
            "position_encoding": self.position_encoding,
        }


def exact_read(stream, count):
    result = stream.read(count)
    if len(result) != count:
        raise ValueError("Truncated input")
    return result


def weight_size(config, limit):
    size = sum(math.prod(shape) for _, shape in config.tensors()) * F32.size
    if size > limit:
        raise ValueError(
            f"FP32 weights require {size} bytes, above the {limit}-byte limit"
        )
    return size


def check_floats(data, *, variance=False):
    for (value,) in F32.iter_unpack(data):
        if not math.isfinite(value) or (variance and value < 0):
            raise ValueError(
                "Model contains non-finite values or negative optimizer variance"
            )


def validate_optimizer(fields):
    optimizer, rate, decay, clip, beta1, beta2, epsilon = fields[:7]
    has_loss, loss = fields[-3:-1]
    if not (
        optimizer in range(4)
        and all(
            math.isfinite(value) for value in (rate, decay, clip, beta1, beta2, epsilon)
        )
        and rate > 0
        and decay >= 0
        and clip >= 0
        and 0 <= beta1 < 1
        and 0 <= beta2 < 1
        and epsilon > 0
    ):
        raise ValueError("Invalid optimizer settings")
    if not (
        (has_loss == 0 and loss == 0)
        or (has_loss == 1 and math.isfinite(loss) and loss >= 0)
    ):
        raise ValueError("Invalid validation metric")


def read_native(stream, limit):
    header = exact_read(stream, HEADER.size)
    magic, version, *dimensions = HEADER.unpack(header)
    if magic != MODEL_MAGIC or version not in (1, 2):
        raise ValueError("Unsupported native model checkpoint")
    positions = 0
    if version == 2:
        position_field = exact_read(stream, U32.size)
        (positions,) = U32.unpack(position_field)
        header += position_field
    if positions not in (0, 1):
        raise ValueError("Unknown native position encoding")
    config = Config(*dimensions, ("absolute", "rotary")[positions])
    size = weight_size(config, limit)
    state = exact_read(stream, STATE.size)
    fields = STATE.unpack(state)
    validate_optimizer(fields)
    if fields[-1] != size // F32.size:
        raise ValueError("Native parameter count does not match the architecture")
    if (
        os.fstat(stream.fileno()).st_size
        != len(header) + len(state) + size * 3 + U32.size
    ):
        raise ValueError("Native checkpoint size does not match its header")
    checksum = zlib.crc32(state, zlib.crc32(header))
    weights = exact_read(stream, size)
    check_floats(weights)
    checksum = zlib.crc32(weights, checksum)
    for variance in (False, True):
        for offset in range(0, size, CHUNK_BYTES):
            data = exact_read(stream, min(CHUNK_BYTES, size - offset))
            check_floats(data, variance=variance)
            checksum = zlib.crc32(data, checksum)
    (expected_crc,) = U32.unpack(exact_read(stream, U32.size))
    if checksum != expected_crc or stream.read(1):
        raise ValueError("Native checkpoint CRC or trailing bytes are invalid")
    return config, weights


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate SafeTensors header key: {key}")
        result[key] = value
    return result


def parse_config(metadata):
    if not isinstance(metadata, dict) or not all(
        isinstance(value, str) for value in metadata.values()
    ):
        raise ValueError("SafeTensors architecture metadata must be a string map")
    if metadata.get("architecture") != ARCHITECTURE:
        raise ValueError("Unsupported SafeTensors architecture")
    dimensions = []
    for name in ("vocab", "context", "width", "heads", "hidden", "layers"):
        field = metadata.get(name, "")
        if not (field.isascii() and field.isdecimal() and len(field) <= 5):
            raise ValueError(f"Invalid SafeTensors dimension metadata: {name}")
        dimensions.append(int(field))
    return Config(*dimensions, metadata.get("position_encoding", ""))


def read_safetensors(stream, limit):
    (header_size,) = U64.unpack(exact_read(stream, U64.size))
    if not 2 <= header_size <= MAX_HEADER_BYTES:
        raise ValueError("SafeTensors header exceeds the allowed size")
    encoded = exact_read(stream, header_size)
    if encoded[:1] != b"{":
        raise ValueError("SafeTensors header must be a UTF-8 JSON object")
    try:
        header = json.loads(encoded.decode("utf-8"), object_pairs_hook=unique_fields)
    except RecursionError as error:
        raise ValueError("SafeTensors header nesting is too deep") from error
    config = parse_config(header.pop("__metadata__", None))
    weight_bytes = weight_size(config, limit)
    payload_size = os.fstat(stream.fileno()).st_size - U64.size - header_size
    if payload_size != weight_bytes:
        raise ValueError("SafeTensors payload size does not match the architecture")
    expected = dict(config.tensors())
    if header.keys() != expected.keys():
        raise ValueError("SafeTensors tensor names do not match the architecture")
    offsets = []
    for name, shape in expected.items():
        tensor = header[name]
        if not isinstance(tensor, dict) or tensor.keys() != {
            "dtype",
            "shape",
            "data_offsets",
        }:
            raise ValueError(f"Invalid tensor descriptor: {name}")
        actual = tensor["shape"]
        if not (
            tensor["dtype"] == "F32"
            and isinstance(actual, list)
            and all(type(value) is int for value in actual)
            and tuple(actual) == shape
        ):
            raise ValueError(f"Expected native FP32 tensor shape: {name}")
        region = tensor["data_offsets"]
        if not (
            isinstance(region, list)
            and len(region) == 2
            and all(type(value) is int for value in region)
            and 0 <= region[0] < region[1] <= payload_size
            and region[1] - region[0] == math.prod(shape) * F32.size
        ):
            raise ValueError(f"Invalid tensor offsets: {name}")
        offsets.append(tuple(region))
    previous_end = 0
    for begin, end in sorted(offsets):
        if begin != previous_end:
            raise ValueError("SafeTensors payload has a hole or overlapping tensors")
        previous_end = end
    if previous_end != payload_size:
        raise ValueError("SafeTensors payload has unreferenced data")
    payload = exact_read(stream, weight_bytes)
    if stream.read(1):
        raise ValueError("Unexpected trailing SafeTensors payload bytes")
    check_floats(payload)
    return config, payload, offsets


@contextmanager
def new_output(destination):
    destination = Path(destination)
    stream = destination.open("xb")
    try:
        with stream:
            yield stream
    except BaseException:
        try:
            destination.unlink()
        except OSError:
            pass
        raise


def export_checkpoint(source, destination, max_weight_bytes=DEFAULT_WEIGHT_BYTES):
    """Write native FP32 model weights to a new SafeTensors file."""
    with Path(source).open("rb") as stream:
        config, weights = read_native(stream, max_weight_bytes)
    header = {"__metadata__": config.metadata()}
    offset = 0
    for name, shape in config.tensors():
        end = offset + math.prod(shape) * F32.size
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": (offset, end)}
        offset = end
    encoded = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    encoded += b" " * (-len(encoded) % 8)
    with new_output(destination) as stream:
        stream.write(U64.pack(len(encoded)))
        stream.write(encoded)
        stream.write(weights)


def import_checkpoint(source, destination, max_weight_bytes=DEFAULT_WEIGHT_BYTES):
    """Write a new native checkpoint with imported weights and a fresh AdamW state."""
    with Path(source).open("rb") as stream:
        config, weights, offsets = read_safetensors(stream, max_weight_bytes)
    rotary = config.position_encoding == "rotary"
    prefix = HEADER.pack(MODEL_MAGIC, 2 if rotary else 1, *config.dimensions())
    if rotary:
        prefix += U32.pack(1)
    prefix += STATE.pack(
        3,
        0.003,
        0.0,
        1.0,
        0.9,
        0.999,
        1e-8,
        0,
        0,
        0,
        0,
        1,
        0,
        0.0,
        len(weights) // F32.size,
    )
    checksum = zlib.crc32(prefix)
    view = memoryview(weights)
    zeros = bytes(CHUNK_BYTES)
    with new_output(destination) as stream:
        stream.write(prefix)
        for begin, end in offsets:
            tensor = view[begin:end]
            stream.write(tensor)
            checksum = zlib.crc32(tensor, checksum)
        for offset in range(0, len(weights) * 2, CHUNK_BYTES):
            block = zeros[: min(CHUNK_BYTES, len(weights) * 2 - offset)]
            stream.write(block)
            checksum = zlib.crc32(block, checksum)
        stream.write(U32.pack(checksum))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("command", choices=("export", "import"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--max-weight-mib", type=int, default=64)
    args = parser.parse_args()
    if args.max_weight_mib < 1:
        parser.error("--max-weight-mib must be positive")
    action = export_checkpoint if args.command == "export" else import_checkpoint
    try:
        action(args.source, args.destination, args.max_weight_mib * 1024 * 1024)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
