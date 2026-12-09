#!/usr/bin/env python3
"""Byte-level BPE tokenizer for SwitchTrain NX corpora.

Trains deterministic byte-pair merges over fixed files, never merges across
file boundaries, and encodes arbitrary byte strings back to token ids. The
first 256 vocabulary entries are the raw bytes 0..255; every merge appends
one token. The JSON model is portable between host tools and the console.

CLI:
    python3 tools/byte_bpe.py train model.json corpus.txt --vocab-size 512
    python3 tools/byte_bpe.py compare model.json corpus.txt
    python3 tools/byte_bpe.py encode model.json corpus.txt > tokens.json
    python3 tools/byte_bpe.py decode model.json tokens.json > output.bin
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

FORMAT = "switchtrain-byte-bpe"
VERSION = 1


class ByteBpe:
    """Deterministic byte-level BPE with an explicit merge table."""

    def __init__(self, merges):
        normalized = []
        for merge in merges:
            if isinstance(merge, bool) or not isinstance(merge, (tuple, list)) or len(merge) != 2:
                raise ValueError("each merge must be a pair of token ids")
            left, right = merge
            if (
                isinstance(left, bool)
                or isinstance(right, bool)
                or not isinstance(left, int)
                or not isinstance(right, int)
            ):
                raise ValueError("token ids must be integers")
            limit = 256 + len(normalized)
            if not 0 <= left < limit or not 0 <= right < limit:
                raise ValueError("merge references a token that does not exist yet")
            pair = (left, right)
            if pair in normalized:
                raise ValueError("duplicate merge")
            normalized.append(pair)
        self._merges = tuple(normalized)
        self._ranks = {pair: rank for rank, pair in enumerate(self._merges)}
        self._tokens = [bytes([byte]) for byte in range(256)]
        for left, right in self._merges:
            self._tokens.append(self._tokens[left] + self._tokens[right])

    @property
    def merges(self):
        return self._merges

    @property
    def vocabulary(self):
        return tuple(self._tokens)

    @classmethod
    def train(cls, files, vocab_size, min_frequency=2):
        if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")
        if isinstance(min_frequency, bool) or not isinstance(min_frequency, int) or min_frequency < 1:
            raise ValueError("min_frequency must be a positive integer")
        merges = []
        rank = {}
        while len(merges) + 256 < vocab_size:
            counts = Counter()
            for data in files:
                symbols = cls._encode_with(data, rank)
                for first, second in zip(symbols, symbols[1:]):
                    counts[(first, second)] += 1
            best = None
            for pair, count in counts.items():
                if count < min_frequency:
                    continue
                # Lowest count wins nothing; prefer highest count, break ties by
                # earliest merge rank of the pair members for reproducibility.
                key = (-count, pair)
                if best is None or key < best:
                    best = key
            if best is None:
                break
            pair = best[1]
            rank[pair] = len(merges)
            merges.append(pair)
        return cls(merges)

    @staticmethod
    def _encode_with(data, rank):
        symbols = list(data)
        while len(symbols) > 1:
            best = None
            for index, pair in enumerate(zip(symbols, symbols[1:])):
                position = rank.get(pair)
                if position is not None and (best is None or position < best[1]):
                    best = (index, position)
            if best is None:
                break
            index = best[0]
            symbols[index : index + 2] = [256 + best[1]]
        return symbols

    def encode(self, data):
        if isinstance(data, str):
            raise ValueError("encode expects bytes, not str")
        if isinstance(data, (bytes, bytearray, memoryview)):
            data = bytes(data)
        else:
            raise ValueError("encode expects bytes")
        return self._encode_with(data, self._ranks)

    def decode(self, tokens):
        result = bytearray()
        for token in tokens:
            if isinstance(token, bool) or not isinstance(token, int):
                raise ValueError("token ids must be integers")
            if not 0 <= token < len(self._tokens):
                raise ValueError("unknown token id " + str(token))
            result += self._tokens[token]
        return bytes(result)

    def to_json(self):
        return json.dumps(
            {"format": FORMAT, "version": VERSION, "merges": [list(pair) for pair in self._merges]},
            separators=(",", ":"),
        )

    @classmethod
    def from_json(cls, text):
        try:
            model = json.loads(text)
        except (TypeError, json.JSONDecodeError) as error:
            raise ValueError("invalid tokenizer JSON") from error
        if not isinstance(model, dict) or model.get("format") != FORMAT:
            raise ValueError("unknown tokenizer format")
        version = model.get("version")
        if isinstance(version, bool) or not isinstance(version, int) or version != VERSION:
            raise ValueError("unsupported tokenizer version")
        merges = model.get("merges")
        if not isinstance(merges, list) or any(
            not isinstance(pair, list)
            or len(pair) != 2
            or any(isinstance(id, bool) or not isinstance(id, int) for id in pair)
            for pair in merges
        ):
            raise ValueError("merges must be pairs of integers")
        return cls(tuple(tuple(pair) for pair in merges))


def _read_bytes(path):
    return Path(path).read_bytes()


def _load_model(path):
    return ByteBpe.from_json(Path(path).read_text(encoding="utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Byte BPE tokenizer tool")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train")
    train.add_argument("model")
    train.add_argument("source")
    train.add_argument("--vocab-size", type=int, required=True)
    train.add_argument("--min-frequency", type=int, default=2)

    for name in ("compare", "encode"):
        command = commands.add_parser(name)
        command.add_argument("model")
        command.add_argument("source")

    decode = commands.add_parser("decode")
    decode.add_argument("model")
    decode.add_argument("tokens")

    arguments = parser.parse_args(argv)
    if arguments.command == "train":
        destination = Path(arguments.model)
        if destination.exists():
            print(f"refusing to overwrite {destination}", file=sys.stderr)
            return 1
        tokenizer = ByteBpe.train(
            [_read_bytes(arguments.source)],
            arguments.vocab_size,
            max(arguments.min_frequency, 1),
        )
        destination.write_text(tokenizer.to_json(), encoding="utf-8")
        return 0
    if arguments.command == "compare":
        tokenizer = _load_model(arguments.model)
        data = _read_bytes(arguments.source)
        encoded = tokenizer.encode(data)
        print(
            json.dumps(
                {
                    "files": [
                        {
                            "path": str(arguments.source),
                            "byte_tokens": len(data),
                            "bpe_tokens": len(encoded),
                        }
                    ]
                }
            )
        )
        return 0
    if arguments.command == "encode":
        tokenizer = _load_model(arguments.model)
        data = _read_bytes(arguments.source)
        print(json.dumps(tokenizer.encode(data)))
        return 0
    tokenizer = _load_model(arguments.model)
    tokens = json.loads(Path(arguments.tokens).read_text(encoding="utf-8"))
    sys.stdout.buffer.write(tokenizer.decode(tokens))
    return 0


if __name__ == "__main__":
    sys.exit(main())
