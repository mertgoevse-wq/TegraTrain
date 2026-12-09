import importlib.util
import json
import os
import struct
import subprocess
import tempfile
import unittest
import zlib
from pathlib import Path

from tools.native_safetensors import export_checkpoint, import_checkpoint

MODEL_MAGIC = b"STNXCKPT"
CONFIG = (9, 4, 4, 2, 6, 2)
# Match the native flat order, with sentinel values distinguishable at each boundary.
SHAPES = (
    (9, 4),
    (4, 4),
    (4,),
    (4, 12),
    (4, 4),
    (4,),
    (4, 6),
    (6, 4),
    (4,),
    (4, 12),
    (4, 4),
    (4,),
    (4, 6),
    (6, 4),
    (4,),
    (4, 9),
)


def element_count(shape):
    return shape[0] * (shape[1] if len(shape) == 2 else 1)


COUNT = sum(map(element_count, SHAPES))


def checkpoint_fixture(version, weights, step=73):
    config = struct.pack("<6I", *CONFIG)
    if version == 2:
        config += struct.pack("<I", 1)
    prefix = MODEL_MAGIC + struct.pack("<I", version) + config
    fields = struct.pack(
        "<I6f4Q2IfQ",
        3,
        0.02,
        0.05,
        0.5,
        0.8,
        0.97,
        1e-6,
        step,
        5,
        8,
        1123,
        19,
        1,
        0.75,
        COUNT,
    )
    optimizer = struct.pack(f"<{2 * COUNT}f", *([0.25] * (2 * COUNT)))
    body = prefix + fields + weights + optimizer
    return body + struct.pack("<I", zlib.crc32(body))


def safe_parts(path):
    raw = path.read_bytes()
    (length,) = struct.unpack_from("<Q", raw)
    return json.loads(raw[8 : 8 + length]), raw[8 + length :]


def write_safe(path, header, payload):
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


class SafeTensorsTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.checkpoint = self.root / "model.stnx"
        self.safetensors = self.root / "model.safetensors"
        self.reimported = self.root / "reimported.stnx"
        self.weights = struct.pack(
            f"<{COUNT}f", *[(-1) ** index * index / 16 for index in range(COUNT)]
        )

    def test_round_trip_has_native_shapes_and_exact_weights(self):
        for version in (1, 2):
            with self.subTest(version=version):
                self.checkpoint.write_bytes(checkpoint_fixture(version, self.weights))
                export_checkpoint(self.checkpoint, self.safetensors)
                header, payload = safe_parts(self.safetensors)
                metadata = header.pop("__metadata__")
                self.assertEqual(metadata["architecture"], "switchtrain-decoder-v1")
                self.assertEqual(
                    metadata["position_encoding"], ("absolute", "rotary")[version - 1]
                )
                self.assertEqual(header["token_embedding.weight"]["shape"], [9, 4])
                self.assertEqual(header["layers.1.attn.qkv.weight"]["shape"], [4, 12])
                self.assertEqual(header["layers.0.ffn.down.weight"]["shape"], [6, 4])
                self.assertEqual(header["lm_head.weight"]["shape"], [4, 9])
                self.assertEqual(
                    [desc["shape"] for desc in header.values()], list(map(list, SHAPES))
                )
                self.assertEqual(payload, self.weights)

                import_checkpoint(self.safetensors, self.reimported)
                restored = self.reimported.read_bytes()
                config_end = 12 + 6 * 4 + (version == 2) * 4
                weight_offset = config_end + struct.calcsize("<I6f4Q2IfQ")
                self.assertEqual(
                    restored[:config_end], self.checkpoint.read_bytes()[:config_end]
                )
                optimizer, rate, decay, clip, beta1, beta2, epsilon = (
                    struct.unpack_from("<I6f", restored, config_end)
                )
                self.assertEqual(optimizer, 3)
                for actual, expected in zip(
                    (rate, decay, clip, beta1, beta2, epsilon),
                    (0.003, 0.0, 1.0, 0.9, 0.999, 1e-8),
                ):
                    self.assertAlmostEqual(actual, expected)
                step, epoch, position, dataset_id, random, valid, loss, count = (
                    struct.unpack_from("<4Q2IfQ", restored, config_end + 28)
                )
                self.assertEqual(
                    (step, epoch, position, dataset_id, random, valid, loss, count),
                    (0, 0, 0, 0, 1, 0, 0.0, COUNT),
                )
                self.assertEqual(
                    restored[weight_offset : weight_offset + COUNT * 4], self.weights
                )
                self.assertEqual(
                    restored[weight_offset + COUNT * 4 : -4], bytes(COUNT * 8)
                )
                self.assertEqual(
                    struct.unpack_from("<I", restored, len(restored) - 4)[0],
                    zlib.crc32(restored[:-4]),
                )
                self.safetensors.unlink()
                self.reimported.unlink()

    def test_import_respects_payload_offsets_independent_of_tensor_order(self):
        self.checkpoint.write_bytes(checkpoint_fixture(1, self.weights))
        export_checkpoint(self.checkpoint, self.safetensors)
        header, payload = safe_parts(self.safetensors)
        metadata = header.pop("__metadata__")
        reordered = {"__metadata__": metadata}
        chunks = bytearray()
        for name, descriptor in reversed(list(header.items())):
            begin, end = descriptor["data_offsets"]
            reordered[name] = dict(
                descriptor, data_offsets=[len(chunks), len(chunks) + end - begin]
            )
            chunks += payload[begin:end]
        write_safe(self.safetensors, reordered, chunks)
        import_checkpoint(self.safetensors, self.reimported)
        self.assertEqual(
            self.reimported.read_bytes()[116 : 116 + 4 * COUNT], self.weights
        )

    @unittest.skipUnless(
        importlib.util.find_spec("safetensors"), "safetensors is optional"
    )
    def test_official_safetensors_reader_accepts_exports(self):
        from safetensors import safe_open

        self.checkpoint.write_bytes(checkpoint_fixture(1, self.weights))
        export_checkpoint(self.checkpoint, self.safetensors)
        with safe_open(self.safetensors, framework="numpy") as archive:
            self.assertEqual(
                archive.get_slice("layers.1.attn.qkv.weight").get_shape(), [4, 12]
            )
            self.assertEqual(
                archive.metadata()["architecture"], "switchtrain-decoder-v1"
            )

    def test_rejects_bad_native_file_and_does_not_replace_output(self):
        data = bytearray(checkpoint_fixture(1, self.weights))
        data[-8] ^= 1
        self.checkpoint.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "CRC"):
            export_checkpoint(self.checkpoint, self.safetensors)
        self.assertFalse(self.safetensors.exists())

        self.checkpoint.write_bytes(checkpoint_fixture(1, self.weights))
        self.safetensors.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            export_checkpoint(self.checkpoint, self.safetensors)
        self.assertEqual(self.safetensors.read_bytes(), b"existing")

    def test_rejects_invalid_offsets_nonfinite_values_and_other_architectures(self):
        self.checkpoint.write_bytes(checkpoint_fixture(1, self.weights))
        export_checkpoint(self.checkpoint, self.safetensors)
        header, payload = safe_parts(self.safetensors)
        head = header["token_embedding.weight"]
        head["data_offsets"][0] += 4
        write_safe(self.safetensors, header, payload)
        with self.assertRaises(ValueError):
            import_checkpoint(self.safetensors, self.reimported)
        self.assertFalse(self.reimported.exists())
        head["data_offsets"][0] -= 4
        write_safe(
            self.safetensors, header, struct.pack("<f", float("nan")) + payload[4:]
        )
        with self.assertRaisesRegex(ValueError, "non-finite"):
            import_checkpoint(self.safetensors, self.reimported)
        self.assertFalse(self.reimported.exists())
        header["__metadata__"]["architecture"] = "some-other-mode"
        write_safe(self.safetensors, header, payload)
        with self.assertRaisesRegex(ValueError, "architecture"):
            import_checkpoint(self.safetensors, self.reimported)
        self.assertFalse(self.reimported.exists())

    @unittest.skipUnless(os.environ.get("STNX_CLI"), "STNX_CLI not supplied")
    def test_engine_generates_same_tokens_after_weight_round_trip(self):
        cli = os.environ["STNX_CLI"]
        dataset = self.root / "train.txt"
        dataset.write_text("rail yard at dawn. " * 100, encoding="utf-8")
        subprocess.run(
            [cli, "train", dataset, self.checkpoint, "4", "23"],
            check=True,
            capture_output=True,
        )
        export_checkpoint(self.checkpoint, self.safetensors)
        import_checkpoint(self.safetensors, self.reimported)
        first = subprocess.check_output([cli, "sample", self.checkpoint, "rail", "32"])
        second = subprocess.check_output([cli, "sample", self.reimported, "rail", "32"])
        self.assertEqual(first, second)
        info = subprocess.check_output([cli, "inspect", self.reimported])
        self.assertEqual(json.loads(info)["step"], 0)


if __name__ == "__main__":
    unittest.main()
