import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.byte_bpe import ByteBpe


class ByteBpeTest(unittest.TestCase):
    def test_known_merge_ranks_and_portable_byte_ids(self):
        tokenizer = ByteBpe.train([b"ababab"], vocab_size=260)
        self.assertEqual(tokenizer.merges, ((97, 98), (256, 256)))
        self.assertEqual(tokenizer.encode(b"ababa"), [257, 97])
        self.assertEqual(tokenizer.decode([257, 97]), b"ababa")
        self.assertEqual(tokenizer.encode(b"\x00\xffz"), [0, 255, 122])
        repeated = ByteBpe.train([b"aaaaa"], vocab_size=260)
        self.assertEqual(repeated.encode(b"aaaaa"), [256, 256, 97])

    def test_training_is_deterministic_and_does_not_merge_across_files(self):
        first = ByteBpe.train([b"cdaa", b"x"], vocab_size=257, min_frequency=1)
        second = ByteBpe.train([b"x", b"cdaa"], vocab_size=257, min_frequency=1)
        self.assertEqual(first.merges, ((97, 97),))
        self.assertEqual(first.to_json(), second.to_json())
        boundary = ByteBpe.train([b"a", b"ba"], vocab_size=257, min_frequency=1)
        self.assertEqual(boundary.merges, ((98, 97),))

    def test_model_round_trip_unicode_and_rejections(self):
        source = "Züge fahren. 駅から出る。".encode()
        tokenizer = ByteBpe.train([source * 4], vocab_size=320)
        loaded = ByteBpe.from_json(tokenizer.to_json())
        self.assertLess(len(loaded.encode(source)), len(source))
        self.assertEqual(loaded.decode(loaded.encode(source)), source)
        with self.assertRaises(ValueError):
            ByteBpe(((256, 0),))
        with self.assertRaises(ValueError):
            ByteBpe(((97, 98), (97, 98)))
        with self.assertRaises(ValueError):
            ByteBpe.from_json('{"format":"switchtrain-byte-bpe","version":true,"merges":[]}')
        with self.assertRaises(ValueError):
            loaded.decode([len(loaded.vocabulary)])
        with self.assertRaises(ValueError):
            loaded.decode([True])

    @unittest.skipUnless(importlib.util.find_spec("tokenizers"), "reference library is optional")
    def test_token_ids_match_hugging_face_bpe_reference(self):
        from tokenizers import Tokenizer
        from tokenizers.models import BPE

        def symbols(data):
            return "".join(chr(0xE000 + byte) for byte in data)

        tokenizer = ByteBpe.train([("abababa Grüße! " * 18).encode()], vocab_size=286)
        vocab = {symbols(token): index for index, token in enumerate(tokenizer.vocabulary)}
        merges = [
            (symbols(tokenizer.vocabulary[left]), symbols(tokenizer.vocabulary[right]))
            for left, right in tokenizer.merges
        ]
        reference = Tokenizer(BPE(vocab=vocab, merges=merges))
        for sample in (b"ababa", b"baaaba", "Grüße!".encode(), b"\x00\xff"):
            self.assertEqual(tokenizer.encode(sample), reference.encode(symbols(sample)).ids)

    def test_cli_trains_compares_encodes_and_decodes_without_overwrite(self):
        script = Path(__file__).resolve().parents[1] / "tools" / "byte_bpe.py"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "in.txt"
            source.write_bytes(b"train at dawn. " * 30)
            model = root / "vocab.json"
            tokens = root / "tokens.json"

            def run(*args, check=True):
                return subprocess.run(
                    [sys.executable, script, *args], capture_output=True, check=check
                )

            run("train", model, source, "--vocab-size", "270")
            model_before = model.read_bytes()
            self.assertNotEqual(run("train", model, source, check=False).returncode, 0)
            self.assertEqual(model_before, model.read_bytes())
            comparison = json.loads(run("compare", model, source).stdout)
            self.assertLess(comparison["files"][0]["bpe_tokens"], comparison["files"][0]["byte_tokens"])
            tokens.write_bytes(run("encode", model, source).stdout)
            self.assertEqual(run("decode", model, tokens).stdout, source.read_bytes())


if __name__ == "__main__":
    unittest.main()
