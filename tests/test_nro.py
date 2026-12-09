import struct
import unittest
from pathlib import Path

from tools.verify_nro import inspect_nro


def tiny_nro():
    code = bytearray(0x3000)
    struct.pack_into("<I", code, 4, 0x80)
    code[0x80:0x84] = b"MOD0"
    struct.pack_into(
        "<4sIII6I",
        code,
        0x10,
        b"NRO0",
        0,
        len(code),
        0,
        0,
        0x1000,
        0x1000,
        0x1000,
        0x2000,
        0x1000,
    )
    icon = (Path(__file__).resolve().parents[1] / "assets/icon.jpg").read_bytes()
    nacp = bytearray(0x4000)
    nacp[:14] = b"SwitchTrain NX"
    nacp[0x200:0x20C] = b"mertgoevse-wq"[:12]
    nacp[0x3060:0x3065] = b"0.1.0"
    shader = struct.pack("<4s5I", b"DKSH", 24, 256, 256, 24, 1) + bytes(488)
    romfs = bytearray(0x400)
    romfs[0x200:] = shader
    name = b"linear.dksh"
    table = (
        struct.pack("<IIQQII", 0, 0xFFFFFFFF, 0, len(shader), 0xFFFFFFFF, len(name))
        + name
    )
    struct.pack_into(
        "<10Q", romfs, 0, 80, 0, 0, 0x400, 24, 0, 0, 0x418, len(table), 0x200
    )
    romfs.extend(struct.pack("<6I", 0, 0xFFFFFFFF, 0xFFFFFFFF, 0, 0xFFFFFFFF, 0))
    romfs.extend(table)
    aset = struct.pack(
        "<4sI6Q",
        b"ASET",
        0,
        56,
        len(icon),
        56 + len(icon),
        len(nacp),
        56 + len(icon) + len(nacp),
        len(romfs),
    )
    return code + aset + icon + nacp + romfs


class NroStructure(unittest.TestCase):
    def test_accepts_packaged_shader(self):
        self.assertEqual(inspect_nro(tiny_nro())["shader_bytes"], 512)

    def test_rejects_truncation_and_invalid_ranges(self):
        for data in (b"", tiny_nro()[:-8]):
            with self.assertRaises(ValueError):
                inspect_nro(data)
        data = tiny_nro()
        struct.pack_into("<Q", data, 0x3008, 8)
        with self.assertRaisesRegex(ValueError, "asset"):
            inspect_nro(data)

    def test_rejects_wrong_shader_and_title(self):
        for old, new in ((b"DKSH", b"DUSH"), (b"SwitchTrain NX", b"UnknownAppName")):
            with self.assertRaises(ValueError):
                inspect_nro(tiny_nro().replace(old, new, 1))
