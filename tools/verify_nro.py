"""Validate the SwitchTrain NX release's NRO and embedded assets."""

import argparse
import hashlib
import json
import struct
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def take(data, offset, size, label):
    require(
        0 <= offset <= len(data) and 0 <= size <= len(data) - offset,
        f"{label} is outside the file",
    )
    return data[offset : offset + size]


def icon_dimensions(icon):
    require(icon[:2] == b"\xff\xd8" and icon[-2:] == b"\xff\xd9", "invalid JPEG icon")
    offset = 2
    while offset + 4 <= len(icon):
        marker, size = struct.unpack_from(">HH", icon, offset)
        segment = take(icon, offset + 2, size, "JPEG segment")
        require(size >= 2 and marker & 0xFF00 == 0xFF00, "invalid JPEG segment")
        if marker == 0xFFC0:
            require(size >= 8 and segment[2] == 8, "invalid baseline JPEG")
            return struct.unpack_from(">HH", segment, 3)
        if marker == 0xFFDA:
            break
        offset += size + 2
    raise ValueError("icon has no baseline JPEG frame")


def shader_in_romfs(romfs):
    header = struct.unpack("<10Q", take(romfs, 0, 80, "RomFS header"))
    require(header[0] == 80, "invalid RomFS header")
    tables = tuple(zip(header[1:9:2], header[2:9:2]))
    for offset, size in tables:
        require(offset + size <= len(romfs), "RomFS table overflows asset")
    directories = take(romfs, header[3], header[4], "RomFS directory table")
    files = take(romfs, header[7], header[8], "RomFS file table")
    _, _, _, entry, _, root_name = struct.unpack(
        "<6I", take(directories, 0, 24, "RomFS root")
    )
    require(root_name == 0, "invalid RomFS root")
    seen = set()
    while entry != 0xFFFFFFFF:
        require(entry not in seen, "cyclic RomFS file links")
        seen.add(entry)
        parent, sibling, offset, size, _, name_size = struct.unpack(
            "<IIQQII", take(files, entry, 32, "RomFS file entry")
        )
        require(parent == 0, "invalid parent for RomFS root file")
        if take(files, entry + 32, name_size, "RomFS file name") == b"linear.dksh":
            shader_offset = header[9] + offset
            require(
                shader_offset >= header[0]
                and all(
                    not length
                    or shader_offset + size <= start
                    or start + length <= shader_offset
                    for start, length in tables
                ),
                "shader overlaps RomFS metadata",
            )
            return take(romfs, shader_offset, size, "DKSH shader")
        entry = sibling
    raise ValueError("linear.dksh missing from RomFS")


def inspect_nro(data):
    magic, version, code_size, _, *segments = struct.unpack(
        "<4sIII6I", take(data, 0x10, 40, "NRO header")
    )
    require(magic == b"NRO0" and version == 0, "invalid NRO0 header")
    mod_offset = struct.unpack_from("<I", data, 4)[0]
    require(
        take(data, mod_offset, 4, "module header") == b"MOD0", "MOD0 section missing"
    )
    end = 0
    for offset, size in zip(segments[::2], segments[1::2]):
        require(
            end <= offset and size > 0 and offset + size <= code_size,
            "invalid NRO segment",
        )
        end = offset + size
    require(mod_offset < end, "module points outside NRO code")
    asset_magic, asset_version, *locations = struct.unpack(
        "<4sI6Q", take(data, code_size, 56, "asset header")
    )
    require(asset_magic == b"ASET" and asset_version == 0, "invalid asset header")
    assets = []
    end = 56
    for offset, size in zip(locations[::2], locations[1::2]):
        require(offset >= end and size > 0, "missing or overlapping NRO asset")
        assets.append(take(data, code_size + offset, size, "NRO asset"))
        end = offset + size
    icon, nacp, romfs = assets
    require(icon_dimensions(icon) == (256, 256), "icon must be 256×256")
    require(len(nacp) == 0x4000, "invalid NACP size")
    title = nacp[:0x200].split(b"\0", 1)[0].decode("utf-8")
    author = nacp[0x200:0x300].split(b"\0", 1)[0].decode("utf-8")
    version = nacp[0x3060:0x3070].split(b"\0", 1)[0].decode("ascii")
    require(title == "SwitchTrain NX" and author and version, "invalid NACP metadata")
    shader = shader_in_romfs(romfs)
    shader_magic, header_size, control, code, programs, count = struct.unpack(
        "<4s5I", take(shader, 0, 24, "DKSH header")
    )
    require(
        shader_magic == b"DKSH"
        and header_size == 24
        and count == 1
        and 24 <= programs < control
        and code > 0
        and control + code == len(shader),
        "invalid DKSH module",
    )
    return {
        "title": title,
        "author": author,
        "version": version,
        "nro_bytes": len(data),
        "romfs_bytes": len(romfs),
        "shader_bytes": len(shader),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nro", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(inspect_nro(args.nro.read_bytes()), indent=2))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
