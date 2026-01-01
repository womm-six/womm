#!/usr/bin/env python3
"""Compare two builds of larp.exe, ignoring only the link stamp and the debug-file id.

With /Brepro the linker sets the PE time stamp and the PDB id from a hash of the PDB, and the PDB
records the folder the build ran in. So two builds of the same source in different folders differ
in exactly these fields: the COFF header's TimeDateStamp, each debug directory entry's TimeDateStamp,
and the CodeView (RSDS) record's GUID and age. Everything else (all code and data) must match.

Usage: tools/womm/compare-exe.py your-larp.exe release-larp.exe
"""
import struct
import sys


def masked(path):
    data = bytearray(open(path, "rb").read())
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe:pe + 4] != b"PE\0\0":
        sys.exit(f"{path}: not a PE file")
    data[pe + 8:pe + 12] = bytes(4)  # COFF TimeDateStamp
    nsec = struct.unpack_from("<H", data, pe + 6)[0]
    opt = pe + 24
    optsize = struct.unpack_from("<H", data, pe + 20)[0]
    if struct.unpack_from("<H", data, opt)[0] != 0x20B:
        sys.exit(f"{path}: not a 64-bit PE file")
    data[opt + 64:opt + 68] = bytes(4)  # optional header CheckSum (0 here, masked to be safe)
    dbg_rva, dbg_size = struct.unpack_from("<II", data, opt + 112 + 6 * 8)
    secs = []
    for i in range(nsec):
        o = opt + optsize + 40 * i
        vsize, va, rsize, raw = struct.unpack_from("<IIII", data, o + 8)
        secs.append((va, max(vsize, rsize), raw))

    def off(rva):
        for va, size, raw in secs:
            if va <= rva < va + size:
                return raw + rva - va
        sys.exit(f"{path}: RVA {rva:#x} outside the sections")

    masked_fields = 1
    if dbg_rva:
        base = off(dbg_rva)
        for e in range(dbg_size // 28):
            entry = base + 28 * e
            data[entry + 4:entry + 8] = bytes(4)  # entry TimeDateStamp
            masked_fields += 1
            kind, size, _, ptr = struct.unpack_from("<IIII", data, entry + 12)
            if kind == 2 and data[ptr:ptr + 4] == b"RSDS":  # CodeView: GUID (16) + age (4)
                data[ptr + 4:ptr + 24] = bytes(20)
                masked_fields += 1
    return bytes(data), masked_fields


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    a, na = masked(sys.argv[1])
    b, _ = masked(sys.argv[2])
    if len(a) != len(b):
        print(f"DIFFERENT: sizes {len(a)} and {len(b)}")
        return 1
    diff = sum(1 for x, y in zip(a, b) if x != y)
    if diff:
        print(f"DIFFERENT: {diff} bytes differ outside the {na} masked stamp fields")
        return 1
    print(f"SAME: identical apart from the {na} masked stamp fields ({len(a)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
