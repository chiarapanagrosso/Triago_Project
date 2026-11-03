"""Dependency-free QR Code encoder (byte mode, error correction level M).

Used as the last QR backend so the GUI never depends on what is installed in
the (ephemeral) container. Supports versions 1-15 (up to 412 bytes), which is
far more than any form link.
"""

from __future__ import annotations

# Level M block structure: version -> (EC codewords per block,
# [(block count, data codewords per block), ...]).
_BLOCKS_M = {
    1: (10, [(1, 16)]), 2: (16, [(1, 28)]), 3: (26, [(1, 44)]),
    4: (18, [(2, 32)]), 5: (24, [(2, 43)]), 6: (16, [(4, 27)]),
    7: (18, [(4, 31)]), 8: (22, [(2, 38), (2, 39)]), 9: (22, [(3, 36), (2, 37)]),
    10: (26, [(4, 43), (1, 44)]), 11: (30, [(1, 50), (4, 51)]),
    12: (22, [(6, 36), (2, 37)]), 13: (22, [(8, 37), (1, 38)]),
    14: (24, [(4, 40), (5, 41)]), 15: (24, [(5, 41), (5, 42)]),
}
_ALIGNMENT = {
    1: [], 2: [6, 18], 3: [6, 22], 4: [6, 26], 5: [6, 30], 6: [6, 34],
    7: [6, 22, 38], 8: [6, 24, 42], 9: [6, 26, 46], 10: [6, 28, 50],
    11: [6, 30, 54], 12: [6, 32, 58], 13: [6, 34, 62], 14: [6, 26, 46, 66],
    15: [6, 26, 48, 70],
}
MAX_VERSION = 15

_EXP = [0] * 512
_LOG = [0] * 256
_value = 1
for _i in range(255):
    _EXP[_i] = _value
    _LOG[_value] = _i
    _value <<= 1
    if _value & 0x100:
        _value ^= 0x11D
for _i in range(255, 512):
    _EXP[_i] = _EXP[_i - 255]


def _rs_remainder(data: list[int], count: int) -> list[int]:
    generator = [1]
    for i in range(count):
        nxt = [0] * (len(generator) + 1)
        for j, coefficient in enumerate(generator):
            nxt[j] ^= coefficient
            if coefficient:
                nxt[j + 1] ^= _EXP[_LOG[coefficient] + i]
        generator = nxt
    remainder = [0] * count
    for byte in data:
        factor = byte ^ remainder[0]
        remainder = remainder[1:] + [0]
        if factor:
            for j in range(count):
                if generator[j + 1]:
                    remainder[j] ^= _EXP[_LOG[generator[j + 1]] + _LOG[factor]]
    return remainder


def _data_capacity(version: int) -> int:
    _, groups = _BLOCKS_M[version]
    return sum(count * size for count, size in groups)


def _codewords(payload: bytes, version: int) -> list[int]:
    bits = '0100' + format(len(payload), '08b' if version < 10 else '016b')
    bits += ''.join(format(byte, '08b') for byte in payload)
    capacity_bits = _data_capacity(version) * 8
    bits += '0' * min(4, capacity_bits - len(bits))
    bits += '0' * (-len(bits) % 8)
    data = [int(bits[i:i + 8], 2) for i in range(0, len(bits), 8)]
    pad = (0xEC, 0x11)
    while len(data) < _data_capacity(version):
        data.append(pad[(len(data) - len(bits) // 8) % 2])
    ec_count, groups = _BLOCKS_M[version]
    blocks, position = [], 0
    for count, size in groups:
        for _ in range(count):
            blocks.append(data[position:position + size])
            position += size
    ecs = [_rs_remainder(block, ec_count) for block in blocks]
    out: list[int] = []
    for i in range(max(len(block) for block in blocks)):
        out.extend(block[i] for block in blocks if i < len(block))
    for i in range(ec_count):
        out.extend(ec[i] for ec in ecs)
    return out


def _bch(value: int, generator: int, check_bits: int) -> int:
    result = value << check_bits
    top = generator.bit_length()
    while result.bit_length() >= top:
        result ^= generator << (result.bit_length() - top)
    return (value << check_bits) | result


_MASKS = (
    lambda r, c: (r + c) % 2 == 0,
    lambda r, c: r % 2 == 0,
    lambda r, c: c % 3 == 0,
    lambda r, c: (r + c) % 3 == 0,
    lambda r, c: (r // 2 + c // 3) % 2 == 0,
    lambda r, c: (r * c) % 2 + (r * c) % 3 == 0,
    lambda r, c: ((r * c) % 2 + (r * c) % 3) % 2 == 0,
    lambda r, c: ((r + c) % 2 + (r * c) % 3) % 2 == 0,
)


def _penalty(m: list[list[bool]]) -> int:
    n = len(m)
    score = 0
    for grid in (m, [list(col) for col in zip(*m)]):
        for row in grid:
            run = 1
            for i in range(1, n):
                if row[i] == row[i - 1]:
                    run += 1
                else:
                    score += run - 2 if run >= 5 else 0
                    run = 1
            score += run - 2 if run >= 5 else 0
            text = ''.join('1' if v else '0' for v in row)
            score += 40 * (text.count('10111010000') + text.count('00001011101'))
    for r in range(n - 1):
        for c in range(n - 1):
            if m[r][c] == m[r][c + 1] == m[r + 1][c] == m[r + 1][c + 1]:
                score += 3
    dark = sum(sum(row) for row in m)
    score += 10 * (abs(dark * 100 // (n * n) - 50) // 5)
    return score


def _build(version: int, codewords: list[int], mask: int) -> list[list[bool]]:
    n = 4 * version + 17
    m = [[False] * n for _ in range(n)]
    reserved = [[False] * n for _ in range(n)]

    def put(r: int, c: int, value: bool) -> None:
        m[r][c] = value
        reserved[r][c] = True

    for r0, c0 in ((0, 0), (0, n - 7), (n - 7, 0)):
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = r0 + dr, c0 + dc
                if 0 <= r < n and 0 <= c < n:
                    ring = max(abs(dr - 3), abs(dc - 3))
                    put(r, c, ring in (0, 1, 3) and 0 <= dr <= 6 and 0 <= dc <= 6)
    for i in range(8, n - 8):
        put(6, i, i % 2 == 0)
        put(i, 6, i % 2 == 0)
    centers = _ALIGNMENT[version]
    for r in centers:
        for c in centers:
            if (r, c) in ((centers[0], centers[0]), (centers[0], centers[-1]),
                          (centers[-1], centers[0])):
                continue  # would overlap a finder pattern
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    put(r + dr, c + dc, max(abs(dr), abs(dc)) != 1)
    put(n - 8, 8, True)  # dark module
    format_bits = _bch((0b00 << 3) | mask, 0x537, 10) ^ 0x5412  # level M = 00
    for i in range(15):
        bit = bool((format_bits >> i) & 1)
        if i < 6:
            put(i, 8, bit)
        elif i == 6:
            put(7, 8, bit)
        elif i == 7:
            put(8, 8, bit)
        elif i == 8:
            put(8, 7, bit)
        else:
            put(8, 14 - i, bit)
        if i < 8:
            put(8, n - 1 - i, bit)
        else:
            put(n - 15 + i, 8, bit)
    if version >= 7:
        info = _bch(version, 0x1F25, 12)
        for i in range(18):
            bit = bool((info >> i) & 1)
            put(i // 3, n - 11 + i % 3, bit)
            put(n - 11 + i % 3, i // 3, bit)

    bits = ''.join(format(word, '08b') for word in codewords)
    bits += '0' * (7 if 2 <= version <= 6 else 3 if version >= 14 else 0)
    index, upward = 0, True
    right = n - 1
    while right >= 1:
        if right == 6:  # the vertical timing pattern column is skipped
            right = 5
        rows = range(n - 1, -1, -1) if upward else range(n)
        for r in rows:
            for c in (right, right - 1):
                if not reserved[r][c]:
                    bit = index < len(bits) and bits[index] == '1'
                    index += 1
                    m[r][c] = bit != _MASKS[mask](r, c)
        upward = not upward
        right -= 2
    return m


def encode(text: str) -> list[list[bool]]:
    """Return the module matrix (no quiet zone) of ``text``."""
    payload = text.encode('utf-8')
    for version in range(1, MAX_VERSION + 1):
        needed = 4 + (8 if version < 10 else 16) + 8 * len(payload)
        if needed <= 8 * _data_capacity(version):
            break
    else:
        raise ValueError(f'text too long for the built-in QR encoder ({len(payload)} bytes)')
    words = _codewords(payload, version)
    return min((_build(version, words, mask) for mask in range(8)), key=_penalty)
