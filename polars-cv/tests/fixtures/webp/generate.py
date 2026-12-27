"""Write ``far_copies.webp``, a lossless file whose back references take 58 bits.

The most one can take: 15 for the code of its length and 10 more bits, 15 for
that of its distance and 18 more. libwebp writes them as well, but only for
pictures too large to commit: the distance is over 524,168 pixels, and codes
of 15 bits stand for the rarest of thousands of symbols. So this file is
written bit by bit: a first row of varied pixels, that row again down to where
a copy can reach back far enough, and then copies of 4,096 pixels from there.
They begin at each of the eight places within a byte, on which it depends how
many bits a decoder has loaded.

Run from ``polars-cv/`` to write it again:
``python tests/fixtures/webp/generate.py``.
"""

from __future__ import annotations

import io
import struct
from pathlib import Path

import numpy as np
from PIL import Image

WIDTH, HEIGHT = 1024, 600
FAR = (2 << 18) + 777


class Bits:
    """A bit stream as VP8L has it, the lowest bit of a byte first."""

    def __init__(self) -> None:
        self.value = self.length = 0

    def put(self, value: int, bits: int) -> None:
        self.value |= value << self.length
        self.length += bits

    def put_code(self, lengths: dict[int, int], alphabet: int) -> dict[int, tuple]:
        """The prefix code that gives each symbol its length; returns its codes."""
        # The code of the lengths themselves: 13 of 4 bits and 6 of 5.
        of_lengths = _codes({n: 4 if n < 13 else 5 for n in range(19)})
        self.put(0, 1)  # not a simple code
        self.put(19 - 4, 4)
        for n in [17, 18, 0, 1, 2, 3, 4, 5, 16, *range(6, 16)]:
            self.put(of_lengths[n][1], 3)
        self.put(0, 1)  # a length for every symbol
        for symbol in range(alphabet):
            self.put(*of_lengths[lengths.get(symbol, 0)])
        return _codes(lengths)

    def put_single(self, symbol: int) -> None:
        """A code of one symbol, which then takes no bits."""
        for value, bits in ((1, 1), (0, 1), (1, 1), (symbol, 8)):
            self.put(value, bits)


def _codes(lengths: dict[int, int]) -> dict[int, tuple[int, int]]:
    """The canonical codes of these lengths, each as (its bits reversed, length)."""
    code, codes = 0, {}
    for length in range(1, 16):
        code <<= 1
        for symbol in sorted(s for s, n in lengths.items() if n == length):
            codes[symbol] = int(f"{code:0{length}b}"[::-1], 2), length
            code += 1
    return codes


def far_copies() -> bytes:
    bits = Bits()
    bits.put(0x2F, 8)
    bits.put(WIDTH - 1, 14)
    bits.put(HEIGHT - 1, 14)
    bits.put(0, 1 + 3)  # no alpha, version 0
    bits.put(0, 1 + 1 + 1)  # no transform, no colour cache, one group of codes
    # Fourteen greens, and two symbols of 15 bits: 279 begins a copy of 3,073
    # to 4,096 pixels, and 278 only completes the code.
    green = {17 * i: i + 1 for i in range(14)} | {278: 15, 279: 15}
    greens = bits.put_code(green, 256 + 24)
    for value in (60, 90, 255):  # red, blue, alpha
        bits.put_single(value)
    # Distance 0 is the pixel above; 38 begins one of 524,289 to 786,432 (less
    # the 120 that name a near pixel), and 39 completes the code.
    distance = {i: i + 1 for i in range(14)} | {38: 15, 39: 15}
    distances = bits.put_code(distance, 40)

    def pixel(value: int) -> None:
        bits.put(*greens[17 * value])

    def copy_4096(symbol: int, extra: int, extra_bits: int) -> None:
        bits.put(*greens[279])
        bits.put((1 << 10) - 1, 10)
        bits.put(*distances[symbol])
        bits.put(extra, extra_bits)

    rng = np.random.default_rng(58)
    for value in rng.integers(0, 14, WIDTH):
        pixel(value)
    at = WIDTH
    while at < FAR:
        copy_4096(0, 0, 0)
        at += 4096
    places = set()
    while WIDTH * HEIGHT - at > 4096:
        places.add(bits.length % 8)
        start = bits.length
        copy_4096(38, FAR + 120 - (2 << 18) - 1, 18)
        assert bits.length - start == 58
        at += 4096
        if len(places) == 4:  # 58 bits further is one of the same four places
            pixel(0)  # a single bit
            at += 1
    assert len(places) == 8
    for _ in range(WIDTH * HEIGHT - at):
        pixel(0)
    data = bits.value.to_bytes((bits.length + 7) // 8, "little")
    data += b"\0" * (len(data) % 2)
    chunk = b"WEBPVP8L" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(chunk)) + chunk


if __name__ == "__main__":
    data = far_copies()
    pixels = np.asarray(Image.open(io.BytesIO(data)))
    assert pixels.shape == (HEIGHT, WIDTH, 3)
    path = Path(__file__).with_name("far_copies.webp")
    path.write_bytes(data)
    print(path, len(data), "bytes")
