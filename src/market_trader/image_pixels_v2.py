"""Phase-1 v2 PNG -> CHW tensor reduction; stdlib-only decode, numpy optional.

Mirrors ``market_trader.image_pixels_v1``: the pure-Python path is always
available (explicit stored-block parsing, no general-purpose decompressor on
untrusted ratios), numpy only accelerates an exact-equivalent path. The v2
tensor reconciles with the derived architecture: CHW layout, flattened length
equal to ``derive_architecture(spec)['flatten_size']`` = channels*height*width.
"""
import struct
import zlib

from market_trader.cnn_v2 import derive_architecture


def tensor_shape(spec: dict) -> tuple[int, ...]:
    """Return the frozen input shape (channels, height, width) for a spec."""
    return tuple(derive_architecture(spec)["input_shape"])


def _decode(png: bytes, width: int, height: int) -> bytes:
    """Parse the canonical IHDR/IDAT/IEND stream into raw RGB8 scanline data.

    Each scanline is one filter byte (must be 0, matching the renderer) plus
    width*3 bytes; the returned buffer drops the filter bytes so it has length
    height*width*3, exactly one pixel per channel value.
    """
    if type(png) is not bytes or len(png) > 5_000_000:
        raise ValueError("expected bounded PNG bytes")
    if not png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("not a PNG")
    offset = 8
    seen = set()
    idat_parts = []
    while offset + 12 <= len(png):
        length = struct.unpack_from(">I", png, offset)[0]
        kind = png[offset + 4:offset + 8]
        end = offset + 12 + length
        if end > len(png):
            raise ValueError("truncated PNG chunk")
        payload = png[offset + 8:end - 4]
        if zlib.crc32(kind + payload) != struct.unpack_from(">I", png, end - 4)[0]:
            raise ValueError("PNG CRC mismatch")
        if kind == b"IHDR":
            if length != 13 or kind in seen:
                raise ValueError("invalid IHDR")
            seen.add(kind)
            w, h = struct.unpack_from(">II", payload, 0)
            if (w, h) != (width, height) or payload[8:] != bytes((8, 2, 0, 0, 0)):
                raise ValueError("PNG geometry must match spec RGB8 dimensions")
        elif kind == b"IDAT":
            if kind in seen:
                raise ValueError("multiple IDAT chunks")
            seen.add(kind)
            idat_parts.append(payload)
        elif kind == b"IEND":
            seen.add(kind)
            if length != 0 or end != len(png):
                raise ValueError("invalid IEND/trailing bytes")
            break
        else:
            seen.add(kind)
        offset = end
    if seen != {b"IHDR", b"IDAT", b"IEND"}:
        raise ValueError("missing required PNG chunks")

    stream = b"".join(idat_parts)
    # Parse the renderer's explicit stored blocks instead of zlib.decompress:
    # no attacker-controlled expansion ratio can allocate unbounded memory.
    if stream[:2] != b"\x78\x01":
        raise ValueError("noncanonical zlib header")
    expected = height * (1 + width * 3)
    raw, cursor = bytearray(), 2
    while len(raw) < expected:
        remaining = expected - len(raw)
        block_len = min(remaining, 65535)
        final = int(remaining <= 65535)
        header = bytes([final]) + struct.pack("<HH", block_len, block_len ^ 65535)
        if stream[cursor:cursor + 5] != header or cursor + 5 + block_len > len(stream):
            raise ValueError("noncanonical or truncated stored block")
        raw.extend(stream[cursor + 5:cursor + 5 + block_len])
        cursor += 5 + block_len
    if cursor + 4 != len(stream) or zlib.adler32(bytes(raw)) != struct.unpack_from(">I", stream, cursor)[0]:
        raise ValueError("zlib Adler/length mismatch")
    if any(raw[y * (1 + width * 3)] != 0 for y in range(height)):
        raise ValueError("only filter type 0 is supported")
    stride = 1 + width * 3
    out = bytearray()
    for row_start in range(0, len(raw), stride):
        out.extend(raw[row_start + 1:row_start + stride])
    return bytes(out)


def tensor_values(png: bytes, *, spec: dict) -> tuple[int, ...]:
    """Decode a rendered PNG into its flattened CHW tensor values.

    Layout is channel-major (C first, then H rows, then W columns); the flat
    length equals derive_architecture(spec)['flatten_size']. Values are the
    exact RGB bytes of the image, so the count reconciles with the render and
    the preview. numpy is an optional accelerator only; correctness never
    depends on it.
    """
    shape = tensor_shape(spec)
    channels, height, width = shape
    if channels != 3:
        raise ValueError("v2 renders candle-only RGB; volume channel unsupported here")
    raw = _decode(png, width, height)
    try:
        import numpy as np
        rgb = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
        flat = rgb.transpose(2, 0, 1).ravel().tolist()
        return tuple(int(v) for v in flat)
    except ImportError:
        result = [0] * (channels * height * width)
        stride = width * 3  # raw RGB8 scanlines without filter bytes
        for c in range(channels):
            base = c * height * width
            for y in range(height):
                line = y * stride + c
                for x in range(width):
                    result[base + y * width + x] = raw[line + x * 3]
        return tuple(result)
