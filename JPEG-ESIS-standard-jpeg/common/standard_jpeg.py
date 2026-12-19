"""Baseline JPEG coefficient I/O for the generated 8-bit, 4:4:4 shares."""

from pathlib import Path
import struct
import uuid

from config import HFMyDc_segment, HFMyAc_segment, HFMcDc_segment, HFMcAc_segment


_DHT_SEGMENTS = tuple(map(bytes, (HFMyDc_segment, HFMyAc_segment, HFMcDc_segment, HFMcAc_segment)))
_JFIF = b"JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00"
_SCAN_HEADER = bytes((3, 1, 0, 2, 0x11, 3, 0x11, 0, 63, 0))
_APP_PREFIX = b"JPEG-ESIS\0\x01"
_APP_HEADER = struct.Struct(">16sBII")


def _codes(segment):
    result = {}
    code = cursor = 0
    values = segment[21:]
    for width, count in enumerate(segment[5:21], 1):
        for _ in range(count):
            result[values[cursor]] = f"{code:0{width}b}"
            cursor += 1
            code += 1
        code <<= 1
    return result


_CODES = tuple(_codes(segment) for segment in _DHT_SEGMENTS)
_SYMBOLS = tuple({code: symbol for symbol, code in table.items()} for table in _CODES)


def amplitude_bits(value):
    """Encode a signed coefficient or DC difference as JPEG additional bits."""
    width = abs(value).bit_length()
    if not width:
        return ""
    encoded = value if value > 0 else value + (1 << width) - 1
    return f"{encoded:0{width}b}"


def amplitude_value(bits):
    if not bits:
        return 0
    value = int(bits, 2)
    return value if bits[0] == "1" else value - (1 << len(bits)) + 1


def _segment(marker, payload):
    return bytes((0xFF, marker)) + struct.pack(">H", len(payload) + 2) + payload


def _frame_header(height, width):
    return struct.pack(">BHHB", 8, height, width, 3) + bytes((1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1))


def _quantization_payload(tables):
    return b"\0" + bytes(tables[0]) + b"\x01" + bytes(tables[1])


def _pack_scan(codes):
    stream = "".join(codes)
    stream += "1" * (-len(stream) % 8)
    packed = int(stream, 2).to_bytes(len(stream) // 8, "big")
    return packed.replace(b"\xff", b"\xff\x00")


class CoefficientWriter:
    def __init__(self, shape, quantization_tables, experiment_id, participant_id):
        self.height, self.width = shape[:2]
        if not 0 < self.height <= 65535 or not 0 < self.width <= 65535:
            raise ValueError("JPEG 图像边长须在 1..65535 内")
        self.quantization_tables = quantization_tables
        self.session = uuid.UUID(experiment_id).bytes
        self.participant_id = participant_id
        self.prediction = [0, 0, 0]
        self.codes = []
        self.metadata = bytearray()
        self.block_count = 0

    def add_block(self, dc, ac_tokens, metadata):
        # 4:4:4 interleaved scan: one Y, Cb, Cr block in that order per MCU.
        channel = self.block_count % 3
        table = 0 if channel == 0 else 2
        self.block_count += 1
        dc_bits = amplitude_bits(dc - self.prediction[channel])
        if len(dc_bits) > 11:
            raise ValueError("DC 差分超出 8 位基线 JPEG 类别")
        self.prediction[channel] = dc
        self.codes.extend((_CODES[table][len(dc_bits)], dc_bits))
        position = 1
        for symbol, bits in ac_tokens:
            if symbol == 0:
                if position < 64:
                    self.codes.append(_CODES[table + 1][0])
                break
            width = symbol & 15
            if width != len(bits) or symbol not in _CODES[table + 1]:
                raise ValueError("AC Huffman 类别与附加位长度不匹配")
            position += (symbol >> 4) + 1
            if position > 64:
                raise ValueError("AC 游程超出当前 JPEG 块")
            self.codes.extend((_CODES[table + 1][symbol], bits))
        self.metadata.extend(metadata)

    def write(self, path):
        expected_blocks = 3 * ((self.height + 7) // 8) * ((self.width + 7) // 8)
        if self.block_count != expected_blocks:
            raise ValueError("JPEG 扫描的块数与尺寸不匹配")
        chunk_size = 65533 - len(_APP_PREFIX) - _APP_HEADER.size
        chunk_count = (len(self.metadata) + chunk_size - 1) // chunk_size
        with Path(path).open("wb") as out:
            out.write(b"\xff\xd8" + _segment(0xE0, _JFIF))
            for index in range(chunk_count):
                header = _APP_PREFIX + _APP_HEADER.pack(self.session, self.participant_id, index, chunk_count)
                chunk = self.metadata[index * chunk_size : (index + 1) * chunk_size]
                out.write(_segment(0xEF, header + chunk))
            out.write(_segment(0xDB, _quantization_payload(self.quantization_tables)))
            out.write(_segment(0xC0, _frame_header(self.height, self.width)))
            for segment in _DHT_SEGMENTS:
                out.write(segment)
            out.write(_segment(0xDA, _SCAN_HEADER))
            out.write(_pack_scan(self.codes))
            out.write(b"\xff\xd9")


class _ScanReader:
    def __init__(self, payload):
        self.bits = "".join(f"{value:08b}" for value in payload)
        self.offset = 0

    def take(self, width):
        end = self.offset + width
        if end > len(self.bits):
            raise ValueError("JPEG 扫描数据不完整")
        value = self.bits[self.offset : end]
        self.offset = end
        return value

    def symbol(self, table):
        offset = self.offset
        symbols = _SYMBOLS[table]
        for width in range(1, 17):
            end = offset + width
            if end > len(self.bits):
                break
            value = symbols.get(self.bits[offset : end])
            if value is not None:
                self.offset = end
                return value
        raise ValueError("JPEG Huffman 码无效或不完整")


def _read_headers(data, shape, tables, experiment_id, participant_id):
    if data[:2] != b"\xff\xd8":
        raise ValueError("份额文件缺少 JPEG SOI")
    offset = 2
    quantization = frame = None
    huffman = []
    chunks = {}
    chunk_count = None
    session = uuid.UUID(experiment_id).bytes
    while offset + 4 <= len(data):
        if data[offset] != 0xFF:
            raise ValueError("JPEG 段标记无效")
        marker = data[offset + 1]
        size = int.from_bytes(data[offset + 2 : offset + 4], "big")
        end = offset + 2 + size
        if size < 2 or end > len(data):
            raise ValueError("JPEG 段长度无效")
        payload = data[offset + 4 : end]
        if marker == 0xEF and payload.startswith(_APP_PREFIX):
            start = len(_APP_PREFIX)
            if len(payload) < start + _APP_HEADER.size:
                raise ValueError("JPEG-ESIS APP15 段不完整")
            file_session, file_id, index, total = _APP_HEADER.unpack_from(payload, start)
            if (file_session != session or file_id != participant_id
                    or not 0 <= index < total or index in chunks
                    or (chunk_count is not None and chunk_count != total)):
                raise ValueError("JPEG-ESIS 实验 ID、参与者 ID 或分段序号不匹配")
            chunk_count = total
            chunks[index] = payload[start + _APP_HEADER.size :]
        elif marker == 0xDB:
            quantization = payload
        elif marker == 0xC0:
            frame = payload
        elif marker == 0xC4:
            huffman.append(data[offset:end])
        elif marker == 0xDA:
            if (payload != _SCAN_HEADER or frame != _frame_header(*shape[:2])
                    or quantization != _quantization_payload(tables)
                    or tuple(huffman) != _DHT_SEGMENTS):
                raise ValueError("JPEG 扫描、尺寸或编码表与 JPEG-ESIS 配置不匹配")
            if chunk_count is None or len(chunks) != chunk_count:
                raise ValueError("JPEG-ESIS APP15 段缺失")
            metadata = b"".join(chunks[index] for index in range(chunk_count))
            return end, metadata
        elif not (0xE0 <= marker <= 0xEF or marker == 0xFE):
            raise ValueError("当前份额解码器要求原始的基线 JPEG 扫描")
        offset = end
    raise ValueError("份额文件缺少 JPEG SOS")


def read_coefficients(path, shape, tables, experiment_id, participant_id):
    """Return a block iterator and the JPEG-ESIS metadata from the same JPEG."""
    data = Path(path).read_bytes()
    offset, metadata = _read_headers(data, shape, tables, experiment_id, participant_id)
    if data[-2:] != b"\xff\xd9":
        raise ValueError("份额文件缺少 JPEG EOI")
    scan = data[offset:-2]
    if b"\xff" in scan.replace(b"\xff\x00", b""):
        raise ValueError("JPEG 扫描含未经字节填充的标记")
    reader = _ScanReader(scan.replace(b"\xff\x00", b"\xff"))
    return _read_blocks(reader, shape), metadata


def _read_blocks(reader, shape):
    prediction = [0, 0, 0]
    blocks_per_channel = ((shape[0] + 7) // 8) * ((shape[1] + 7) // 8)
    for index in range(3 * blocks_per_channel):
        channel = index % 3
        table = 0 if channel == 0 else 2
        width = reader.symbol(table)
        prediction[channel] += amplitude_value(reader.take(width))
        position = 1
        tokens = []
        while position < 64:
            symbol = reader.symbol(table + 1)
            if symbol == 0:
                break
            position += (symbol >> 4) + 1
            if position > 64:
                raise ValueError("AC 游程超出当前 JPEG 块")
            tokens.append((symbol, reader.take(symbol & 15)))
        yield channel, prediction[channel], tokens
    remaining = reader.bits[reader.offset :]
    if len(remaining) > 7 or "0" in remaining:
        raise ValueError("JPEG 扫描的结尾填充无效")
