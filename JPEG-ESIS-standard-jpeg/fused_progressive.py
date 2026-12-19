"""Fixed-core progressive sharing with baseline JPEG participant files."""

import json
import math
import struct
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

from common import bit, quantization, rle, sequence, standard_jpeg, zigzag
from common.huffman import (
    huffman_to_cdc, huffman_to_cac, huffman_to_ldc, huffman_to_lac,
)
from config import Qc, Qy
from shares.strict_access import get_plan, plan_from_matrix
from shares.GenMinSu import GenSu


PROJECT = Path(__file__).resolve().parent
DECODERS = ((huffman_to_ldc, huffman_to_lac),
            (huffman_to_cdc, huffman_to_cac), (huffman_to_cdc, huffman_to_cac))
LEGACY_VERSION = "strict-conjunctive-progressive-v1"
JPEG_VERSION = "strict-conjunctive-progressive-jpeg-v2"


def make_profile(t, s, k1, k2, n, ac_band_ends=None):
    if not all(type(value) is int for value in (t, s, k1, k2, n)):
        raise ValueError("t、s、k1、k2、n 必须为整数")
    if not (1 <= t < k1 < k2 <= n <= 15 and t <= s < n):
        raise ValueError("融合实验需满足 1 <= t < k1 < k2 <= n <= 15，且 t <= s < n")
    levels = k2 - k1 + 1
    ends = list(ac_band_ends) if ac_band_ends is not None else [
        math.ceil(63 * (index + 1) / levels) for index in range(levels)
    ]
    if (len(ends) != levels or ends[-1] != 63
            or any(type(end) is not int or not 1 <= end <= 63 for end in ends)
            or any(left >= right for left, right in zip(ends, ends[1:]))):
        raise ValueError("AC 分段端点需严格递增、最后为 63，段数等于 k2-k1+1")
    return dict(t=t, s=s, k1=k1, k2=k2, n=n, ac_band_ends=ends)


def threshold_for_position(position, profile):
    if position == 0:
        return profile["k1"]
    for index, end in enumerate(profile["ac_band_ends"]):
        if position <= end:
            return profile["k1"] + index
    raise ValueError("AC zigzag 位置超出 1..63")


def encode_order(order, n):
    return bit.bit_encode(rle.rle_encode(order), max(2, n.bit_length()))


def advance_position(symbol, position, run=None):
    if not isinstance(symbol, str) or symbol == "00":
        return position
    if symbol == "f0":
        return position + 16
    return position + (int(symbol[0], 16) if run is None else run) + 1


def _quantization_steps(alpha, baseline_jpeg):
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha 必须为有限正数")
    steps = [np.maximum(table * alpha, 1.0) for table in (Qy, Qc)]
    if baseline_jpeg:
        # Baseline DQT carries integer steps in the range 1..255. Use the same
        # steps in the DCT reference, the JPEG files, and reconstruction.
        steps = [np.clip(np.rint(table), 1, 255).astype(int) for table in steps]
    return steps[0], steps[1], steps[1]


def _jpeg_tables(alpha):
    return tuple(zigzag.zigzag_encode(table).tolist()
                 for table in _quantization_steps(alpha, True)[:2])


def source_coefficients(image_path, alpha, baseline_jpeg=False):
    encoded = Path(image_path).read_bytes()
    image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR) if encoded else None
    if image is None:
        raise ValueError(f"无法解码输入图像：{image_path}")
    channels = cv2.cvtColor(image.astype(np.float32), cv2.COLOR_BGR2YCrCb)
    if baseline_jpeg:
        # OpenCV's float conversion uses a chroma midpoint of 0.5 even
        # though the samples here are in the 8-bit range. JPEG uses 128.
        channels[:, :, 1:] += 127.5
        np.clip(channels, 0.0, 255.0, out=channels)
    # The stream order remains Y, Cb, Cr; use a matched OpenCV inverse below.
    channels = [channels[:, :, 0], channels[:, :, 2], channels[:, :, 1]]
    height, width = image.shape[:2]
    coefficient_layers = []
    for channel, steps in zip(channels, _quantization_steps(alpha, baseline_jpeg)):
        padded = np.pad(channel, ((0, -height % 8), (0, -width % 8)), mode="edge")
        coefficients = []
        for row in range(0, padded.shape[0], 8):
            for column in range(0, padded.shape[1], 8):
                transformed = cv2.dct(padded[row:row+8, column:column+8] - 128.0)
                quantized = quantization.quantization(transformed, Q=steps)
                coefficients.append(zigzag.zigzag_encode(quantized).tolist())
        coefficient_layers.append(coefficients)
    return image, coefficient_layers


def render_coefficients(layers, shape, alpha, baseline_jpeg=False):
    height, width = shape[:2]
    padded_shape = (height + (-height % 8), width + (-width % 8))
    channels = []
    for coefficients, steps in zip(layers, _quantization_steps(alpha, baseline_jpeg)):
        channel = np.empty(padded_shape, dtype=np.float32)
        for block_index, order in enumerate(coefficients):
            row, column = divmod(block_index, padded_shape[1] // 8)
            transformed = quantization.inverse(
                zigzag.zigzag_decode(order), Q=steps
            )
            channel[row*8:row*8+8, column*8:column*8+8] = cv2.idct(
                transformed.astype(np.float64, copy=False)
            ) + 128.0
        channels.append(channel[:height, :width])
    ycrcb = np.stack((channels[0], channels[2], channels[1]), axis=2)
    if baseline_jpeg:
        ycrcb[:, :, 1:] -= 127.5
    return np.rint(np.clip(cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR), 0, 255)).astype(np.uint8)


def tokens_to_order(tokens):
    return rle.rle_decode(bit.bit_decode(tokens))


def _plan(profile, threshold, width, cache_dir):
    return get_plan(profile["t"], profile["s"], threshold, profile["n"], width,
                    cache_dir=cache_dir)


def plans_needed(layers, profile, encrypt_rle, encrypt_dc):
    needed = set()
    for layer in layers:
        for order in layer:
            position = 0
            for symbol, amplitude in encode_order(order, profile["n"]):
                position = advance_position(symbol, position)
                if not amplitude:
                    continue
                if isinstance(symbol, int):
                    if encrypt_dc:
                        needed.add((profile["k1"], len(amplitude)))
                else:
                    needed.add((threshold_for_position(position, profile), len(amplitude)))
                    if encrypt_rle:
                        needed.add((profile["k1"], 4))
    return sorted(needed)


def share_block(tokens, profile, plans, encrypt_rle=False, encrypt_dc=True):
    result = [[] for _ in range(profile["n"])]
    position = 0
    for symbol, amplitude in tokens:
        position = advance_position(symbol, position)
        if not amplitude:
            for participant_tokens in result:
                participant_tokens.append((symbol, amplitude))
            continue
        is_ac = isinstance(symbol, str)
        threshold = threshold_for_position(position if is_ac else 0, profile)
        if is_ac or encrypt_dc:
            values = plans[(threshold, len(amplitude))].share(int(amplitude, 2))
        else:
            values = [int(amplitude, 2)] * profile["n"]
        runs = None
        if is_ac and encrypt_rle:
            runs = plans[(profile["k1"], 4)].share(int(symbol[0], 16))
        for index, value in enumerate(values):
            shared_symbol = f"{runs[index]:x}{symbol[1]}" if runs is not None else symbol
            result[index].append((shared_symbol, format(value, f"0{len(amplitude)}b")))
    return result


def recover_block(blocks, receiver_ids, profile, plans, encrypt_rle=False, encrypt_dc=True):
    if len(receiver_ids) < profile["k1"] or sum(x <= profile["s"] for x in receiver_ids) < profile["t"]:
        raise ValueError("未达到基础授权：需要核心数 >= t 且总人数 >= k1")
    if len({len(block) for block in blocks}) != 1:
        raise ValueError("份额块符号数量不一致")
    position = 0
    restored = []
    for token_index, (symbol, amplitude) in enumerate(blocks[0]):
        if not amplitude:
            restored.append((symbol, amplitude))
            position = advance_position(symbol, position)
            continue
        is_ac = isinstance(symbol, str)
        run = None
        if is_ac and encrypt_rle:
            run_values = [int(block[token_index][0][0], 16) for block in blocks]
            run = plans[(profile["k1"], 4)].recover(run_values, receiver_ids)
            symbol = f"{run:x}{symbol[1]}"
        position = advance_position(symbol, position, run)
        threshold = threshold_for_position(position if is_ac else 0, profile)
        if is_ac and len(receiver_ids) < threshold:
            # Keep the recovered zero run and coefficient position; the unknown
            # amplitude contributes zero only to this preview, never to its shares.
            restored.append((symbol, ""))
            continue
        if is_ac or encrypt_dc:
            values = [int(block[token_index][1], 2) for block in blocks]
            value = plans[(threshold, len(amplitude))].recover(values, receiver_ids)
            amplitude = format(value, f"0{len(amplitude)}b")
        restored.append((symbol, amplitude))
    return tokens_to_order(restored)


def _write_image(path, image):
    ok, encoded = cv2.imencode(Path(path).suffix, image)
    if not ok:
        raise OSError(f"图像写入失败：{path}")
    Path(path).write_bytes(encoded.tobytes())


def _read_share(path, shape, experiment_id, participant_id):
    data = Path(path).read_bytes()
    header_size = struct.calcsize(">5s16sBHH")
    if len(data) < header_size:
        raise ValueError("份额文件头不完整")
    magic, session, participant, height, width = struct.unpack(">5s16sBHH", data[:header_size])
    if (magic != b"JSHF1" or session != uuid.UUID(experiment_id).bytes
            or participant != participant_id or [height, width] != shape[:2]):
        raise ValueError("份额版本、实验 ID、参与者 ID 或图像尺寸不匹配")
    offset = header_size
    streams = []
    for _ in range(3):
        if offset + 4 > len(data):
            raise ValueError("份额通道长度不完整")
        bits = struct.unpack(">I", data[offset:offset+4])[0]
        offset += 4
        byte_count = (bits + 7) // 8
        if offset + byte_count > len(data):
            raise ValueError("份额通道数据不完整")
        stream = "".join(format(value, "08b") for value in data[offset:offset+byte_count])[:bits]
        streams.append(stream)
        offset += byte_count
    if offset != len(data):
        raise ValueError("份额文件含多余数据")
    return streams


def _write_jpeg_block(writer, tokens, encrypt_rle, encrypt_dc):
    dc_size, dc_bits = tokens[0]
    if dc_size and encrypt_dc:
        # A width of at most eleven gives absolute DC in [-1024, 1023]
        # and consecutive DC differences in [-2047, 2047].
        dc = int(dc_bits, 2) - (1 << (len(dc_bits) - 1))
    else:
        dc = standard_jpeg.amplitude_value(dc_bits[:dc_size])
    metadata = bytearray((dc_size,))
    scan_tokens = []
    for symbol, bits in tokens[1:]:
        width = len(bits)
        if width:
            run, size = int(symbol[0], 16), int(symbol[1], 16)
            if width > 10:
                raise ValueError("AC 幅值份额超出 8 位基线 JPEG 类别")
            # The JPEG scan keeps a legal block layout. A shared RUN value
            # can be any nibble, so carry it separately in the JPEG APP15.
            scan_run = 0 if encrypt_rle else run
            metadata.append(size | ((run << 4) if encrypt_rle else 0))
            scan_tokens.append((scan_run << 4 | width, bits))
        else:
            scan_tokens.append((int(symbol, 16), bits))
    writer.add_block(dc, scan_tokens, metadata)


def _read_jpeg_share(path, shape, profile, metadata, participant):
    blocks, token_data = standard_jpeg.read_coefficients(
        path, shape, _jpeg_tables(metadata["alpha"]), metadata["experiment_id"], participant,
    )
    encrypt_dc = metadata["encrypt_dc"]
    encrypt_rle = metadata["encrypt_rle"]
    minimum_width = max(2, profile["n"].bit_length())
    layers = [[], [], []]
    offset = 0
    for channel, dc, scan_tokens in blocks:
        if offset >= len(token_data):
            raise ValueError("DC 幅值类别缺失")
        size = token_data[offset]
        offset += 1
        dc_bits = ""
        if size > 11 or not -1024 <= dc <= 1023:
            raise ValueError("DC 系数或原始类别超出 JPEG-ESIS 范围")
        if size and encrypt_dc:
            width = max(minimum_width, size)
            value = dc + (1 << (width - 1))
            if not 0 <= value < 1 << width:
                raise ValueError("DC 份额超出对应的有限域")
            dc_bits = f"{value:0{width}b}"
        else:
            dc_bits = standard_jpeg.amplitude_bits(dc)
            if len(dc_bits) != size:
                raise ValueError("未共享的 DC 系数与原始类别不一致")
            if size:
                dc_bits = dc_bits.ljust(max(size, minimum_width), "0")
        tokens = [(size, dc_bits)]
        for symbol, bits in scan_tokens:
            if symbol == 0xF0:
                tokens.append(("f0", ""))
                continue
            if offset >= len(token_data):
                raise ValueError("AC 幅值类别或游程份额缺失")
            entry = token_data[offset]
            offset += 1
            size = entry & 15
            expected_width = max(minimum_width, size)
            if not 1 <= size <= 10 or len(bits) != expected_width:
                raise ValueError("AC 份额位宽与原始幅值类别不一致")
            if encrypt_rle:
                if symbol >> 4:
                    raise ValueError("游程共享文件的 JPEG 扫描游程必须为零")
                run = entry >> 4
            else:
                if entry >> 4:
                    raise ValueError("JPEG-ESIS 幅值类别字段无效")
                run = symbol >> 4
            tokens.append((f"{run:x}{size:x}", bits))
        tokens.append(("00", ""))
        layers[channel].append(tokens)
    if offset != len(token_data):
        raise ValueError("JPEG-ESIS APP15 有未使用的类别或游程数据")
    return layers


def recover_experiment(experiment_dir, receiver_ids, output_dir=None):
    """Recover using only saved public metadata and the selected share files."""
    root = Path(experiment_dir)
    metadata = json.loads((root / "scheme.json").read_text(encoding="utf-8"))
    version = metadata.get("version")
    if version not in (LEGACY_VERSION, JPEG_VERSION):
        raise ValueError("不支持的融合实验文件版本")
    profile = make_profile(**metadata["profile"])
    ids = sorted(receiver_ids)
    if (not ids or len(set(ids)) != len(ids)
            or any(type(x) is not int or not 1 <= x <= profile["n"] for x in ids)):
        raise ValueError("恢复 ID 必须互不重复且位于 1..n")
    core_count = sum(x <= profile["s"] for x in ids)
    if core_count < profile["t"] or len(ids) < profile["k1"]:
        raise ValueError("未达到基础授权：需要核心数 >= t 且总人数 >= k1")
    plans = {}
    for entry in metadata["plans"]:
        threshold, width = entry["threshold"], entry["width"]
        if not profile["k1"] <= threshold <= profile["k2"]:
            raise ValueError("保存的共享矩阵门限不在 k1..k2 内")
        if entry.get("modulus") != GenSu(width):
            raise ValueError("保存的有限域多项式不匹配")
        plans[(threshold, width)] = plan_from_matrix(
            profile["t"], profile["s"], threshold, profile["n"], width, entry["matrix"]
        )
    shape = metadata["shape"]
    block_count = math.ceil(shape[0] / 8) * math.ceil(shape[1] / 8)
    participant_layers = []
    for participant in ids:
        if version == JPEG_VERSION:
            path = root / "shares" / f"shadow{participant}.jpeg"
            layers = _read_jpeg_share(path, shape, profile, metadata, participant)
        else:
            path = root / "shares" / f"shadow{participant}.jshare"
            payload = _read_share(path, shape, metadata["experiment_id"], participant)
            layers = [sequence.sequence_decode(
                payload[channel], profile["n"], dc_func=DECODERS[channel][0],
                ac_func=DECODERS[channel][1],
            ) for channel in range(3)]
        if any(len(layer) != block_count for layer in layers):
            raise ValueError("份额的频率块数量与尺寸不一致")
        participant_layers.append(layers)
    recovered = []
    for channel in range(3):
        orders = []
        for block_index in range(block_count):
            blocks = [layers[channel][block_index] for layers in participant_layers]
            orders.append(recover_block(
                blocks, ids, profile, plans, metadata["encrypt_rle"], metadata["encrypt_dc"]
            ))
        recovered.append(orders)
    image = render_coefficients(recovered, shape, metadata["alpha"], baseline_jpeg=version == JPEG_VERSION)
    name = f"core{core_count}_total{len(ids)}_ids_" + "_".join(map(str, ids))
    destination = Path(output_dir) if output_dir is not None else root / "recoveries" / name
    destination.mkdir(parents=True, exist_ok=True)
    _write_image(destination / "recover.jpeg", image)
    _write_image(destination / "recover.png", image)
    return recovered, image, destination


def run_experiment(t, s, k1, k2, n, input_path, recover_groups=None,
                   output_dir=None, encrypt_rle=False, encrypt_dc=True,
                   alpha=1.0, ac_band_ends=None):
    profile = make_profile(t, s, k1, k2, n, ac_band_ends)
    input_path = Path(input_path)
    if not input_path.is_absolute():
        input_path = PROJECT / input_path
    image, source = source_coefficients(input_path, alpha, baseline_jpeg=True)
    root = Path(output_dir) if output_dir is not None else (
        PROJECT / "rst" / "standard_jpeg" / f"t{t}_s{s}_k1_{k1}_k2_{k2}_n{n}"
        / f"{input_path.stem}_rl{int(encrypt_rle)}_dc{int(encrypt_dc)}"
    )
    root.mkdir(parents=True, exist_ok=True)
    payload_dir = root / "shares"
    result_dir = root / "recoveries"
    payload_dir.mkdir(exist_ok=True)
    result_dir.mkdir(exist_ok=True)
    cache_dir = root / "access_plans"
    started = time.perf_counter()
    needed = plans_needed(source, profile, encrypt_rle, encrypt_dc)
    plans = {(threshold, width): _plan(profile, threshold, width, cache_dir)
             for threshold, width in needed}
    preparation_seconds = time.perf_counter() - started
    print(f"严格门限方案准备完成：{len(plans)} 个已验证矩阵，{preparation_seconds:.3f} 秒")

    started = time.perf_counter()
    experiment_id = str(uuid.uuid4())
    tables = _jpeg_tables(alpha)
    writers = [standard_jpeg.CoefficientWriter(image.shape, tables, experiment_id, participant)
               for participant in range(1, n + 1)]
    for mcu in zip(*source):
        for order in mcu:
            shared = share_block(encode_order(order, n), profile, plans, encrypt_rle, encrypt_dc)
            for writer, tokens in zip(writers, shared):
                _write_jpeg_block(writer, tokens, encrypt_rle, encrypt_dc)
    for index, writer in enumerate(writers, 1):
        writer.write(payload_dir / f"shadow{index}.jpeg")
    del writers
    sharing_seconds = time.perf_counter() - started
    reference = render_coefficients(source, image.shape, alpha, baseline_jpeg=True)
    _write_image(root / "reference.jpeg", reference)
    manifest = dict(version=JPEG_VERSION, profile=profile,
                    shape=list(image.shape), alpha=alpha, encrypt_rle=encrypt_rle,
                    encrypt_dc=encrypt_dc,
                    plans=[dict(threshold=key[0], width=key[1], modulus=GenSu(key[1]), matrix=plan.matrix,
                                validation=plan.validation_summary) for key, plan in plans.items()],
                    experiment_id=experiment_id,
                    payload_format="8-bit baseline JPEG, 4:4:4 with JPEG-ESIS APP15")
    (root / "scheme.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if recover_groups is None:
        core_ids = list(range(1, s+1))
        ordinary_ids = list(range(s+1, n+1))
        recover_groups = []
        for threshold in range(k1, k2+1):
            core_count = max(t, threshold - len(ordinary_ids))
            recover_groups.append(core_ids[:core_count] + ordinary_ids[:threshold-core_count])
    results = []
    for receiver_ids in recover_groups:
        receiver_ids = sorted(receiver_ids)
        if (not receiver_ids or len(set(receiver_ids)) != len(receiver_ids)
                or any(type(x) is not int or not 1 <= x <= n for x in receiver_ids)):
            raise ValueError("恢复 ID 必须互不重复且位于 1..n")
        core_count = sum(x <= s for x in receiver_ids)
        result = dict(receiver_ids=receiver_ids, core_count=core_count, total_count=len(receiver_ids))
        if core_count < t or len(receiver_ids) < k1:
            result.update(status="unauthorized", reason="核心不足 t 或总人数不足 k1")
            print(f"恢复 ID {receiver_ids}：未达到基础门限，不生成恢复图")
            results.append(result)
            continue
        started = time.perf_counter()
        recovered, recovered_image, destination = recover_experiment(root, receiver_ids)
        cutoff = max(end for index, end in enumerate(profile["ac_band_ends"])
                     if k1+index <= len(receiver_ids))
        expected = [[[value if position <= cutoff else 0 for position, value in enumerate(order)]
                     for order in layer] for layer in source]
        exact = recovered == expected
        if not exact:
            raise AssertionError(f"恢复系数与授权频段参考不一致：{receiver_ids}")
        result.update(status="complete" if len(receiver_ids) >= k2 else "progressive",
                      ac_prefix=cutoff, coefficient_exact=exact,
                      mse_to_compressed_reference=float(np.mean((reference.astype(float)-recovered_image)**2)),
                      psnr_to_input=float(cv2.PSNR(image, recovered_image)),
                      recovery_seconds=time.perf_counter()-started,
                      image=str(destination / "recover.jpeg"))
        results.append(result)
        print(f"恢复 ID {receiver_ids}：AC 1..{cutoff}，系数核对通过，输出 {destination}")
    # Reference images and quality metrics stay in the local experiment output;
    # the public decoder configuration contains no secret-dependent checksums
    # or quality scores. Distribute only scheme.json and the selected shares.
    report = dict(profile=profile, results=results, input_name=input_path.name,
                  preparation_seconds=preparation_seconds, sharing_seconds=sharing_seconds)
    (root / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"实验结果目录：{root.resolve()}")
    return root, report
