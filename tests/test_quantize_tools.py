# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


header = '7767517\n2 2\nInput in0 0 1 x\n'
gemm = 'Gemm g 1 1 x y 3=1 5=1 6=1 8=3 9=32'
values = [-127, 127] + list(range(30))
codes = struct.pack('<96b', *(values + [0] * 32 + values))
descales = struct.pack('<4e', 1., 0., 0.5, 0.)


def run(work, *args, fail=False):
    result = subprocess.run(args, cwd=work)
    if result.returncode < 0 or (result.returncode == 0) == fail:
        raise RuntimeError('unexpected return code %d for %s' % (result.returncode, args))


def check_model(work, optimize, prefix, mode, rotation=0):
    param = prefix + '.param'
    model = prefix + '.bin'
    fields = (work / param).read_text().split()
    assert '18=%d' % mode in fields
    if rotation:
        assert '23=%d' % rotation in fields
    else:
        assert not any(f.startswith('23=') for f in fields)
    run(work, optimize, param, model, 'copy.param', 'copy.bin', '0')
    assert (work / 'copy.bin').read_bytes() == (work / model).read_bytes()
    assert (work / 'copy.param').read_text().split() == fields


def test_dit(work, dit, table, optimize):
    cases = [
        (400, 0, ['bits=4', 'block=32', 'method=mseclip']),
        (600, 0, ['bits=6', 'block=32', 'method=mseclip']),
        (901, 0, ['convrot=0', 'act=float']),
        (902, 0, ['convrot=0', 'act=int8']),
        (901, 16, ['convrot=16', 'act=float']),
        (902, 16, ['convrot=16', 'act=int8']),
    ]
    for mode, rotation, args in cases:
        run(work, dit, 'in.param', 'in.bin', 'out.param', 'out.bin', *args)
        check_model(work, optimize, 'out', mode, rotation)
        run(work, table, 'in.param', 'in.bin', 'dit.table', *args)
        run(work, dit, 'in.param', 'in.bin', 'tab.param', 'tab.bin', 'dit.table')
        for ext in ('.param', '.bin'):
            assert (work / ('out' + ext)).read_bytes() == (work / ('tab' + ext)).read_bytes()

    # Old tables omit the activation type and infer it from the rotation.
    for rotation in (0, 16):
        (work / 'dit.table').write_text('g bits=8 block=0 convrot=%d method=minmax N=3 K=32\n' % rotation)
        run(work, dit, 'in.param', 'in.bin', 'out.param', 'out.bin', 'dit.table')
        check_model(work, optimize, 'out', 902 if rotation else 901, rotation)
    run(work, dit, 'in.param', 'in.bin', 'out.param', 'out.bin', 'bits=4', 'act=int8', fail=True)
    for arg in ('bits=4x', 'block=', 'convrot=-1', 'act=fp16'):
        run(work, dit, 'in.param', 'in.bin', 'out.param', 'out.bin', arg, fail=True)
    for fields in ('act=fp16 method=minmax N=3', 'act=int8 N=3', 'method=minmax N=3x', 'method=minmax n=3'):
        (work / 'dit.table').write_text('g bits=8 block=0 convrot=0 %s K=32\n' % fields)
        run(work, dit, 'in.param', 'in.bin', 'out.param', 'out.bin', 'dit.table', fail=True)


def test_dit_table(work, dit, table):
    (work / 'two.param').write_text(header.replace('2 2', '3 3') + gemm + ' 10=-1\n'
                                    'Gemm g2 1 1 y z 3=1 5=1 6=1 8=2 9=3 10=-1\n')
    (work / 'two.bin').write_bytes((work / 'in.bin').read_bytes() + struct.pack('<I6f', 0, *([0.25] * 6)))
    path = work / 'two.table'
    run(work, table, 'two.param', 'two.bin', 'two.table', 'convrot=auto')
    saved = path.read_bytes()
    assert b'\r' not in saved
    assert saved.splitlines()[1] == b'g2 keep'
    run(work, table, 'two.param', 'two.bin', 'two.table', 'convrot=16', fail=True)
    assert path.read_bytes() == saved
    run(work, dit, 'two.param', 'two.bin', 'two-out.param', 'two-out.bin', 'two.table')
    path.write_bytes(saved.splitlines(keepends=True)[0])
    run(work, dit, 'two.param', 'two.bin', 'two-out.param', 'two-out.bin', 'two.table', fail=True)
    path.unlink()
    run(work, table, 'two.param', 'two.bin', 'two.table', 'convrot=16', fail=True)
    assert not path.exists() and not list(work.glob('two.table.*'))


def test_q8_0(work, llm, optimize):
    run(work, llm, 'in.param', 'in.bin', 'out.param', 'out.bin', 'format=q8_0')
    check_model(work, optimize, 'out', 900)
    assert (work / 'out.bin').read_bytes() == codes + descales
    run(work, optimize, 'out.param', 'out.bin', 'bad.param', '.', '0', fail=True)
    (work / 'transpose.param').write_text(header + gemm.replace('3=1', '3=0') + ' 10=-1\n')
    transposed = [v for x in values for v in (x, 0, x * 0.5)]
    (work / 'transpose.bin').write_bytes(struct.pack('<I96f', 0, *transposed))
    run(work, llm, 'transpose.param', 'transpose.bin', 'out.param', 'out.bin', 'format=q8_0')
    check_model(work, optimize, 'out', 900)
    assert (work / 'out.bin').read_bytes() == codes + descales
    run(work, llm, 'in.param', 'in.bin', 'out.param', 'out.bin', 'bits=8', 'block=32')
    check_model(work, optimize, 'out', 800)
    run(work, llm, 'in.param', 'in.bin', 'out.param', 'out.bin', 'format=unknown', fail=True)
    run(work, llm, 'in.param', 'in.bin', 'out.param', 'out.bin', 'format=q8_0', 'block=64', fail=True)
    run(work, llm, 'in.param', 'in.bin', 'out.param', 'out.param', 'format=q8_0', fail=True)
    (work / 'rotation.param').write_text(header + gemm + ' 10=-1 23=16\n')
    run(work, llm, 'rotation.param', 'in.bin', 'out.param', 'out.bin', 'format=q8_0', fail=True)

    run(work, llm, 'embed.param', 'in.bin', 'out.param', 'out.bin', 'format=q8_0')
    check_model(work, optimize, 'out', 900)
    assert (work / 'out.bin').read_bytes() == codes + descales

    # Finite fp32 weights can require a multiplier outside the fp16 range.
    (work / 'large.bin').write_bytes(struct.pack('<I96f', 0, *([1.e7] * 96)))
    for param in ('in.param', 'embed.param'):
        run(work, llm, param, 'large.bin', 'large.param', 'large.bin.out', 'format=q8_0', fail=True)
        assert not (work / 'large.param').exists() and not (work / 'large.bin.out').exists()


def test_q4_0(work, llm, optimize):
    # both signs of the multiplier are needed to represent these rows exactly
    row = [8, -7] + [1] * 30
    (work / 'in.bin').write_bytes(struct.pack('<I96f', 0, *(row + [-x for x in row] + [0] * 32)))
    packed = (b'\x78' + b'\xff' * 15) * 2 + bytes(16)
    for param in ('in.param', 'embed.param'):
        for method in ('minmax', 'mseclip'):
            run(work, llm, param, 'in.bin', 'out.param', 'out.bin', 'format=q4_0', 'method=' + method)
            check_model(work, optimize, 'out', 903)
            assert (work / 'out.bin').read_bytes() == packed + struct.pack('<4e', -1., 1., 0., 0.)


def test_qweight(work, llm):
    (work / 'llm.table').write_text('g_param_1 bits=8 block=32 method=gptq qweight=g.bin 1 1 1\n')
    for data in (codes, codes[:-1], codes + bytes(1)):
        (work / 'g.bin').write_bytes(data)
        run(work, llm, 'in.param', 'in.bin', 'out.param', 'out.bin', 'llm.table', fail=len(data) != len(codes))


def test_gguf(work, gguf, optimize, has_rmsnorm):
    # Three Q8_0 blocks followed by aligned fp32 biases for Gemm and Embed.
    weight = b''.join(descales[2*i:2*i+2] + codes[32*i:32*i+32] for i in range(3))
    bias = struct.pack('<3f', 1., 2., 3.)
    embed_bias = struct.pack('<32f', *values)
    data = struct.pack('<4sIQQ', b'GGUF', 3, 3, 0)
    data += struct.pack('<Q1sIQQIQ', 1, b'w', 2, 32, 3, 8, 0)
    data += struct.pack('<Q1sIQIQ', 1, b'b', 1, 3, 0, 128)
    data += struct.pack('<Q1sIQIQ', 1, b'e', 1, 32, 0, 160)
    data = data.ljust(160, b'\0') + weight.ljust(128, b'\0') + bias.ljust(32, b'\0') + embed_bias
    (work / 'in.gguf').write_bytes(data)
    (work / 'bias.param').write_text(header + gemm + ' 10=4\n')
    (work / 'map').write_text('g w b  # projection with bias\n')
    run(work, gguf, 'in.gguf', 'bias.param', 'mapped.param', 'map', 'map', fail=True)
    run(work, gguf, 'in.gguf', 'bias.param', 'mapped.param', 'mapped.bin', 'map')
    check_model(work, optimize, 'mapped', 900)
    assert (work / 'mapped.bin').read_bytes() == codes + bytes(4) + bias + descales
    (work / 'map').write_text('emb w\n')
    run(work, gguf, 'in.gguf', 'embed.param', 'mapped.param', 'mapped.bin', 'map')
    check_model(work, optimize, 'mapped', 900)
    assert (work / 'mapped.bin').read_bytes() == codes + descales
    (work / 'embed_bias.param').write_text(header + 'Embed emb 1 1 x y 0=32 1=3 2=1 3=96\n')
    (work / 'map').write_text('emb w e\n')
    run(work, gguf, 'in.gguf', 'embed_bias.param', 'mapped.param', 'mapped.bin', 'map')
    check_model(work, optimize, 'mapped', 900)
    assert (work / 'mapped.bin').read_bytes() == codes + embed_bias + descales
    (work / 'map').write_text('g w\n')
    run(work, gguf, 'in.gguf', 'bias.param', 'mapped.param', 'mapped.bin', 'map', fail=True)
    run(work, gguf, 'in.gguf', 'in.param', 'mapped.param', 'mapped.bin', fail=True)
    (work / 'bad.param').write_text(header + gemm + ' 10=-1 13=2\n')
    run(work, gguf, 'in.gguf', 'bad.param', 'mapped.param', 'mapped.bin', 'map', fail=True)
    run(work, gguf, 'in.gguf', 'in.param', 'mapped.param', 'mapped.bin', 'map')
    assert (work / 'mapped.bin').read_bytes() == codes + descales

    # A dynamic Gemm does not consume any weights and must retain its layout.
    (work / 'dynamic.param').write_text('7767517\n4 4\nInput in0 0 1 a\nInput in1 0 1 b\n'
                                        'Gemm dyn 2 1 a b x 6=1 10=-1\n' + gemm + ' 10=-1\n')
    run(work, gguf, 'in.gguf', 'dynamic.param', 'mapped.param', 'mapped.bin', 'map')
    lines = (work / 'mapped.param').read_text().splitlines()
    assert '18=' not in lines[4] and '3=1' not in lines[4]
    assert (work / 'mapped.bin').read_bytes() == codes + descales

    if has_rmsnorm:
        (work / 'norm.param').write_text(header + 'RMSNorm norm 1 1 x y 0=32 2=1\n')
        (work / 'map').write_text('norm e\n')
        run(work, gguf, 'in.gguf', 'norm.param', 'mapped.param', 'mapped.bin', 'map')
        assert (work / 'mapped.bin').read_bytes() == embed_bias


def test_gguf_k(work, gguf, optimize):
    # high bits of the last four scale/min pairs share bytes with the first four
    scales = bytes([1, 5, 2, 6, 3, 7, 4, 8, 49, 41, 34, 26, 19, 11, 4, 60])
    q4 = q6 = packed4 = packed6 = d4 = d6 = scales6 = b''
    for g in range(4):
        # two blocks in each of two rows, with different codes in each half
        d = (g + 1) / 8
        v = [(i * 7 + i // 16 + g) % 16 for i in range(256)]
        q4 += struct.pack('<2e', d, 0.25) + bytes.fromhex('c1 82 43 04 85 46 07 c8 91 a2 b3 c4')
        q4 += bytes(v[k + i] | v[k + i + 32] << 4 for k in range(0, 256, 64) for i in range(32))
        packed4 += bytes(v[i] | v[i + 1] << 4 for i in range(0, 256, 2))
        d4 += struct.pack('<2f', d, 0.25)

        # each byte of high bits spans four groups of 32 weights
        v = [(i * 13 + i // 32 + g) % 64 for i in range(256)]
        q6 += bytes((v[k + i] & 15) | (v[k + i + 64] & 15) << 4 for k in (0, 128) for i in range(64))
        q6 += bytes(sum((v[k + i + j * 32] >> 4) << (2 * j) for j in range(4)) for k in (0, 128) for i in range(32))
        scale = bytes(range(g * 16, g * 16 + 16))
        q6 += scale + struct.pack('<e', -d)
        packed6 += sum((q ^ 32) << (6 * i) for i, q in enumerate(v)).to_bytes(192, 'little')
        d6 += struct.pack('<f', -d)
        scales6 += scale

    (work / 'in.param').write_text(header + 'Gemm g 1 1 x y 3=1 5=1 6=1 8=2 9=512 10=-1\n')
    (work / 'embed.param').write_text(header + 'Embed g 1 1 x y 0=512 1=2 3=1024\n')
    (work / 'map').write_text('g w\n')
    for dtype, mode, block, expected in [(12, 904, q4, packed4 + d4 + scales * 4), (14, 905, q6, packed6 + d6 + scales6)]:
        data = struct.pack('<4sIQQQ1sIQQIQ', b'GGUF', 3, 1, 0, 1, b'w', 2, 512, 2, dtype, 0)
        (work / 'in.gguf').write_bytes(data.ljust(96, b'\0') + block)
        for param in ('in.param', 'embed.param'):
            run(work, gguf, 'in.gguf', param, 'out.param', 'out.bin', 'map')
            check_model(work, optimize, 'out', mode)
            assert (work / 'out.bin').read_bytes() == expected


def test_comfy(work, comfy, optimize, has_rmsnorm):
    (work / 'map').write_text('g proj 0  # first row\n')
    scales = struct.pack('<3f', 1., 0., 0.5)
    for full in (True, False):
        config = json.dumps(dict(format='int8_tensorwise', convrot=True, convrot_groupsize=16,
                                 full_precision_matrix_mult=full)).encode()
        tensors = {}
        data = b''
        for name, dtype, shape, buf in [('weight', 'I8', [3, 32], codes),
                                        ('weight_scale', 'F32', [3, 1], scales),
                                        ('comfy_quant', 'U8', [len(config)], config)]:
            tensors['proj.' + name] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data) + len(buf)])
            data += buf
        meta = json.dumps(tensors).encode()
        (work / 'in.safetensors').write_bytes(struct.pack('<Q', len(meta)) + meta + data)
        run(work, comfy, 'in.param', 'in.bin', 'in.safetensors', 'out.param', 'out.bin', 'map')
        check_model(work, optimize, 'out', 901 if full else 902, 16)
        assert (work / 'out.bin').read_bytes() == codes + scales

        run(work, comfy, 'in.param', '-', 'in.safetensors', 'out.param', 'out.bin', 'map')
        assert (work / 'out.bin').read_bytes() == codes + scales

    if not has_rmsnorm:
        return

    # Read an affine norm and a slice of the fused projection without a base model.
    (work / 'norm.param').write_text(header.replace('2 2', '3 3') + 'RMSNorm norm 1 1 x z 0=32 2=1\n'
                                     + gemm.replace('x y', 'z y').replace('8=3', '8=2') + ' 10=-1\n')
    gamma = struct.pack('<32f', *values)
    tensors['norm.weight'] = dict(dtype='F16', shape=[32], data_offsets=[len(data), len(data) + 64])
    meta = json.dumps(tensors).encode()
    (work / 'norm.safetensors').write_bytes(struct.pack('<Q', len(meta)) + meta + data + struct.pack('<32e', *values))
    (work / 'map').write_text('norm norm.weight\ng proj 1\n')
    run(work, comfy, 'norm.param', '-', 'norm.safetensors', 'out.param', 'out.bin', 'map')
    check_model(work, optimize, 'out', 902, 16)
    assert (work / 'out.bin').read_bytes() == gamma + codes[32:] + scales[4:]
    for rows in ('g proj 1\n', 'norm norm.weight\n', 'norm norm.weight\ng proj 2\n',
                 'norm norm.weight\ng proj\n', 'norm norm.weight 0\ng proj 1\n'):
        (work / 'map').write_text(rows)
        run(work, comfy, 'norm.param', '-', 'norm.safetensors', 'out.param', 'out.bin', 'map', fail=True)


def test_comfy_w4a8(work, comfy, optimize):
    (work / 'map').write_text('g proj 1\n')
    config = json.dumps(dict(format='asym_w4a8_int8', convrot_groupsize=16)).encode()
    channels = struct.pack('<4f', 1., 2., 3., 4.)
    rel = bytes(range(56, 64))
    tensors = {}
    data = b''
    for name, dtype, shape, buf in [('weight', 'I8', [4, 16], bytes(range(64))),
                                    ('weight_s_channel', 'F32', [4], channels),
                                    ('weight_s_rel', 'F8_E4M3', [4, 2], rel),
                                    ('comfy_quant', 'U8', [len(config)], config)]:
        tensors['proj.' + name] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data) + len(buf)])
        data += buf
    meta = json.dumps(tensors).encode()
    (work / 'in.safetensors').write_bytes(struct.pack('<Q', len(meta)) + meta + data)
    run(work, comfy, 'in.param', '-', 'in.safetensors', 'out.param', 'out.bin', 'map')
    check_model(work, optimize, 'out', 906, 16)
    expected = bytes(range(16, 64)) + channels[4:] + rel[2:] + bytes(2) + struct.pack('<16f', *range(-8, 8))
    assert (work / 'out.bin').read_bytes() == expected

    tensors['proj.weight_correction'] = dict(dtype='F32', shape=[2, 4], data_offsets=[len(data), len(data) + 32])
    meta = json.dumps(tensors).encode()
    (work / 'in.safetensors').write_bytes(struct.pack('<Q', len(meta)) + meta + data + channels * 2)
    run(work, comfy, 'in.param', '-', 'in.safetensors', 'out.param', 'out.bin', 'map', fail=True)


def prepare_model(work):
    (work / 'in.param').write_text(header + gemm + ' 10=-1\n')
    (work / 'embed.param').write_text(header + 'Embed emb 1 1 x y 0=32 1=3 3=96\n')
    (work / 'in.bin').write_bytes(struct.pack('<I96f', 0, *(values + [0] * 32 + [v * 0.5 for v in values])))


def main():
    llm, dit, table, gguf, comfy, optimize = sys.argv[1:7]
    has_rmsnorm = len(sys.argv) == 7 or sys.argv[7] == '1'

    tests = [
        (test_dit, dit, table, optimize),
        (test_dit_table, dit, table),
        (test_q8_0, llm, optimize),
        (test_q4_0, llm, optimize),
        (test_qweight, llm),
        (test_gguf, gguf, optimize, has_rmsnorm),
        (test_gguf_k, gguf, optimize),
        (test_comfy, comfy, optimize, has_rmsnorm),
        (test_comfy_w4a8, comfy, optimize),
    ]
    for test, *args in tests:
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            prepare_model(work)
            test(work, *args)


if __name__ == '__main__':
    main()
