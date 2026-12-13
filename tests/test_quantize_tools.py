# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


llm, dit, table, gguf, comfy, optimize = sys.argv[1:]


def run(*args, fail=False):
    result = subprocess.run(args, cwd=work)
    if result.returncode < 0 or (result.returncode == 0) == fail:
        raise RuntimeError('unexpected return code %d for %s' % (result.returncode, args))


def check_model(prefix, mode, rotation=0):
    param = prefix + '.param'
    model = prefix + '.bin'
    fields = (work / param).read_text().split()
    assert '18=%d' % mode in fields
    if rotation:
        assert '23=%d' % rotation in fields
    else:
        assert not any(f.startswith('23=') for f in fields)
    run(optimize, param, model, 'copy.param', 'copy.bin', '0')
    assert (work / 'copy.bin').read_bytes() == (work / model).read_bytes()
    assert (work / 'copy.param').read_text().split() == fields


def test_dit():
    cases = [
        (400, 0, ['bits=4', 'block=32', 'method=mseclip']),
        (600, 0, ['bits=6', 'block=32', 'method=mseclip']),
        (901, 0, ['convrot=0', 'act=float']),
        (902, 0, ['convrot=0', 'act=int8']),
        (901, 16, ['convrot=16', 'act=float']),
        (902, 16, ['convrot=16', 'act=int8']),
    ]
    for mode, rotation, args in cases:
        run(dit, 'in.param', 'in.bin', 'out.param', 'out.bin', *args)
        check_model('out', mode, rotation)
        run(table, 'in.param', 'in.bin', 'dit.table', *args)
        run(dit, 'in.param', 'in.bin', 'tab.param', 'tab.bin', 'dit.table')
        for ext in ('.param', '.bin'):
            assert (work / ('out' + ext)).read_bytes() == (work / ('tab' + ext)).read_bytes()

    # Old tables omit the activation type and infer it from the rotation.
    for rotation in (0, 16):
        (work / 'dit.table').write_text('g bits=8 block=0 convrot=%d method=minmax N=3 K=32\n' % rotation)
        run(dit, 'in.param', 'in.bin', 'out.param', 'out.bin', 'dit.table')
        check_model('out', 902 if rotation else 901, rotation)
    run(dit, 'in.param', 'in.bin', 'out.param', 'out.bin', 'bits=4', 'act=int8', fail=True)
    for arg in ('bits=4x', 'block=', 'convrot=-1', 'act=fp16'):
        run(dit, 'in.param', 'in.bin', 'out.param', 'out.bin', arg, fail=True)
    for fields in ('act=fp16 method=minmax N=3', 'act=int8 N=3', 'method=minmax N=3x', 'method=minmax n=3'):
        (work / 'dit.table').write_text('g bits=8 block=0 convrot=0 %s K=32\n' % fields)
        run(dit, 'in.param', 'in.bin', 'out.param', 'out.bin', 'dit.table', fail=True)


def test_q8_0():
    run(llm, 'in.param', 'in.bin', 'out.param', 'out.bin', 'format=q8_0')
    check_model('out', 900)
    assert (work / 'out.bin').read_bytes() == codes + descales
    run(optimize, 'out.param', 'out.bin', 'bad.param', '.', '0', fail=True)
    (work / 'transpose.param').write_text(header + gemm.replace('3=1', '3=0') + ' 10=-1\n')
    transposed = [v for x in values for v in (x, 0, x * 0.5)]
    (work / 'transpose.bin').write_bytes(struct.pack('<I96f', 0, *transposed))
    run(llm, 'transpose.param', 'transpose.bin', 'out.param', 'out.bin', 'format=q8_0')
    check_model('out', 900)
    assert (work / 'out.bin').read_bytes() == codes + descales
    run(llm, 'in.param', 'in.bin', 'out.param', 'out.bin', 'bits=8', 'block=32')
    check_model('out', 800)
    run(llm, 'in.param', 'in.bin', 'out.param', 'out.bin', 'format=q8_0', 'block=64', fail=True)

    (work / 'embed.param').write_text(header + 'Embed emb 1 1 x y 0=32 1=3 3=96\n')
    run(llm, 'embed.param', 'in.bin', 'out.param', 'out.bin', 'format=q8_0')
    check_model('out', 900)
    assert (work / 'out.bin').read_bytes() == codes + descales


def test_gguf():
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
    (work / 'map').write_text('g w b\n')
    run(gguf, 'in.gguf', 'bias.param', 'mapped', 'map')
    check_model('mapped.ncnn', 900)
    assert (work / 'mapped.ncnn.bin').read_bytes() == codes + bytes(4) + bias + descales
    (work / 'map').write_text('emb w\n')
    run(gguf, 'in.gguf', 'embed.param', 'mapped', 'map')
    check_model('mapped.ncnn', 900)
    assert (work / 'mapped.ncnn.bin').read_bytes() == codes + descales
    (work / 'embed_bias.param').write_text(header + 'Embed emb 1 1 x y 0=32 1=3 2=1 3=96\n')
    (work / 'map').write_text('emb w e\n')
    run(gguf, 'in.gguf', 'embed_bias.param', 'mapped', 'map')
    check_model('mapped.ncnn', 900)
    assert (work / 'mapped.ncnn.bin').read_bytes() == codes + embed_bias + descales
    (work / 'map').write_text('g w\n')
    run(gguf, 'in.gguf', 'bias.param', 'mapped', 'map', fail=True)


def test_comfy():
    (work / 'map').write_text('g proj 0\n')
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
        run(comfy, 'in.param', 'in.bin', 'in.safetensors', 'out.param', 'out.bin', 'map')
        check_model('out', 901 if full else 902, 16)
        assert (work / 'out.bin').read_bytes() == codes + scales


with tempfile.TemporaryDirectory() as directory:
    work = Path(directory)
    header = '7767517\n2 2\nInput in0 0 1 x\n'
    gemm = 'Gemm g 1 1 x y 3=1 5=1 6=1 8=3 9=32'
    (work / 'in.param').write_text(header + gemm + ' 10=-1\n')
    values = [-127, 127] + list(range(30))
    codes = struct.pack('<96b', *(values + [0] * 32 + values))
    descales = struct.pack('<4e', 1., 0., 0.5, 0.)
    (work / 'in.bin').write_bytes(struct.pack('<I96f', 0, *(values + [0] * 32 + [v * 0.5 for v in values])))
    test_dit()
    test_q8_0()
    test_gguf()
    test_comfy()
