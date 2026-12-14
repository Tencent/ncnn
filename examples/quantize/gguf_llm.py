# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

"""Generate GGUF mappings for the Qwen2.5, Qwen3 and TinyLlama benchmark graphs."""

import argparse
from pathlib import Path


def layers(path, kind):
    for line in Path(path).read_text().splitlines()[2:]:
        fields = line.split()
        if fields and fields[0] == kind:
            yield fields[1], dict(x.split('=', 1) for x in fields if '=' in x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('decoder')
    parser.add_argument('projection')
    parser.add_argument('prefix')
    parser.add_argument('--tied', action='store_true', help='reuse token_embd.weight for the output projection')
    parser.add_argument('--interleaved', action='store_true', help='use adjacent RoPE pairs for permuted GGUF Q/K weights')
    args = parser.parse_args()

    gemms = list(layers(args.decoder, 'Gemm'))
    norms = list(layers(args.decoder, 'RMSNorm'))
    linear = ['attn_q', 'attn_k', 'attn_v', 'attn_output', 'ffn_gate', 'ffn_up', 'ffn_down']
    blocks, remainder = divmod(len(gemms), len(linear))
    if not blocks or remainder or len(norms) not in (2 * blocks + 1, 4 * blocks + 1):
        parser.error('unexpected decoder layout')

    norm = ['attn_norm', 'ffn_norm']
    if len(norms) == 4 * blocks + 1:
        norm = ['attn_norm', 'attn_q_norm', 'attn_k_norm', 'ffn_norm']

    rows = []
    for i, (name, params) in enumerate(gemms):
        block, j = divmod(i, len(linear))
        tensor = f'blk.{block}.{linear[j]}'
        row = f'{name} {tensor}.weight'
        if params.get('6') == '1' and params.get('10') == '4':
            row += f' {tensor}.bias'
        rows.append(row)
    for i, (name, _) in enumerate(norms[:-1]):
        block, j = divmod(i, len(norm))
        rows.append(f'{name} blk.{block}.{norm[j]}.weight')
    rows.append(f'{norms[-1][0]} output_norm.weight')

    (proj, params), = layers(args.projection, 'Gemm')
    vocab = int(params['8'])
    hidden = int(params['9'])
    output = 'token_embd.weight' if args.tied else 'output.weight'
    lines = Path(args.decoder).read_text().splitlines()
    if args.interleaved:
        for i, line in enumerate(lines):
            fields = line.split()
            if fields and fields[0] == 'RotaryEmbed':
                lines[i] = ' '.join(x for x in fields if not x.startswith('0=')) + ' 0=1'
    Path(args.prefix + '.decoder.param').write_text('\n'.join(lines) + '\n')
    Path(args.prefix + '.decoder.map').write_text('\n'.join(rows) + '\n')
    Path(args.prefix + '.proj_out.map').write_text(f'{proj} {output}\n')
    Path(args.prefix + '.embed.map').write_text('embed token_embd.weight\n')
    Path(args.prefix + '.embed.param').write_text(
        '7767517\n2 2\nInput in0 0 1 in0\n'
        f'Embed embed 1 1 in0 out0 0={hidden} 1={vocab} 3={hidden * vocab}\n')


if __name__ == '__main__':
    main()
