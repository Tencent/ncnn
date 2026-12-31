# Copyright 2026 Tencent
# SPDX-License-Identifier: BSD-3-Clause

"""Print a ComfyUI weight mapping for a Z-Image-Turbo transformer graph."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('param')
    parser.add_argument('group', choices=['context_refiner', 'noise_refiner', 'layers'])
    args = parser.parse_args()

    gemms = []
    norms = []
    for line in Path(args.param).read_text().splitlines()[2:]:
        fields = line.split()
        if not fields:
            continue
        if fields[0] == 'Gemm':
            params = dict(x.split('=', 1) for x in fields if '=' in x)
            gemms.append((fields[1], int(params['8'])))
        if fields[0] == 'RMSNorm':
            norms.append(fields[1])

    linear = ['attention.qkv'] * 3 + ['attention.out', 'feed_forward.w1', 'feed_forward.w3', 'feed_forward.w2']
    if args.group != 'context_refiner':
        linear.insert(0, 'adaLN_modulation.0')
    norm = ['attention_norm1', 'attention.q_norm', 'attention.k_norm', 'attention_norm2', 'ffn_norm1', 'ffn_norm2']
    blocks, remainder = divmod(len(gemms), len(linear))
    if not blocks or remainder or len(norms) != blocks * len(norm):
        parser.error('unexpected transformer layout')

    for i in range(blocks):
        prefix = f'{args.group}.{i}.'
        offsets = {}
        for j, module in enumerate(linear):
            name, n = gemms[i * len(linear) + j]
            first_row = offsets.get(module, 0)
            print(name, prefix + module, first_row)
            offsets[module] = first_row + n
        for j, module in enumerate(norm):
            print(norms[i * len(norm) + j], prefix + module + '.weight')


if __name__ == '__main__':
    main()
