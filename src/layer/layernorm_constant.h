// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_LAYERNORM_CONSTANT_H
#define NCNN_LAYERNORM_CONSTANT_H

// A constant sequence normalizes to zero. Repeated addition followed by
// division can round its mean away from the input, especially for small eps.
// In packed layout each lane is a separate sequence.
static inline bool layernorm_constant(float* ptr, const float* beta, float eps, int elemcount, int elempack)
{
    if (elemcount <= 0 || eps <= 0.f)
        return false;

    const size_t stride = (size_t)elempack * sizeof(float);
    if (elemcount > 1 && (ptr[0] != ptr[elempack] || memcmp(ptr, ptr + elempack, (elemcount - 1) * stride) != 0))
        return false;

    // Leave non-finite input to the regular arithmetic path, even under fast-math.
    for (int j = 0; j < elempack; j++)
    {
        unsigned int bits;
        memcpy(&bits, ptr + j, sizeof(float));
        if ((bits & 0x7f800000u) == 0x7f800000u)
            return false;
    }

    if (!beta)
        memset(ptr, 0, elemcount * stride);
    else if (elempack == 1)
        memcpy(ptr, beta, elemcount * stride);
    else
    {
        for (int i = 0; i < elemcount; i++)
        {
            const float b = beta[i];
            for (int j = 0; j < elempack; j++)
                ptr[i * elempack + j] = b;
        }
    }
    return true;
}

#endif
