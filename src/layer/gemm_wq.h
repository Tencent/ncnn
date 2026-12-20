// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

static inline uint32_t unpack_int4x4(const unsigned char* p)
{
    const uint32_t v = p[0] | ((uint32_t)p[1] << 8);
    const uint32_t q = (v & 0xf) | ((v & 0xf0) << 4) | ((v & 0xf00) << 8) | ((v & 0xf000) << 12);
    // sign extend bit 3 to the high nibble of each byte
    return q | ((q & 0x08080808) * 30);
}

static inline int unpack_int6(const unsigned char* ptr, int k)
{
    const size_t offset = (size_t)(k / 4) * 3 + k % 4 * 6 / 8;
    const int shift = k % 4 * 6 % 8;
    unsigned int v = ptr[offset];
    if (shift > 2)
        v |= (unsigned int)ptr[offset + 1] << 8;
    const int w = (v >> shift) & 63;
    return (w ^ 32) - 32;
}

static inline void pack_int6x4(unsigned char* pp, unsigned int v0, unsigned int v1, unsigned int v2, unsigned int v3)
{
    const unsigned int v = (v0 & 63) | ((v1 & 63) << 6) | ((v2 & 63) << 12) | ((v3 & 63) << 18);
    pp[0] = (unsigned char)v;
    pp[1] = (unsigned char)(v >> 8);
    pp[2] = (unsigned char)(v >> 16);
}

static inline uint32_t unpack_int6x4(const unsigned char* p)
{
    const uint32_t v = p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
    const uint32_t q = (v & 0x3f) | ((v & 0xfc0) << 2) | ((v & 0x3f000) << 4) | ((v & 0xfc0000) << 6);
    // sign extend bit 5 to bits 6 and 7 in each byte
    return q | ((q & 0x20202020) * 6);
}

static inline void pack_B_tile_descales(const Mat& B_scales, float* pd, int j, int max_jj, int weight_scale_type, float scale = 1.f)
{
    if (weight_scale_type == 2)
    {
        // unpack little-endian fp16 multipliers in the same order as B
        for (int jj = 0; jj < max_jj; jj++)
        {
            const unsigned char* ptr = B_scales.row<const unsigned char>(j + jj);
            for (int g = 0; g < B_scales.w / 2; g++)
            {
                pd[(size_t)g * max_jj + jj] = scale * float16_to_float32(ptr[0] | (ptr[1] << 8));
                ptr += 2;
            }
        }
        return;
    }

    if (weight_scale_type == 1)
    {
        const float* ptr = B_scales.row(j);
        for (int jj = 0; jj < max_jj; jj++)
            pd[jj] = scale * ptr[jj];
        return;
    }

    for (int jj = 0; jj < max_jj; jj++)
    {
        const float* ptr = B_scales.row(j + jj);
        for (int g = 0; g < B_scales.w; g++)
            pd[(size_t)g * max_jj + jj] = scale / ptr[g];
    }
}

static inline Mat scale_C_wq(const Mat& C, float beta, Allocator* allocator)
{
    Mat C2;
    C2.create_like(C, allocator);
    if (C2.empty())
        return C2;

    // mapped weights may not have trailing padding
    const size_t size = (size_t)C.w * C.h;
    for (size_t i = 0; i < size; i++)
    {
        C2[i] = C[i] * beta;
    }

    return C2;
}
