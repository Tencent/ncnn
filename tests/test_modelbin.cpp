// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include <stdio.h>

#include "datareader.h"
#include "modelbin.h"

static int test_mat_from_bfloat16()
{
    const unsigned short data[] = {0x3f80, 0xc020, 0x3f00};
    ncnn::Mat m = ncnn::Mat::from_bfloat16(data, 3);

    if (m.empty() || m.elemsize != 4u || m[0] != 1.f || m[1] != -2.5f || m[2] != 0.5f)
    {
        fprintf(stderr, "test_mat_from_bfloat16 failed\n");
        return -1;
    }

    return 0;
}

static int test_modelbin_bfloat16()
{
    const unsigned char model_data[] = {
        0x83, 0x8b, 0x34, 0x01,
        0x80, 0x3f, 0x20, 0xc0, 0x00, 0x3f, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x80, 0x40
    };

    const unsigned char* mem = model_data;
    ncnn::DataReaderFromMemory dr(mem);
    ncnn::ModelBinFromDataReader mb(dr);

    ncnn::Mat m = mb.load(3, 0);
    if (m.empty() || m.elemsize != 4u || m[0] != 1.f || m[1] != -2.5f || m[2] != 0.5f)
    {
        fprintf(stderr, "test_modelbin_bfloat16 failed\n");
        return -1;
    }

    ncnn::Mat m2 = mb.load(1, 0);
    if (m2.empty() || m2[0] != 4.f)
    {
        fprintf(stderr, "test_modelbin_bfloat16 alignment failed\n");
        return -1;
    }

    return 0;
}

class DataReaderFromMemoryNoReference : public ncnn::DataReader
{
public:
    DataReaderFromMemoryNoReference(const unsigned char* _data, size_t _size)
        : data(_data), size(_size), offset(0)
    {
    }

    virtual size_t read(void* buf, size_t read_size) const
    {
        if (offset >= size)
            return 0;

        size_t remain = size - offset;
        if (read_size > remain)
            read_size = remain;

        memcpy(buf, data + offset, read_size);
        offset += read_size;
        return read_size;
    }

private:
    const unsigned char* data;
    size_t size;
    mutable size_t offset;
};

static int test_modelbin_int8(const ncnn::DataReader& dr, int w, int type)
{
    ncnn::ModelBinFromDataReader mb(dr);

    ncnn::Mat m = mb.load(w, type);
    if (m.empty() || m.w != w || m.elemsize != 1u || m.elempack != 1)
    {
        fprintf(stderr, "test_modelbin_int8 shape failed type=%d w=%d\n", type, w);
        return -1;
    }

    const signed char expected[] = {0, 1, -128, 127};
    const signed char* p = m;
    for (int i = 0; i < w; i++)
    {
        if (p[i] != expected[i])
        {
            fprintf(stderr, "test_modelbin_int8 value failed type=%d w=%d i=%d %d != %d\n", type, w, i, p[i], expected[i]);
            return -1;
        }
    }

    ncnn::Mat m2 = mb.load(1, 1);
    if (m2.empty() || m2[0] != 4.f)
    {
        fprintf(stderr, "test_modelbin_int8 alignment failed type=%d w=%d\n", type, w);
        return -1;
    }

    return 0;
}

static int test_modelbin_int8(int w)
{
    unsigned char model_data[] = {
        0x38, 0x4b, 0x0d, 0x00,
        0x00, 0x01, 0x80, 0x7f,
        0x00, 0x00, 0x80, 0x40
    };
    for (int i = w; i < 4; i++)
        model_data[4 + i] = 0;

    const int types[] = {0, 3, 4, 6, 8};
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); i++)
    {
        const int type = types[i];
        const int offset = type == 0 ? 0 : 4;

        // reference path
        const unsigned char* mem = model_data + offset;
        ncnn::DataReaderFromMemory dr(mem);
        int ret = test_modelbin_int8(dr, w, type);
        if (ret != 0)
            return ret;

        // read path
        DataReaderFromMemoryNoReference dr2(model_data + offset, sizeof(model_data) - offset);
        ret = test_modelbin_int8(dr2, w, type);
        if (ret != 0)
            return ret;
    }

    return 0;
}

static int test_modelbin_int8_short_read()
{
    // three int8 elements require four bytes in the model because raw
    // int8 data is padded to a 32-bit boundary
    const unsigned char model_data[] = {
        0x00, 0x01, 0x00
    };

    DataReaderFromMemoryNoReference dr(model_data, sizeof(model_data));
    ncnn::ModelBinFromDataReader mb(dr);

    ncnn::Mat m = mb.load(3, 3);
    if (!m.empty())
    {
        fprintf(stderr, "test_modelbin_int8_short_read failed\n");
        return -1;
    }

    return 0;
}

static int test_modelbin_int8()
{
    return 0
           || test_modelbin_int8(1)
           || test_modelbin_int8(2)
           || test_modelbin_int8(3)
           || test_modelbin_int8(4)
           || test_modelbin_int8_short_read();
}

static int test_modelbin_bounded()
{
    const unsigned char model_data[][16] = {
        {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x20, 0xc0, 0x00, 0x00, 0x00, 0x3f},
        {0x47, 0x6b, 0x30, 0x01, 0x00, 0x3c, 0x00, 0xc1, 0x00, 0x38, 0x00, 0x00},
        {0x83, 0x8b, 0x34, 0x01, 0x80, 0x3f, 0x20, 0xc0, 0x00, 0x3f, 0x00, 0x00},
        {0x38, 0x4b, 0x0d, 0x00, 0x00, 0x01, 0x80, 0x00},
        {0x00, 0x01, 0x80, 0x00},
        {0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x20, 0xc0, 0x00, 0x00, 0x00, 0x3f}
    };
    const size_t sizes[] = {16, 12, 12, 8, 4, 12};
    const int types[] = {0, 0, 0, 0, 3, 1};

    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++)
    {
        // truncate at every byte, including format tags and alignment padding
        for (size_t size = 0; size <= sizes[i]; size++)
        {
            const unsigned char* mem = model_data[i];
            ncnn::DataReaderFromMemory dr(mem, size);
            ncnn::ModelBinFromDataReader mb(dr);
            ncnn::Mat m = mb.load(3, types[i]);
            if (m.empty() != (size < sizes[i]) || mem != model_data[i] + size)
            {
                fprintf(stderr, "test_modelbin_bounded failed format=%zu size=%zu\n", i, size);
                return -1;
            }

            if (size == sizes[i])
            {
                if (i == 3 || i == 4)
                {
                    const signed char* p = m;
                    if (m.elemsize != 1u || p[0] != 0 || p[1] != 1 || p[2] != -128)
                    {
                        fprintf(stderr, "test_modelbin_bounded int8 values failed\n");
                        return -1;
                    }
                }
                else if (m.elemsize != 4u || m[0] != 1.f || m[1] != -2.5f || m[2] != 0.5f)
                {
                    fprintf(stderr, "test_modelbin_bounded float values failed format=%zu\n", i);
                    return -1;
                }
            }
        }
    }

    return 0;
}

static int test_modelbin_auto_bf16()
{
    // each payload is followed by a float32 sentinel to check alignment
    const unsigned char model_data[][12] = {
        {0x83, 0x8b, 0x34, 0x01, 0x80, 0x3f, 0x20, 0xc0, 0x00, 0x00, 0x80, 0x40},
        {0x47, 0x6b, 0x30, 0x01, 0x00, 0x3c, 0x00, 0xc1, 0x00, 0x00, 0x80, 0x40},
        {0x83, 0x8b, 0x34, 0x01, 0x80, 0x3f, 0xff, 0xff, 0x00, 0x00, 0x80, 0x40},
        {0x83, 0x8b, 0x34, 0x01, 0x80, 0x3f, 0x01, 0x00, 0x00, 0x00, 0x80, 0x40},
        {0x83, 0x8b, 0x34, 0x01, 0x80, 0x3f, 0x80, 0x7f, 0x00, 0x00, 0x80, 0x40},
        {0x83, 0x8b, 0x34, 0x01, 0x80, 0x3f, 0xc1, 0x7f, 0x00, 0x00, 0x80, 0x40}
    };

    for (size_t i = 0; i < sizeof(model_data) / sizeof(model_data[0]); i++)
    {
        // bf16, fp16, padded bf16, bf16 subnormal, infinity and nan
        const int w = i == 2 ? 1 : 2;
        for (int ref = 0; ref < 2; ref++)
        {
            const unsigned char* mem = model_data[i];
            ncnn::DataReaderFromMemory dr(mem, sizeof(model_data[i]));
            DataReaderFromMemoryNoReference dr2(model_data[i], sizeof(model_data[i]));
            const ncnn::DataReader* readers[] = {&dr2, &dr};
            ncnn::ModelBinFromDataReader mb(*readers[ref]);
            ncnn::Mat m = mb.load(w, NCNN_MODELBIN_AUTO_BF16);
            ncnn::Mat next = mb.load(1, 1);
            if (m.empty() || m.w != w || next.empty() || next[0] != 4.f)
                return -1;

            DataReaderFromMemoryNoReference plain(model_data[i], sizeof(model_data[i]));
            ncnn::ModelBinFromDataReader baseline(plain);
            ncnn::Mat expected = baseline.load(w, 0);
            if (expected.empty() || expected.elemsize != 4u || m.elemsize != (i == 0 ? 2u : 4u))
                return -1;

            if (m.elemsize == 2u)
                m = ncnn::Mat::from_bfloat16(m, w);
            if (m.empty() || memcmp(m.data, expected.data, w * sizeof(float)) != 0)
            {
                fprintf(stderr, "test_modelbin_auto_bf16 mismatch case=%zu ref=%d\n", i, ref);
                return -1;
            }
        }

        DataReaderFromMemoryNoReference short_reader(model_data[i], 7);
        ncnn::ModelBinFromDataReader truncated(short_reader);
        if (!truncated.load(w, NCNN_MODELBIN_AUTO_BF16).empty())
            return -1;
    }

    ncnn::Mat untagged(2, (size_t)2u);
    ncnn::ModelBinFromMatArray array(&untagged);
    if (!array.load(2, NCNN_MODELBIN_AUTO_BF16).empty())
        return -1;

    return 0;
}

int main()
{
    return 0
           || test_mat_from_bfloat16()
           || test_modelbin_bfloat16()
           || test_modelbin_int8()
           || test_modelbin_bounded()
           || test_modelbin_auto_bf16();
}
