// SPDX-License-Identifier: BSD-3-Clause

#include "gateddeltarule_arm.h"

#include "cpu.h"
#include <limits.h>

#if __ARM_NEON
#include <arm_neon.h>
#endif // __ARM_NEON

namespace ncnn {

GatedDeltaRule_arm::GatedDeltaRule_arm()
{
#if NCNN_ARM82 && __aarch64__ && __ARM_NEON
    support_fp16_storage = cpu_support_arm_asimdhp();
#endif
}

#if NCNN_ARM82 && __aarch64__ && __ARM_NEON
static inline void load_half(const __fp16* src, float* dst, int n)
{
    int j = 0;
    for (; j + 3 < n; j += 4)
        vst1q_f32(dst + j, vcvt_f32_f16(vld1_f16(src + j)));
    for (; j < n; j++)
        dst[j] = (float)src[j];
}

static inline void store_half(const float* src, __fp16* dst, int n)
{
    int j = 0;
    for (; j + 3 < n; j += 4)
        vst1_f16(dst + j, vcvt_f16_f32(vld1q_f32(src + j)));
    for (; j < n; j++)
        dst[j] = (__fp16)src[j];
}

// Single-token decode streams the packed half state directly. A separate
// fp32 state tile would be read and written just once.
static void decode_fp16s(const float* q, const float* k, const __fp16* v, float decay, float beta, const Mat& prev, Mat& next, __fp16* out)
{
    for (int j = 0; j < prev.w; j += 32)
    {
        float32x4_t mem[8];
        float32x4_t y[8];
        for (int u = 0; u < 8; u++)
        {
            mem[u] = vdupq_n_f32(0.f);
            y[u] = vdupq_n_f32(0.f);
        }
        for (int i = 0; i < prev.h; i++)
        {
            const __fp16* src = prev.row<__fp16>(i) + j;
            for (int u = 0; u < 8; u++)
            {
                const float32x4_t s = vcvt_f32_f16(vld1_f16(src + u * 4));
                mem[u] = vmlaq_n_f32(mem[u], s, k[i]);
            }
        }
        for (int u = 0; u < 8; u++)
        {
            const float32x4_t val = vcvt_f32_f16(vld1_f16(v + j + u * 4));
            mem[u] = vmulq_n_f32(vmlsq_n_f32(val, mem[u], decay), beta);
        }
        for (int i = 0; i < prev.h; i++)
        {
            const __fp16* src = prev.row<__fp16>(i) + j;
            __fp16* dst = next.row<__fp16>(i) + j;
            for (int u = 0; u < 8; u++)
            {
                const float32x4_t s = vcvt_f32_f16(vld1_f16(src + u * 4));
                const float32x4_t updated = vmlaq_n_f32(vmulq_n_f32(s, decay), mem[u], k[i]);
                vst1_f16(dst + u * 4, vcvt_f16_f32(updated));
                y[u] = vmlaq_n_f32(y[u], updated, q[i]);
            }
        }
        for (int u = 0; u < 8; u++)
            vst1_f16(out + j + u * 4, vcvt_f16_f32(y[u]));
    }
}
#endif

int GatedDeltaRule_arm::forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
#if NCNN_ARM82 && __aarch64__ && __ARM_NEON
    if (support_fp16_storage && opt.use_fp16_storage && !bottom_blobs.empty() && bottom_blobs[0].elemsize == 2u)
    {
        if (check_inputs(bottom_blobs, top_blobs, 2u))
            return -1;

        const Mat& query = bottom_blobs[0];
        const Mat& key = bottom_blobs[1];
        const Mat& value = bottom_blobs[2];
        const int width = query.w;
        const int heads = value.c;
        const int group_size = heads / query.c;
        const float scale = 1.f / sqrtf((float)width);
        const bool initial = bottom_blobs.size() == 6;
        const bool save_state = top_blobs.size() == 2;

        Mat& output = top_blobs[0];
        output.create_like(value, opt.blob_allocator);
        if (output.empty())
            return -100;
        if (save_state)
        {
            Mat& state = top_blobs[1];
            if (initial && state.data == bottom_blobs[5].data)
                state.release();
            state.create(value.w, width, heads, (size_t)2u, opt.blob_allocator);
            if (state.empty())
                return -100;
        }

        // Reuse normalized q/k and both gates across independent value tiles.
        if (width > (INT_MAX - 2) / 2)
            return -1;
        const int threads = std::min(opt.num_threads, heads);
        Mat qk(2 * width + 2, query.h, threads, (size_t)4u, opt.workspace_allocator);
        const bool decode = initial && save_state && query.h == 1 && value.w % 32 == 0;
        // Reuse each q/k row across two 16-column updates in prefill.
        // Limit the wider fp32 state tile to 16 KiB per worker.
        const int tile_width = query.h >= 16 && value.w % 32 == 0 && width <= 128 ? 32 : 16;
        Mat tiles;
        if (!decode)
            tiles.create(tile_width, width, threads, (size_t)4u, opt.workspace_allocator);
        if (qk.empty() || (!decode && tiles.empty()))
            return -100;

        #pragma omp parallel for num_threads(threads)
        for (int h = 0; h < heads; h++)
        {
            const Mat q = query.channel(h / group_size);
            const Mat k = key.channel(h / group_size);
            const Mat v = value.channel(h);
            Mat y = output.channel(h);
            Mat rows = qk.channel(get_omp_thread_num());
            for (int t = 0; t < query.h; t++)
            {
                float* qp = rows.row(t);
                float* kp = qp + width;
                load_half(q.row<__fp16>(t), qp, width);
                load_half(k.row<__fp16>(t), kp, width);
                float qs = scale;
                float ks = 1.f;
                if (qk_l2norm)
                {
                    float qq = 0.f;
                    float kk = 0.f;
                    for (int i = 0; i < width; i++)
                    {
                        qq += qp[i] * qp[i];
                        kk += kp[i] * kp[i];
                    }
                    qs /= sqrtf(qq + 1e-6f);
                    ks /= sqrtf(kk + 1e-6f);
                }
                for (int i = 0; i < width; i++)
                {
                    qp[i] *= qs;
                    kp[i] *= ks;
                }
                kp[width] = expf((float)bottom_blobs[3].row<__fp16>(t)[h]);
                kp[width + 1] = (float)bottom_blobs[4].row<__fp16>(t)[h];
            }

            // Keep the state in fp32 for the entire sequence. Only round it
            // when a caller requests the final state.
            const Mat prev = initial ? bottom_blobs[5].channel(h) : Mat();
            Mat next = save_state ? top_blobs[1].channel(h) : Mat();
            if (decode)
            {
                const float* qp = rows.row(0);
                const float* kp = qp + width;
                decode_fp16s(qp, kp, v.row<__fp16>(0), kp[width], kp[width + 1], prev, next, y.row<__fp16>(0));
                continue;
            }

            Mat tile = tiles.channel(get_omp_thread_num());
            for (int j = 0; j < value.w; j += tile_width)
            {
                const int n = std::min(tile_width, value.w - j);
                if (!initial || n != tile_width)
                    tile.fill(0.f);
                if (initial)
                {
                    for (int i = 0; i < width; i++)
                        load_half(prev.row<__fp16>(i) + j, tile.row(i), n);
                }

                float x[32] = {0.f};
                float out[32];
                for (int t = 0; t < query.h; t++)
                {
                    const float* qp = rows.row(t);
                    const float* kp = qp + width;
                    load_half(v.row<__fp16>(t) + j, x, n);
                    GatedDeltaRule_arm::update(qp, kp, x, kp[width], kp[width + 1], 1.f, 1.f, tile, tile, out);
                    store_half(out, y.row<__fp16>(t) + j, n);
                }
                if (save_state)
                {
                    for (int i = 0; i < width; i++)
                        store_half(tile.row(i), next.row<__fp16>(i) + j, n);
                }
            }
        }
        return 0;
    }
#endif

    return GatedDeltaRule::forward(bottom_blobs, top_blobs, opt);
}

void GatedDeltaRule_arm::update(const float* q, const float* k, const float* v, float decay, float beta, float qscale, float kscale,
                                const Mat& prev, Mat& state, float* out) const
{
#if __ARM_NEON
    // Keep 16 independent value columns in registers. Recompute the decay
    // during the update to avoid writing the intermediate state to memory.
    if (state.w % 16 == 0)
    {
        for (int j = 0; j < state.w; j += 16)
        {
            float32x4_t _m0 = vdupq_n_f32(0.f);
            float32x4_t _m1 = vdupq_n_f32(0.f);
            float32x4_t _m2 = vdupq_n_f32(0.f);
            float32x4_t _m3 = vdupq_n_f32(0.f);
            for (int i = 0; i < state.h; i++)
            {
                const float* p = prev.row(i) + j;
                const float ki = k[i] * kscale;
                _m0 = vmlaq_n_f32(_m0, vmulq_n_f32(vld1q_f32(p), decay), ki);
                _m1 = vmlaq_n_f32(_m1, vmulq_n_f32(vld1q_f32(p + 4), decay), ki);
                _m2 = vmlaq_n_f32(_m2, vmulq_n_f32(vld1q_f32(p + 8), decay), ki);
                _m3 = vmlaq_n_f32(_m3, vmulq_n_f32(vld1q_f32(p + 12), decay), ki);
            }

            const float32x4_t _d0 = vmulq_n_f32(vsubq_f32(vld1q_f32(v + j), _m0), beta);
            const float32x4_t _d1 = vmulq_n_f32(vsubq_f32(vld1q_f32(v + j + 4), _m1), beta);
            const float32x4_t _d2 = vmulq_n_f32(vsubq_f32(vld1q_f32(v + j + 8), _m2), beta);
            const float32x4_t _d3 = vmulq_n_f32(vsubq_f32(vld1q_f32(v + j + 12), _m3), beta);

            float32x4_t _y0 = vdupq_n_f32(0.f);
            float32x4_t _y1 = vdupq_n_f32(0.f);
            float32x4_t _y2 = vdupq_n_f32(0.f);
            float32x4_t _y3 = vdupq_n_f32(0.f);
            for (int i = 0; i < state.h; i++)
            {
                const float* p = prev.row(i) + j;
                float* dst = state.row(i) + j;
                const float ki = k[i] * kscale;
                const float qi = q[i] * qscale;

                const float32x4_t _s0 = vmlaq_n_f32(vmulq_n_f32(vld1q_f32(p), decay), _d0, ki);
                const float32x4_t _s1 = vmlaq_n_f32(vmulq_n_f32(vld1q_f32(p + 4), decay), _d1, ki);
                const float32x4_t _s2 = vmlaq_n_f32(vmulq_n_f32(vld1q_f32(p + 8), decay), _d2, ki);
                const float32x4_t _s3 = vmlaq_n_f32(vmulq_n_f32(vld1q_f32(p + 12), decay), _d3, ki);

                vst1q_f32(dst, _s0);
                vst1q_f32(dst + 4, _s1);
                vst1q_f32(dst + 8, _s2);
                vst1q_f32(dst + 12, _s3);

                _y0 = vmlaq_n_f32(_y0, _s0, qi);
                _y1 = vmlaq_n_f32(_y1, _s1, qi);
                _y2 = vmlaq_n_f32(_y2, _s2, qi);
                _y3 = vmlaq_n_f32(_y3, _s3, qi);
            }

            vst1q_f32(out + j, _y0);
            vst1q_f32(out + j + 4, _y1);
            vst1q_f32(out + j + 8, _y2);
            vst1q_f32(out + j + 12, _y3);
        }
        return;
    }
#endif // __ARM_NEON

    GatedDeltaRule::update(q, k, v, decay, beta, qscale, kscale, prev, state, out);
}

} // namespace ncnn
