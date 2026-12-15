// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

// modified from neon_mathfun.h for arm mve
/* Copyright (C) 2011  Julien Pommier
 *
 *  This software is provided 'as-is', without any express or implied
 *  warranty.  In no event will the authors be held liable for any damages
 *  arising from the use of this software.
 *
 *  Permission is granted to anyone to use this software for any purpose,
 *  including commercial applications, and to alter it and redistribute it
 *  freely, subject to the following restrictions:
 *
 *  1. The origin of this software must not be misrepresented; you must not
 *     claim that you wrote the original software. If you use this software
 *     in a product, an acknowledgment in the product documentation would be
 *     appreciated but is not required.
 *  2. Altered source versions must be plainly marked as such, and must not be
 *     misrepresented as being the original software.
 *  3. This notice may not be removed or altered from any source distribution.
 *
 *  (this is the zlib license)
 */

#ifndef MVE_MATHFUN_H
#define MVE_MATHFUN_H

#include <arm_mve.h>
#include <math.h>

static inline float32x4_t reciprocal_estimate_ps(float32x4_t x)
{
    // estimate the reciprocal by negating the biased exponent and complementing the mantissa
    uint32x4_t i = vsubq_u32(vdupq_n_u32(0x7ef311c3), vreinterpretq_u32_f32(x));
    float32x4_t r = vreinterpretq_f32_u32(i);

    // three newton iterations for single precision
    float32x4_t neg_x = vnegq_f32(x);
    r = vmulq_f32(r, vfmasq_n_f32(neg_x, r, 2.f));
    r = vmulq_f32(r, vfmasq_n_f32(neg_x, r, 2.f));
    r = vmulq_f32(r, vfmasq_n_f32(neg_x, r, 2.f));
    return r;
}

static inline float32x4_t div_ps(float32x4_t a, float32x4_t b)
{
    // scale by 2^(-ceil(e / 2)) where e is the unbiased exponent of b
    // keep both the reciprocal and the division residual in range
    uint32x4_t e = vshrq_n_u32(vreinterpretq_u32_f32(vabsq_f32(b)), 24);
    e = vsubq_u32(vdupq_n_u32(127 + 63), e);
    float32x4_t scale = vreinterpretq_f32_u32(vshlq_n_u32(e, 23));
    a = vmulq_f32(a, scale);
    b = vmulq_f32(b, scale);

    float32x4_t r = reciprocal_estimate_ps(b);
    float32x4_t q = vmulq_f32(a, r);
    return vfmaq_f32(q, vfmsq_f32(a, q, b), r);
}

static inline float32x4_t reciprocal_ps(float32x4_t x)
{
    return div_ps(vdupq_n_f32(1.f), x);
}

static inline float32x4_t rsqrt_ps(float32x4_t x)
{
    uint32x4_t i = vshrq_n_u32(vreinterpretq_u32_f32(x), 1);
    i = vsubq_u32(vdupq_n_u32(0x5f375a86), i);
    float32x4_t r = vreinterpretq_f32_u32(i);

    float32x4_t neg_x = vnegq_f32(x);
    r = vmulq_f32(r, vfmasq_n_f32(vmulq_f32(neg_x, r), vmulq_n_f32(r, 0.5f), 1.5f));
    r = vmulq_f32(r, vfmasq_n_f32(vmulq_f32(neg_x, r), vmulq_n_f32(r, 0.5f), 1.5f));
    r = vmulq_f32(r, vfmasq_n_f32(vmulq_f32(neg_x, r), vmulq_n_f32(r, 0.5f), 1.5f));
    return r;
}

static inline float32x4_t sqrt_ps(float32x4_t x)
{
    return vmulq_f32(x, rsqrt_ps(x));
}

#define c_cephes_log_p0 7.0376836292E-2f
#define c_cephes_log_p1 -1.1514610310E-1f
#define c_cephes_log_p2 1.1676998740E-1f
#define c_cephes_log_p3 -1.2420140846E-1f
#define c_cephes_log_p4 +1.4249322787E-1f
#define c_cephes_log_p5 -1.6668057665E-1f
#define c_cephes_log_p6 +2.0000714765E-1f
#define c_cephes_log_p7 -2.4999993993E-1f
#define c_cephes_log_p8 +3.3333331174E-1f
#define c_cephes_log_q1 -2.12194440e-4f
#define c_cephes_log_q2 0.693359375f

static inline float32x4_t log_ps(float32x4_t x)
{
    // reduce the mantissa to [sqrt(0.5), sqrt(2))
    int32x4_t i = vreinterpretq_s32_f32(x);
    int32x4_t n = vshrq_n_s32(vsubq_n_s32(i, 0x3f3504f3), 23);
    float32x4_t e = vcvtq_f32_s32(n);
    x = vreinterpretq_f32_s32(vsubq_s32(i, vshlq_n_s32(n, 23)));
    x = vsubq_n_f32(x, 1.f);
    float32x4_t z = vmulq_f32(x, x);

    float32x4_t y = vdupq_n_f32(c_cephes_log_p0);
    y = vfmasq_n_f32(y, x, c_cephes_log_p1);
    y = vfmasq_n_f32(y, x, c_cephes_log_p2);
    y = vfmasq_n_f32(y, x, c_cephes_log_p3);
    y = vfmasq_n_f32(y, x, c_cephes_log_p4);
    y = vfmasq_n_f32(y, x, c_cephes_log_p5);
    y = vfmasq_n_f32(y, x, c_cephes_log_p6);
    y = vfmasq_n_f32(y, x, c_cephes_log_p7);
    y = vfmasq_n_f32(y, x, c_cephes_log_p8);
    y = vmulq_f32(vmulq_f32(y, x), z);
    y = vfmaq_n_f32(y, e, c_cephes_log_q1);
    y = vfmaq_n_f32(y, z, -0.5f);
    x = vaddq_f32(x, y);
    return vfmaq_n_f32(x, e, c_cephes_log_q2);
}

#define c_cephes_LOG2EF 1.44269504088896341f
#define c_cephes_exp_C1 0.693359375f
#define c_cephes_exp_C2 -2.12194440e-4f

#define c_cephes_exp_p0 1.9875691500E-4f
#define c_cephes_exp_p1 1.3981999507E-3f
#define c_cephes_exp_p2 8.3334519073E-3f
#define c_cephes_exp_p3 4.1665795894E-2f
#define c_cephes_exp_p4 1.6666665459E-1f
#define c_cephes_exp_p5 5.0000001201E-1f

static inline float32x4_t exp_ps(float32x4_t x)
{
    x = vminnmq_f32(x, vdupq_n_f32(89.f));
    x = vmaxnmq_f32(x, vdupq_n_f32(-88.37626f));

    // exp(x) = exp(g) * 2^n
    float32x4_t n = vrndnq_f32(vmulq_n_f32(x, c_cephes_LOG2EF));
    x = vfmaq_n_f32(x, n, -c_cephes_exp_C1);
    x = vfmaq_n_f32(x, n, -c_cephes_exp_C2);
    float32x4_t z = vmulq_f32(x, x);

    float32x4_t y = vdupq_n_f32(c_cephes_exp_p0);
    y = vfmasq_n_f32(y, x, c_cephes_exp_p1);
    y = vfmasq_n_f32(y, x, c_cephes_exp_p2);
    y = vfmasq_n_f32(y, x, c_cephes_exp_p3);
    y = vfmasq_n_f32(y, x, c_cephes_exp_p4);
    y = vfmasq_n_f32(y, x, c_cephes_exp_p5);
    y = vfmaq_f32(x, y, z);
    y = vaddq_n_f32(y, 1.f);

    // add n to the exponent of exp(g)
    int32x4_t mm = vshlq_n_s32(vcvtq_s32_f32(n), 23);
    mm = vaddq_s32(mm, vreinterpretq_s32_f32(y));
    mm = vmaxq_s32(mm, vdupq_n_s32(0));
    mm = vminq_s32(mm, vdupq_n_s32(0x7f800000));
    return vreinterpretq_f32_s32(mm);
}

static inline float32x4_t sigmoid_ps(float32x4_t x)
{
    float32x4_t t = exp_ps(vnegq_f32(vabsq_f32(x)));
    float32x4_t d = vaddq_n_f32(t, 1.f);

    // the denominator is in [1, 2]
    float32x4_t r = vfmaq_n_f32(vdupq_n_f32(24.f / 17.f), d, -8.f / 17.f);
    d = vnegq_f32(d);
    r = vmulq_f32(r, vfmasq_n_f32(d, r, 2.f));
    r = vmulq_f32(r, vfmasq_n_f32(d, r, 2.f));
    r = vmulq_f32(r, vfmasq_n_f32(d, r, 2.f));
    return vmulq_f32(r, vpselq_f32(t, vdupq_n_f32(1.f), vcmpltq_n_f32(x, 0.f)));
}

#define c_tanh_tiny     1e-4f
#define c_tanh_hi       9.0f
#define c_tanh_alpha_1  4.89352455891786e-3f
#define c_tanh_alpha_3  6.37261928875436e-4f
#define c_tanh_alpha_5  1.48572235717979e-5f
#define c_tanh_alpha_7  5.12229709037114e-8f
#define c_tanh_alpha_9  -8.60467152213735e-11f
#define c_tanh_alpha_11 2.00018790482477e-13f
#define c_tanh_alpha_13 -2.76076847742355e-16f
#define c_tanh_beta_0   4.89352518554385e-3f
#define c_tanh_beta_2   2.26843463243900e-3f
#define c_tanh_beta_4   1.18534705686654e-4f
#define c_tanh_beta_6   1.19825839466702e-6f

static inline float32x4_t tanh_ps(float32x4_t x)
{
    x = vminnmq_f32(x, vdupq_n_f32(c_tanh_hi));
    x = vmaxnmq_f32(x, vdupq_n_f32(-c_tanh_hi));
    float32x4_t z = vmulq_f32(x, x);

    float32x4_t y = vdupq_n_f32(c_tanh_alpha_13);
    y = vfmasq_n_f32(y, z, c_tanh_alpha_11);
    y = vfmasq_n_f32(y, z, c_tanh_alpha_9);
    y = vfmasq_n_f32(y, z, c_tanh_alpha_7);
    y = vfmasq_n_f32(y, z, c_tanh_alpha_5);
    y = vfmasq_n_f32(y, z, c_tanh_alpha_3);
    y = vfmasq_n_f32(y, z, c_tanh_alpha_1);
    y = vmulq_f32(y, x);

    float32x4_t w = vdupq_n_f32(c_tanh_beta_6);
    w = vfmasq_n_f32(w, z, c_tanh_beta_4);
    w = vfmasq_n_f32(w, z, c_tanh_beta_2);
    w = vfmasq_n_f32(w, z, c_tanh_beta_0);
    y = vmulq_f32(y, reciprocal_estimate_ps(w));
    y = vminnmq_f32(y, vdupq_n_f32(1.f));
    y = vmaxnmq_f32(y, vdupq_n_f32(-1.f));
    return vpselq_f32(x, y, vcmpltq_n_f32(vabsq_f32(x), c_tanh_tiny));
}

#define c_minus_cephes_DP1 -0.78515625f
#define c_minus_cephes_DP2 -2.4187564849853515625e-4f
#define c_minus_cephes_DP3 -3.77489497744594108e-8f
#define c_sincof_p0        -1.9515295891E-4f
#define c_sincof_p1        8.3321608736E-3f
#define c_sincof_p2        -1.6666654611E-1f
#define c_coscof_p0        2.443315711809948E-005f
#define c_coscof_p1        -1.388731625493765E-003f
#define c_coscof_p2        4.166664568298827E-002f

static inline void sincos_ps(float32x4_t x, float32x4_t* ysin, float32x4_t* ycos)
{
    // use full argument reduction for large angles
    if (vcmpgtq_n_f32(vabsq_f32(x), 1048576.f))
    {
        float tmp[4];
        float s[4];
        float c[4];
        vst1q_f32(tmp, x);
        for (int i = 0; i < 4; i++)
        {
            s[i] = sinf(tmp[i]);
            c[i] = cosf(tmp[i]);
        }
        *ysin = vld1q_f32(s);
        *ycos = vld1q_f32(c);
        return;
    }

    // reduce to [-pi/4, pi/4]
    float32x4_t y = vrndnq_f32(vmulq_n_f32(x, 0.63661977236758134f));
    int32x4_t j = vcvtq_s32_f32(y);
    x = vfmaq_n_f32(x, y, 2.f * c_minus_cephes_DP1);
    x = vfmaq_n_f32(x, y, 2.f * c_minus_cephes_DP2);
    x = vfmaq_n_f32(x, y, 2.f * c_minus_cephes_DP3);

    float32x4_t z = vmulq_f32(x, x);
    float32x4_t y1 = vfmaq_n_f32(vdupq_n_f32(c_coscof_p1), z, c_coscof_p0);
    float32x4_t y2 = vfmaq_n_f32(vdupq_n_f32(c_sincof_p1), z, c_sincof_p0);
    y1 = vfmasq_n_f32(y1, z, c_coscof_p2);
    y2 = vfmasq_n_f32(y2, z, c_sincof_p2);
    y1 = vfmasq_n_f32(y1, z, -0.5f);
    y2 = vmulq_f32(y2, z);
    y1 = vfmasq_n_f32(y1, z, 1.f);
    y2 = vfmaq_f32(x, y2, x);

    mve_pred16_t mask = vcmpneq_n_s32(vandq_s32(j, vdupq_n_s32(1)), 0);
    float32x4_t s = vpselq_f32(y1, y2, mask);
    float32x4_t c = vpselq_f32(y2, y1, mask);
    int32x4_t sign_sin = vshlq_n_s32(j, 30);
    int32x4_t sign_cos = vshlq_n_s32(vaddq_n_s32(j, 1), 30);
    *ysin = vnegq_m_f32(s, s, vcmpltq_n_s32(sign_sin, 0));
    *ycos = vnegq_m_f32(c, c, vcmpltq_n_s32(sign_cos, 0));
}

static inline float32x4_t sin_ps(float32x4_t x)
{
    float32x4_t ysin, ycos;
    sincos_ps(x, &ysin, &ycos);
    return ysin;
}

static inline float32x4_t cos_ps(float32x4_t x)
{
    float32x4_t ysin, ycos;
    sincos_ps(x, &ysin, &ycos);
    return ycos;
}

static inline float32x4_t tan_ps(float32x4_t x)
{
    float32x4_t ysin, ycos;
    sincos_ps(x, &ysin, &ycos);
    return div_ps(ysin, ycos);
}

static inline float32x4_t asin_ps(float32x4_t x)
{
    float32x4_t ax = vabsq_f32(x);
    float32x4_t y = vdupq_n_f32(0.0022959648f);
    y = vfmasq_n_f32(y, ax, -0.0111462294f);
    y = vfmasq_n_f32(y, ax, 0.0268999482f);
    y = vfmasq_n_f32(y, ax, -0.0488025043f);
    y = vfmasq_n_f32(y, ax, 0.0887556286f);
    y = vfmasq_n_f32(y, ax, -0.2145852647f);
    y = vfmasq_n_f32(y, ax, 1.5707961728f);
    float32x4_t t = sqrt_ps(vsubq_f32(vdupq_n_f32(1.f), ax));
    y = vfmsq_f32(vdupq_n_f32(1.5707963267948966f), t, y);
    y = vnegq_m_f32(y, y, vcmpltq_n_f32(x, 0.f));
    return vpselq_f32(x, y, vcmpltq_n_f32(ax, 1e-4f));
}

static inline float32x4_t acos_ps(float32x4_t x)
{
    return vsubq_f32(vdupq_n_f32(1.5707963267948966f), asin_ps(x));
}

static inline float32x4_t atan2_ps(float32x4_t y, float32x4_t x)
{
    float32x4_t ax = vabsq_f32(x);
    float32x4_t ay = vabsq_f32(y);
    float32x4_t a = vminnmq_f32(ax, ay);
    float32x4_t b = vmaxnmq_f32(ax, ay);
    b = vpselq_f32(vdupq_n_f32(1.f), b, vcmpeqq_n_f32(b, 0.f));
    float32x4_t t = div_ps(a, b);
    float32x4_t z = vmulq_f32(t, t);

    // atan on [0, 1]
    float32x4_t r = vdupq_n_f32(0.0028498897f);
    r = vfmasq_n_f32(r, z, -0.01606863f);
    r = vfmasq_n_f32(r, z, 0.04269152f);
    r = vfmasq_n_f32(r, z, -0.07504295f);
    r = vfmasq_n_f32(r, z, 0.10640934f);
    r = vfmasq_n_f32(r, z, -0.14203644f);
    r = vfmasq_n_f32(r, z, 0.1999262f);
    r = vfmasq_n_f32(r, z, -0.33333072f);
    r = vfmasq_n_f32(r, z, 1.f);
    r = vmulq_f32(r, t);

    r = vsubq_m_f32(r, vdupq_n_f32(1.5707963267948966f), r, vcmpgtq_f32(ay, ax));
    r = vsubq_m_f32(r, vdupq_n_f32(3.1415926535897932f), r, vcmpltq_n_s32(vreinterpretq_s32_f32(x), 0));
    return vnegq_m_f32(r, r, vcmpltq_n_s32(vreinterpretq_s32_f32(y), 0));
}

static inline float32x4_t atan_ps(float32x4_t x)
{
    return atan2_ps(x, vdupq_n_f32(1.f));
}

static inline float32x4_t expm1_ps(float32x4_t x)
{
    float32x4_t z = vmulq_f32(x, x);
    float32x4_t p = vfmaq_n_f32(vdupq_n_f32(0.5f), x, 1.f / 6.f);
    p = vfmaq_f32(x, z, p);
    float32x4_t y = vsubq_n_f32(exp_ps(x), 1.f);
    return vpselq_f32(p, y, vcmpltq_n_f32(vabsq_f32(x), 0.01f));
}

static inline float32x4_t log1p_ps(float32x4_t x)
{
    float32x4_t z = vmulq_f32(x, x);
    float32x4_t p = vfmaq_n_f32(vdupq_n_f32(-0.5f), x, 1.f / 3.f);
    p = vfmaq_f32(x, z, p);
    float32x4_t y = log_ps(vaddq_n_f32(x, 1.f));
    return vpselq_f32(p, y, vcmpltq_n_f32(vabsq_f32(x), 0.01f));
}

static inline float32x4_t sinh_ps(float32x4_t x)
{
    float32x4_t t = exp_ps(vmulq_n_f32(vabsq_f32(x), 0.5f));
    float32x4_t r = reciprocal_estimate_ps(t);
    float32x4_t y = vmulq_f32(t, vmulq_n_f32(t, 0.5f));
    y = vfmsq_f32(y, r, vmulq_n_f32(r, 0.5f));
    y = vnegq_m_f32(y, y, vcmpltq_n_f32(x, 0.f));
    return vpselq_f32(x, y, vcmpltq_n_f32(vabsq_f32(x), 1e-4f));
}

static inline float32x4_t cosh_ps(float32x4_t x)
{
    float32x4_t t = exp_ps(vmulq_n_f32(vabsq_f32(x), 0.5f));
    float32x4_t r = reciprocal_estimate_ps(t);
    float32x4_t y = vmulq_f32(t, vmulq_n_f32(t, 0.5f));
    return vfmaq_f32(y, r, vmulq_n_f32(r, 0.5f));
}

static inline float32x4_t asinh_ps(float32x4_t x)
{
    float32x4_t ax = vabsq_f32(x);
    float32x4_t t = sqrt_ps(vfmaq_f32(vdupq_n_f32(1.f), ax, ax));
    mve_pred16_t large = vcmpgtq_n_f32(ax, 1e19f);
    float32x4_t y = log_ps(vpselq_f32(ax, vaddq_f32(ax, t), large));
    y = vaddq_m_n_f32(y, y, 0.6931471805599453f, large);
    y = vnegq_m_f32(y, y, vcmpltq_n_f32(x, 0.f));
    return vpselq_f32(x, y, vcmpltq_n_f32(ax, 1e-4f));
}

static inline float32x4_t acosh_ps(float32x4_t x)
{
    float32x4_t t = sqrt_ps(vfmaq_f32(vdupq_n_f32(-1.f), x, x));
    mve_pred16_t large = vcmpgtq_n_f32(x, 1e19f);
    float32x4_t y = log_ps(vpselq_f32(x, vaddq_f32(x, t), large));
    return vaddq_m_n_f32(y, y, 0.6931471805599453f, large);
}

static inline float32x4_t atanh_ps(float32x4_t x)
{
    float32x4_t a = vaddq_n_f32(x, 1.f);
    float32x4_t b = vsubq_f32(vdupq_n_f32(1.f), x);
    float32x4_t y = vmulq_n_f32(log_ps(div_ps(a, b)), 0.5f);
    return vpselq_f32(x, y, vcmpltq_n_f32(vabsq_f32(x), 1e-4f));
}

static inline float32x4_t pow_ps(float32x4_t x, float32x4_t y)
{
    float32x4_t r = exp_ps(vmulq_f32(y, log_ps(vabsq_f32(x))));

    // negative bases with odd integer exponents
    float32x4_t half_y = vmulq_n_f32(y, 0.5f);
    mve_pred16_t odd = vcmpneq_f32(half_y, vrndq_f32(half_y));
    r = vnegq_m_f32(r, r, odd & vcmpltq_n_f32(x, 0.f));
    return vpselq_f32(vdupq_n_f32(0.f), r, vcmpeqq_n_f32(x, 0.f) & vcmpgtq_n_f32(y, 0.f));
}

static inline float32x4_t logaddexp_ps(float32x4_t x, float32x4_t y)
{
    float32x4_t a = vmaxnmq_f32(x, y);
    float32x4_t b = vminnmq_f32(x, y);
    return vaddq_f32(a, log1p_ps(exp_ps(vsubq_f32(b, a))));
}

static inline float32x4_t floor_divide_ps(float32x4_t x, float32x4_t y)
{
    return vrndmq_f32(div_ps(x, y));
}

static inline float32x4_t fmod_ps(float32x4_t x, float32x4_t y)
{
    float32x4_t ax = vabsq_f32(x);
    float32x4_t ay = vabsq_f32(y);
    if (vcmpgtq_f32(ax, vmulq_n_f32(ay, 8388608.f)) & vcmpneq_n_f32(ay, 0.f))
    {
        // the quotient no longer has fractional bits
        float tmpx[4];
        float tmpy[4];
        vst1q_f32(tmpx, x);
        vst1q_f32(tmpy, y);
        for (int i = 0; i < 4; i++)
        {
            if (tmpy[i] != 0.f)
                tmpx[i] = fmodf(tmpx[i], tmpy[i]);
        }
        return vld1q_f32(tmpx);
    }

    // division may round up to the next integer
    float32x4_t q = div_ps(ax, ay);
    float32x4_t r = vfmsq_f32(ax, vrndq_f32(q), ay);
    r = vaddq_m_f32(r, r, ay, vcmpltq_n_f32(r, 0.f));
    return vnegq_m_f32(r, r, vcmpltq_n_f32(x, 0.f));
}

static inline float32x4_t remainder_ps(float32x4_t x, float32x4_t y)
{
    float32x4_t ax = vabsq_f32(x);
    float32x4_t ay = vabsq_f32(y);
    if (vcmpgtq_f32(ax, vmulq_n_f32(ay, 8388608.f)) & vcmpneq_n_f32(ay, 0.f))
    {
        float tmpx[4];
        float tmpy[4];
        vst1q_f32(tmpx, x);
        vst1q_f32(tmpy, y);
        for (int i = 0; i < 4; i++)
        {
            if (tmpy[i] != 0.f)
                tmpx[i] = remainderf(tmpx[i], tmpy[i]);
        }
        return vld1q_f32(tmpx);
    }

    // correct quotients rounded to a half integer
    float32x4_t q = div_ps(x, y);
    float32x4_t r = vfmsq_f32(x, vrndnq_f32(q), y);
    float32x4_t half = vmulq_n_f32(ay, 0.5f);
    r = vsubq_m_f32(r, r, ay, vcmpgtq_f32(r, half));
    r = vaddq_m_f32(r, r, ay, vcmpltq_f32(r, vnegq_f32(half)));
    return r;
}

#endif // MVE_MATHFUN_H
