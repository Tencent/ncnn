/* NEON implementation of sin, cos, exp and log
 *
 *   Inspired by Intel Approximate Math library, and based on the
 *   corresponding algorithms of the cephes math library
 */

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

#ifndef NEON_MATHFUN_H
#define NEON_MATHFUN_H

#include <arm_neon.h>

// Portable FMA macros: use hardware FMA on AArch64, fall back to MLA on AArch32
#if defined(__aarch64__)
#define VFMAQ_F32(a, b, c) vfmaq_f32(a, b, c)
#define VFMSQ_F32(a, b, c) vfmsq_f32(a, b, c)
#else
#define VFMAQ_F32(a, b, c) vmlaq_f32(a, b, c)
#define VFMSQ_F32(a, b, c) vmlsq_f32(a, b, c)
#endif

#define c_inv_mant_mask ~0x7f800000u
#define c_cephes_SQRTHF 0.707106781186547524
#define c_cephes_log_p0 7.0376836292E-2
#define c_cephes_log_p1 -1.1514610310E-1
#define c_cephes_log_p2 1.1676998740E-1
#define c_cephes_log_p3 -1.2420140846E-1
#define c_cephes_log_p4 +1.4249322787E-1
#define c_cephes_log_p5 -1.6668057665E-1
#define c_cephes_log_p6 +2.0000714765E-1
#define c_cephes_log_p7 -2.4999993993E-1
#define c_cephes_log_p8 +3.3333331174E-1
#define c_cephes_log_q1 -2.12194440e-4
#define c_cephes_log_q2 0.693359375

/* natural logarithm computed for 4 simultaneous float
 *   return NaN for x <= 0
 */
static inline float32x4_t log_ps(float32x4_t x)
{
    float32x4_t one = vdupq_n_f32(1);

    x = vmaxq_f32(x, vdupq_n_f32(0)); /* force flush to zero on denormal values */
    uint32x4_t invalid_mask = vcleq_f32(x, vdupq_n_f32(0));

    int32x4_t ux = vreinterpretq_s32_f32(x);

    int32x4_t emm0 = vshrq_n_s32(ux, 23);

    /* keep only the fractional part */
    ux = vandq_s32(ux, vdupq_n_s32(c_inv_mant_mask));
    ux = vorrq_s32(ux, vreinterpretq_s32_f32(vdupq_n_f32(0.5f)));
    x = vreinterpretq_f32_s32(ux);

    emm0 = vsubq_s32(emm0, vdupq_n_s32(0x7f));
    float32x4_t e = vcvtq_f32_s32(emm0);

    e = vaddq_f32(e, one);

    /* part2:
     *     if( x < SQRTHF ) {
     *       e -= 1;
     *       x = x + x - 1.0;
     *     } else { x = x - 1.0; }
     */
    uint32x4_t mask = vcltq_f32(x, vdupq_n_f32(c_cephes_SQRTHF));
    float32x4_t tmp = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(x), mask));
    x = vsubq_f32(x, one);
    e = vsubq_f32(e, vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(one), mask)));
    x = vaddq_f32(x, tmp);

    float32x4_t z = vmulq_f32(x, x);

    float32x4_t y = vdupq_n_f32(c_cephes_log_p0);
    y = VFMAQ_F32(vdupq_n_f32(c_cephes_log_p1), y, x);
    y = VFMAQ_F32(vdupq_n_f32(c_cephes_log_p2), y, x);
    y = VFMAQ_F32(vdupq_n_f32(c_cephes_log_p3), y, x);
    y = VFMAQ_F32(vdupq_n_f32(c_cephes_log_p4), y, x);
    y = VFMAQ_F32(vdupq_n_f32(c_cephes_log_p5), y, x);
    y = VFMAQ_F32(vdupq_n_f32(c_cephes_log_p6), y, x);
    y = VFMAQ_F32(vdupq_n_f32(c_cephes_log_p7), y, x);
    y = VFMAQ_F32(vdupq_n_f32(c_cephes_log_p8), y, x);
    y = vmulq_f32(y, x);

    y = vmulq_f32(y, z);

    y = VFMAQ_F32(y, e, vdupq_n_f32(c_cephes_log_q1));

    y = VFMSQ_F32(y, z, vdupq_n_f32(0.5f));

    x = vaddq_f32(x, y);
    x = VFMAQ_F32(x, e, vdupq_n_f32(c_cephes_log_q2));
    x = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(x), invalid_mask)); // negative arg will be NAN
    return x;
}

#define c_exp_hi 88.3762626647949f
#define c_exp_lo -88.3762626647949f

#define c_cephes_LOG2EF 1.44269504088896341
#define c_cephes_exp_C1 0.693359375
#define c_cephes_exp_C2 -2.12194440e-4

#define c_cephes_exp_p0 1.9875691500E-4
#define c_cephes_exp_p1 1.3981999507E-3
#define c_cephes_exp_p2 8.3334519073E-3
#define c_cephes_exp_p3 4.1665795894E-2
#define c_cephes_exp_p4 1.6666665459E-1
#define c_cephes_exp_p5 5.0000001201E-1

/* exp() computed for 4 float at once */
static inline float32x4_t exp_ps(float32x4_t x)
{
    float32x4_t tmp, fx;

    float32x4_t one = vdupq_n_f32(1);
    x = vminq_f32(x, vdupq_n_f32(c_exp_hi));
    x = vmaxq_f32(x, vdupq_n_f32(c_exp_lo));

    /* express exp(x) as exp(g + n*log(2)) */
    fx = VFMAQ_F32(vdupq_n_f32(0.5f), x, vdupq_n_f32(c_cephes_LOG2EF));

    /* perform a floorf */
#if defined(__aarch64__)
    fx = vrndmq_f32(fx);
#else
    tmp = vcvtq_f32_s32(vcvtq_s32_f32(fx));

    /* if greater, substract 1 */
    uint32x4_t mask = vcgtq_f32(tmp, fx);
    mask = vandq_u32(mask, vreinterpretq_u32_f32(one));

    fx = vsubq_f32(tmp, vreinterpretq_f32_u32(mask));
#endif

    tmp = vmulq_f32(fx, vdupq_n_f32(c_cephes_exp_C1));
    float32x4_t z = vmulq_f32(fx, vdupq_n_f32(c_cephes_exp_C2));
    x = vsubq_f32(x, tmp);
    x = vsubq_f32(x, z);

    z = vmulq_f32(x, x);

    float32x4_t y = vdupq_n_f32(c_cephes_exp_p0);
    y = VFMAQ_F32(vdupq_n_f32(c_cephes_exp_p1), y, x);
    y = VFMAQ_F32(vdupq_n_f32(c_cephes_exp_p2), y, x);
    y = VFMAQ_F32(vdupq_n_f32(c_cephes_exp_p3), y, x);
    y = VFMAQ_F32(vdupq_n_f32(c_cephes_exp_p4), y, x);
    y = VFMAQ_F32(vdupq_n_f32(c_cephes_exp_p5), y, x);

    y = VFMAQ_F32(x, y, z);
    y = vaddq_f32(y, one);

    /* build 2^n */
    int32x4_t mm;
    mm = vcvtq_s32_f32(fx);
    mm = vaddq_s32(mm, vdupq_n_s32(0x7f));
    mm = vshlq_n_s32(mm, 23);
    float32x4_t pow2n = vreinterpretq_f32_s32(mm);

    y = vmulq_f32(y, pow2n);
    return y;
}

#define c_minus_cephes_DP1 -0.78515625
#define c_minus_cephes_DP2 -2.4187564849853515625e-4
#define c_minus_cephes_DP3 -3.77489497744594108e-8
#define c_sincof_p0        -1.9515295891E-4
#define c_sincof_p1        8.3321608736E-3
#define c_sincof_p2        -1.6666654611E-1
#define c_coscof_p0        2.443315711809948E-005
#define c_coscof_p1        -1.388731625493765E-003
#define c_coscof_p2        4.166664568298827E-002
#define c_cephes_FOPI      1.27323954473516 // 4 / M_PI

/* evaluation of 4 sines & cosines at once.
 *
 *   The code is the exact rewriting of the cephes sinf function.
 *   Precision is excellent as long as x < 8192 (I did not bother to
 *   take into account the special handling they have for greater values
 *   -- it does not return garbage for arguments over 8192, though, but
 *   the extra precision is missing).
 *
 *   Note that it is such that sinf((float)M_PI) = 8.74e-8, which is the
 *   surprising but correct result.
 *
 *   Note also that when you compute sin(x), cos(x) is available at
 *   almost no extra price so both sin_ps and cos_ps make use of
 *   sincos_ps..
 */
static inline void sincos_ps(float32x4_t x, float32x4_t* ysin, float32x4_t* ycos)
{
    // any x
    float32x4_t y;

    uint32x4_t emm2;

    uint32x4_t sign_mask_sin, sign_mask_cos;
    sign_mask_sin = vcltq_f32(x, vdupq_n_f32(0));
    x = vabsq_f32(x);

    /* scale by 4/Pi */
    y = vmulq_f32(x, vdupq_n_f32(c_cephes_FOPI));

    /* store the integer part of y in mm0 */
    emm2 = vcvtq_u32_f32(y);
    /* j=(j+1) & (~1) (see the cephes sources) */
    emm2 = vaddq_u32(emm2, vdupq_n_u32(1));
    emm2 = vandq_u32(emm2, vdupq_n_u32(~1));
    y = vcvtq_f32_u32(emm2);

    /* get the polynom selection mask
     *     there is one polynom for 0 <= x <= Pi/4
     *     and another one for Pi/4<x<=Pi/2
     *
     *     Both branches will be computed.
     */
    uint32x4_t poly_mask = vtstq_u32(emm2, vdupq_n_u32(2));

    /* The magic pass: "Extended precision modular arithmetic"
     *     x = ((x - y * DP1) - y * DP2) - y * DP3; */
    x = VFMAQ_F32(x, y, vdupq_n_f32(c_minus_cephes_DP1));
    x = VFMAQ_F32(x, y, vdupq_n_f32(c_minus_cephes_DP2));
    x = VFMAQ_F32(x, y, vdupq_n_f32(c_minus_cephes_DP3));

    sign_mask_sin = veorq_u32(sign_mask_sin, vtstq_u32(emm2, vdupq_n_u32(4)));
    sign_mask_cos = vtstq_u32(vsubq_u32(emm2, vdupq_n_u32(2)), vdupq_n_u32(4));

    /* Evaluate the first polynom  (0 <= x <= Pi/4) in y1,
     *     and the second polynom      (Pi/4 <= x <= 0) in y2 */
    float32x4_t z = vmulq_f32(x, x);
    float32x4_t y1, y2;

    y1 = VFMAQ_F32(vdupq_n_f32(c_coscof_p1), z, vdupq_n_f32(c_coscof_p0));
    y2 = VFMAQ_F32(vdupq_n_f32(c_sincof_p1), z, vdupq_n_f32(c_sincof_p0));
    y1 = VFMAQ_F32(vdupq_n_f32(c_coscof_p2), y1, z);
    y2 = VFMAQ_F32(vdupq_n_f32(c_sincof_p2), y2, z);
    y1 = vmulq_f32(y1, z);
    y2 = vmulq_f32(y2, z);
    y1 = vmulq_f32(y1, z);
    y1 = VFMSQ_F32(y1, z, vdupq_n_f32(0.5f));
    y2 = VFMAQ_F32(x, y2, x);
    y1 = vaddq_f32(y1, vdupq_n_f32(1));

    /* select the correct result from the two polynoms */
    float32x4_t ys = vbslq_f32(poly_mask, y1, y2);
    float32x4_t yc = vbslq_f32(poly_mask, y2, y1);
    *ysin = vbslq_f32(sign_mask_sin, vnegq_f32(ys), ys);
    *ycos = vbslq_f32(sign_mask_cos, yc, vnegq_f32(yc));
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

static inline float32x4_t div_ps(float32x4_t a, float32x4_t b)
{
#if __aarch64__
    return vdivq_f32(a, b);
#else
    float32x4_t reciprocal = vrecpeq_f32(b);
    reciprocal = vmulq_f32(vrecpsq_f32(b, reciprocal), reciprocal);
    reciprocal = vmulq_f32(vrecpsq_f32(b, reciprocal), reciprocal);
    return vmulq_f32(a, reciprocal);
#endif
}

static inline float32x4_t tan_ps(float32x4_t x)
{
    float32x4_t ysin, ycos;
    sincos_ps(x, &ysin, &ycos);
    float32x4_t ytan = div_ps(ysin, ycos);
    return ytan;
}

static inline float32x4_t pow_ps(float32x4_t a, float32x4_t b)
{
    // pow(x, m) = exp(m * log(x))
    return exp_ps(vmulq_f32(b, log_ps(a)));
}

static inline float32x4_t sigmoid_ps(float32x4_t _v)
{
    float32x4_t _one = vdupq_n_f32(1.f);
    _v = vnegq_f32(_v);
    _v = exp_ps(_v);
    _v = vaddq_f32(_v, _one);
    float32x4_t _outp = vrecpeq_f32(_v);
    _outp = vmulq_f32(vrecpsq_f32(_v, _outp), _outp);
    return vmulq_f32(vrecpsq_f32(_v, _outp), _outp);
}

static const float asinf_lut[7] = {
    1.5707961728,
    -0.2145852647,
    0.0887556286,
    -0.0488025043,
    0.0268999482,
    -0.0111462294,
    0.0022959648
};

static inline void asincos_ps(float32x4_t x, float32x4_t* yasin, float32x4_t* yacos)
{
    int i = 0;
    float32x4_t one = vdupq_n_f32(1);
    float32x4_t negone = vdupq_n_f32(-1);
    float32x4_t lut[7];
    float32x4_t xv[5];
    float32x4_t a0, a1, a2, a3;
    float32x4_t phx;
    float32x4_t arcsinx, arcnsinx;
    float32x4_t sat = vdupq_n_f32(0.9999999f);
    float32x4_t m_pi_2 = vdupq_n_f32(1.570796326);
    for (i = 0; i <= 6; i++)
    {
        lut[i] = vdupq_n_f32(asinf_lut[i]);
    }

    uint32x4_t sign_mask_asin, saturate;
    sign_mask_asin = vcltq_f32(x, vdupq_n_f32(0));
    x = vabsq_f32(x);
    saturate = vcgeq_f32(x, one);
    x = vbslq_f32(saturate, sat, x);
    float32x4_t y = vsubq_f32(one, x);

#if __aarch64__
    y = vsqrtq_f32(y);
#else
    float32x4_t _reciprocal = vrsqrteq_f32(y);
    _reciprocal = vmulq_f32(vrsqrtsq_f32(vmulq_f32(y, _reciprocal), _reciprocal), _reciprocal);
    y = vmulq_f32(y, _reciprocal);
#endif

    xv[0] = vmulq_f32(x, x);
    for (i = 1; i < 5; i++)
    {
        xv[i] = vmulq_f32(xv[i - 1], x);
    }

    a0 = vaddq_f32(lut[0], vmulq_f32(lut[1], x));
    a1 = vaddq_f32(vmulq_f32(lut[2], xv[0]), vmulq_f32(lut[3], xv[1]));
    a2 = vaddq_f32(vmulq_f32(lut[4], xv[2]), vmulq_f32(lut[5], xv[3]));
    a3 = vmulq_f32(lut[6], xv[4]);
    phx = vaddq_f32(vaddq_f32(a0, vaddq_f32(a1, a2)), a3);

    arcsinx = vmulq_f32(y, phx);
    arcsinx = vsubq_f32(m_pi_2, arcsinx);
    arcnsinx = vmulq_f32(negone, arcsinx);
    arcsinx = vbslq_f32(sign_mask_asin, arcnsinx, arcsinx);

    *yasin = arcsinx;
    *yacos = vsubq_f32(m_pi_2, arcsinx);
}

static inline float32x4_t asin_ps(float32x4_t x)
{
    float32x4_t yasin, yacos;
    asincos_ps(x, &yasin, &yacos);
    return yasin;
}

static inline float32x4_t acos_ps(float32x4_t x)
{
    float32x4_t yasin, yacos;
    asincos_ps(x, &yasin, &yacos);
    return yacos;
}

static inline float32x4_t atan2_ps(float32x4_t a, float32x4_t b)
{
    //TODO neon optimize
    float tmpx[4];
    float tmpy[4];
    vst1q_f32(tmpx, a);
    vst1q_f32(tmpy, b);
    for (int i = 0; i < 4; i++)
        tmpx[i] = atan2f(tmpx[i], tmpy[i]);
    return vld1q_f32(tmpx);
}

static inline float32x4_t trunc_ps(const float32x4_t& x)
{
    // truncate toward zero
#if __aarch64__
    return vrndq_f32(x);
#else
    int32x4_t xi = vcvtq_s32_f32(x);
    return vcvtq_f32_s32(xi);
#endif
}

static inline float32x4_t fmod_ps(const float32x4_t& x, const float32x4_t& y)
{
    // fmod(x,y) = x - trunc(x/y) * y
#if __aarch64__
    float32x4_t q = vdivq_f32(x, y);
#else
    float32x4_t q = div_ps(x, y);
#endif
    float32x4_t tq = trunc_ps(q);
    return vsubq_f32(x, vmulq_f32(tq, y));
}

static inline float32x4_t round_ps(const float32x4_t& x)
{
#if __aarch64__
    return vrndnq_f32(x);
#else
    float32x4_t half = vdupq_n_f32(0.5f);
    float32x4_t one = vdupq_n_f32(1.0f);
    uint32x4_t sign_mask = vcltq_f32(x, vdupq_n_f32(0));
    float32x4_t abs_x = vabsq_f32(x);
    int32x4_t xi = vcvtq_s32_f32(abs_x);
    float32x4_t truncated = vcvtq_f32_s32(xi);
    float32x4_t diff = vsubq_f32(abs_x, truncated);
    uint32x4_t diff_gt_half = vcgtq_f32(diff, half);
    uint32x4_t diff_eq_half = vceqq_f32(diff, half);
    int32x4_t xi_and_1 = vandq_s32(xi, vdupq_n_s32(1));
    uint32x4_t is_odd = vcgtq_s32(xi_and_1, vdupq_n_s32(0));
    uint32x4_t round_up = vorrq_u32(diff_gt_half, vandq_u32(diff_eq_half, is_odd));
    float32x4_t rounded = vaddq_f32(truncated, vreinterpretq_f32_u32(vandq_u32(round_up, vreinterpretq_u32_f32(one))));
    return vbslq_f32(sign_mask, vnegq_f32(rounded), rounded);
#endif
}

static inline float32x4_t logaddexp_ps(const float32x4_t& x, const float32x4_t& y)
{
    float32x4_t max_xy = vmaxq_f32(x, y);
    float32x4_t min_xy = vminq_f32(x, y);
    float32x4_t diff = vsubq_f32(min_xy, max_xy);
    float32x4_t exp_diff = exp_ps(diff);
    float32x4_t one_plus_exp = vaddq_f32(vdupq_n_f32(1.0f), exp_diff);
    float32x4_t log_result = log_ps(one_plus_exp);
    return vaddq_f32(max_xy, log_result);
}

static inline float32x4_t sqrt_ps(const float32x4_t& x)
{
#if __aarch64__
    return vsqrtq_f32(x);
#else
    uint32x4_t zero_mask = vceqq_f32(x, vdupq_n_f32(0.f));
    float32x4_t _reciprocal = vrsqrteq_f32(x);
    _reciprocal = vmulq_f32(vrsqrtsq_f32(vmulq_f32(x, _reciprocal), _reciprocal), _reciprocal);
    float32x4_t y = vmulq_f32(x, _reciprocal);
    return vbslq_f32(zero_mask, x, y);
#endif
}

static inline float32x4_t expm1_ps(const float32x4_t& x)
{
    float32x4_t x2 = vmulq_f32(x, x);
    float32x4_t poly = vmlaq_f32(x, x2, vmlaq_f32(vdupq_n_f32(0.5f), x, vdupq_n_f32(1.0f / 6.0f)));
    float32x4_t y = vsubq_f32(exp_ps(x), vdupq_n_f32(1.f));
    uint32x4_t mask = vcltq_f32(vabsq_f32(x), vdupq_n_f32(1e-4f));
    return vbslq_f32(mask, poly, y);
}

static inline float32x4_t log1p_ps(const float32x4_t& x)
{
    float32x4_t x2 = vmulq_f32(x, x);
    float32x4_t poly = vmlaq_f32(x, x2, vmlaq_f32(vdupq_n_f32(-0.5f), x, vdupq_n_f32(1.0f / 3.0f)));
    float32x4_t y = log_ps(vaddq_f32(vdupq_n_f32(1.f), x));
    uint32x4_t mask = vcltq_f32(vabsq_f32(x), vdupq_n_f32(1e-4f));
    return vbslq_f32(mask, poly, y);
}

static inline float32x4_t sinh_ps(const float32x4_t& x)
{
    float32x4_t expm1_x = expm1_ps(x);
    float32x4_t expm1_neg_x = expm1_ps(vnegq_f32(x));
    return vmulq_f32(vsubq_f32(expm1_x, expm1_neg_x), vdupq_n_f32(0.5f));
}

static inline float32x4_t asinh_ps(const float32x4_t& x)
{
    float32x4_t ax = vabsq_f32(x);
    float32x4_t x2 = vmulq_f32(ax, ax);
    float32x4_t y = log_ps(vaddq_f32(ax, sqrt_ps(vaddq_f32(x2, vdupq_n_f32(1.f)))));
    float32x4_t y_large = vaddq_f32(log_ps(ax), vdupq_n_f32(0.6931471805599453f));
    uint32x4_t mask = vcgtq_f32(ax, vdupq_n_f32(1e19f));
    y = vbslq_f32(mask, y_large, y);
    return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(y), vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x80000000))));
}

static inline float32x4_t cosh_ps(const float32x4_t& x)
{
    float32x4_t exp_x = exp_ps(x);
    float32x4_t exp_neg_x = exp_ps(vnegq_f32(x));
    return vmulq_f32(vaddq_f32(exp_x, exp_neg_x), vdupq_n_f32(0.5f));
}

static inline float32x4_t acosh_ps(const float32x4_t& x)
{
    float32x4_t one = vdupq_n_f32(1.f);
    float32x4_t y = log_ps(vaddq_f32(x, vmulq_f32(sqrt_ps(vsubq_f32(x, one)), sqrt_ps(vaddq_f32(x, one)))));
    float32x4_t y_large = vaddq_f32(log_ps(x), vdupq_n_f32(0.6931471805599453f));
    uint32x4_t mask = vcgtq_f32(x, vdupq_n_f32(1e19f));
    return vbslq_f32(mask, y_large, y);
}

static inline float32x4_t atanh_ps(const float32x4_t& x)
{
    float32x4_t log_pos = log1p_ps(x);
    float32x4_t log_neg = log1p_ps(vnegq_f32(x));
    return vmulq_f32(vsubq_f32(log_pos, log_neg), vdupq_n_f32(0.5f));
}

static inline float32x4_t floor_ps(const float32x4_t& x)
{
#if __aarch64__
    return vrndmq_f32(x);
#else
    float32x4_t truncated = vcvtq_f32_s32(vcvtq_s32_f32(x));
    uint32x4_t need_adjust = vcltq_f32(x, truncated);
    float32x4_t adjusted = vsubq_f32(truncated, vdupq_n_f32(1.0f));
    return vbslq_f32(need_adjust, adjusted, truncated);
#endif
}

static inline float32x4_t floor_divide_ps(const float32x4_t& x, const float32x4_t& y)
{
#if __aarch64__
    float32x4_t q = vdivq_f32(x, y);
#else
    float32x4_t q = div_ps(x, y);
#endif
    return floor_ps(q);
}

static inline float32x4_t remainder_ps(const float32x4_t& x, const float32x4_t& y)
{
    float32x4_t q = div_ps(x, y);
#if __aarch64__
    q = vrndnq_f32(q);
#else
    float32x4_t half = vbslq_f32(vdupq_n_u32(0x80000000), q, vdupq_n_f32(0.5f));
    q = trunc_ps(vaddq_f32(q, half));
#endif
    float32x4_t r = VFMSQ_F32(x, q, y);
    uint32x4_t sign_y = vandq_u32(vreinterpretq_u32_f32(y), vdupq_n_u32(0x80000000));
    uint32x4_t mask = vcltq_f32(vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(r), sign_y)), vdupq_n_f32(0.f));
    return vaddq_f32(r, vreinterpretq_f32_u32(vandq_u32(mask, vreinterpretq_u32_f32(y))));
}

#include "neon_mathfun_tanh.h"

#ifndef c_erf_threshold
#define c_erf_threshold 0.927734375f
#endif

#ifndef c_erf_a0
#define c_erf_a0 -1.72853470e-5f
#define c_erf_a1 3.83197126e-4f
#define c_erf_a2 -3.88396438e-3f
#define c_erf_a3 2.42546219e-2f
#define c_erf_a4 -1.06777877e-1f
#define c_erf_a5 -6.34846687e-1f
#define c_erf_a6 -1.28717512e-1f
#endif

#ifndef c_erf_b0
#define c_erf_b0 -5.96761703e-4f
#define c_erf_b1 4.99119423e-3f
#define c_erf_b2 -2.67681349e-2f
#define c_erf_b3 1.12819925e-1f
#define c_erf_b4 -3.76125336e-1f
#define c_erf_b5 1.28379166e-1f
#endif

#ifndef c_erfc_c0
#define c_erfc_c0 -6.717941165e-01f
#define c_erfc_c1 6.726428866e-01f
#define c_erfc_c2 4.734689742e-02f
#define c_erfc_c3 -4.687999934e-02f
#define c_erfc_c4 -9.937671944e-03f
#define c_erfc_c5 8.607319556e-03f
#define c_erfc_c6 2.031952841e-03f
#define c_erfc_c7 -1.329897554e-03f
#endif

static inline float32x4_t erf_ps(float32x4_t a)
{
    float32x4_t t = vabsq_f32(a);
    float32x4_t s = vmulq_f32(a, a);

    uint32x4_t large_mask = vcgtq_f32(t, vdupq_n_f32(c_erf_threshold));

    float32x4_t r_large, r_small;

    {
        r_large = VFMAQ_F32(vdupq_n_f32(c_erf_a1), vdupq_n_f32(c_erf_a0), t);
        float32x4_t u = VFMAQ_F32(vdupq_n_f32(c_erf_a3), vdupq_n_f32(c_erf_a2), t);
        r_large = VFMAQ_F32(u, r_large, s);
        r_large = VFMAQ_F32(vdupq_n_f32(c_erf_a4), r_large, t);
        r_large = VFMAQ_F32(vdupq_n_f32(c_erf_a5), r_large, t);
        r_large = VFMAQ_F32(vdupq_n_f32(c_erf_a6), r_large, t);
        r_large = VFMAQ_F32(vnegq_f32(t), r_large, t);
        r_large = vsubq_f32(vdupq_n_f32(1.0f), exp_ps(r_large));
        uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
        r_large = vreinterpretq_f32_u32(vbslq_u32(sign_mask, vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(r_large)));
    }

    {
        r_small = vdupq_n_f32(c_erf_b0);
        r_small = VFMAQ_F32(vdupq_n_f32(c_erf_b1), r_small, s);
        r_small = VFMAQ_F32(vdupq_n_f32(c_erf_b2), r_small, s);
        r_small = VFMAQ_F32(vdupq_n_f32(c_erf_b3), r_small, s);
        r_small = VFMAQ_F32(vdupq_n_f32(c_erf_b4), r_small, s);
        r_small = VFMAQ_F32(vdupq_n_f32(c_erf_b5), r_small, s);
        r_small = VFMAQ_F32(a, r_small, a);
    }

    float32x4_t r = vbslq_f32(large_mask, r_large, r_small);

    return r;
}

static inline float32x4_t erfc_ps(float32x4_t a)
{
    float32x4_t t = vabsq_f32(a);
    float32x4_t s = vmulq_f32(a, a);

    float32x4_t _one = vdupq_n_f32(1.f);
    uint32x4_t large_mask = vcgtq_f32(t, vdupq_n_f32(c_erf_threshold));

    float32x4_t r_large, r_small;

    {
        // erfc(t) = u * exp(P(2u - 1) - t * t) with u = 1 / (1 + t / 2) and P from the c_erfc_c* coefficients,
        // fitted for t in [0.93, 10], accurate in the tail where 1 - erf(t) cancels
        float32x4_t u = div_ps(_one, VFMAQ_F32(_one, t, vdupq_n_f32(0.5f)));
        float32x4_t w = vsubq_f32(vaddq_f32(u, u), _one);
        r_large = VFMAQ_F32(vdupq_n_f32(c_erfc_c6), vdupq_n_f32(c_erfc_c7), w);
        r_large = VFMAQ_F32(vdupq_n_f32(c_erfc_c5), r_large, w);
        r_large = VFMAQ_F32(vdupq_n_f32(c_erfc_c4), r_large, w);
        r_large = VFMAQ_F32(vdupq_n_f32(c_erfc_c3), r_large, w);
        r_large = VFMAQ_F32(vdupq_n_f32(c_erfc_c2), r_large, w);
        r_large = VFMAQ_F32(vdupq_n_f32(c_erfc_c1), r_large, w);
        r_large = VFMAQ_F32(vdupq_n_f32(c_erfc_c0), r_large, w);
        r_large = VFMSQ_F32(r_large, t, t);
        r_large = vmulq_f32(u, exp_ps(r_large));

        uint32x4_t negative_mask = vcltq_f32(a, vdupq_n_f32(0.f));
        r_large = vbslq_f32(negative_mask, vsubq_f32(vdupq_n_f32(2.f), r_large), r_large);
    }

    {
        r_small = vdupq_n_f32(c_erf_b0);
        r_small = VFMAQ_F32(vdupq_n_f32(c_erf_b1), r_small, s);
        r_small = VFMAQ_F32(vdupq_n_f32(c_erf_b2), r_small, s);
        r_small = VFMAQ_F32(vdupq_n_f32(c_erf_b3), r_small, s);
        r_small = VFMAQ_F32(vdupq_n_f32(c_erf_b4), r_small, s);
        r_small = VFMAQ_F32(vdupq_n_f32(c_erf_b5), r_small, s);
        r_small = VFMAQ_F32(a, r_small, a);
        r_small = vsubq_f32(_one, r_small);
    }

    float32x4_t r = vbslq_f32(large_mask, r_large, r_small);

    return r;
}

static inline float32x4_t elu_ps(float32x4_t x, float32x4_t alpha)
{
    float32x4_t _zero = vdupq_n_f32(0.f);
    float32x4_t _one = vdupq_n_f32(1.f);
    float32x4_t _pos = vmaxq_f32(x, _zero);
    float32x4_t _neg = vminq_f32(x, _zero);
    _neg = vsubq_f32(exp_ps(_neg), _one);
    return vaddq_f32(_pos, vmulq_f32(alpha, _neg));
}

static inline float32x4_t gelu_ps(float32x4_t x)
{
    float32x4_t _half = vdupq_n_f32(0.5f);
    float32x4_t _blob = vmulq_f32(vdupq_n_f32(-0.70710678f), x);
    _blob = erfc_ps(_blob);
    return vmulq_f32(vmulq_f32(_half, x), _blob);
}

static inline float32x4_t fast_gelu_ps(float32x4_t x)
{
    float32x4_t _half = vdupq_n_f32(0.5f);
    float32x4_t _one = vdupq_n_f32(1.f);
    float32x4_t _blob = vmulq_f32(x, x);
    _blob = vmulq_f32(x, _blob);
    _blob = vmulq_f32(vdupq_n_f32(0.044715f * 0.79788452f), _blob);
    _blob = vmlaq_f32(_blob, vdupq_n_f32(0.79788452f), x);
    _blob = tanh_ps(_blob);
    _blob = vaddq_f32(_one, _blob);
    return vmulq_f32(_half, vmulq_f32(_blob, x));
}

static inline float32x4_t selu_ps(float32x4_t x, float32x4_t alphaxlambda, float32x4_t lambda)
{
    float32x4_t _zero = vdupq_n_f32(0.f);
    float32x4_t _one = vdupq_n_f32(1.f);
    uint32x4_t _lemask = vcleq_f32(x, _zero);
    float32x4_t _neg = vminq_f32(x, _zero);
    float32x4_t _nps = vsubq_f32(exp_ps(_neg), _one);
    _nps = vmulq_f32(_nps, alphaxlambda);
    float32x4_t _pps = vmulq_f32(x, lambda);
    return vbslq_f32(_lemask, _nps, _pps);
}

// Clean up macros
#undef VFMAQ_F32
#undef VFMSQ_F32

#endif // NEON_MATHFUN_H
