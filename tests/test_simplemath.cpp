// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "platform.h"

#include <stdio.h>

// call through volatile pointers so that the compiler cannot replace the calls with its own builtins
static float (*volatile powf_func)(float, float) = powf;
static float (*volatile ceilf_func)(float) = ceilf;
static float (*volatile asinhf_func)(float) = asinhf;

static int check(const char* name, float x, float y, float value, float expect)
{
    // negated so that nan fails, tolerance covers the approximation used by simplemath
    const float diff = value > expect ? value - expect : expect - value;
    const float scale = expect > 0.f ? expect : -expect;
    if (!(diff <= 0.0001f * scale + 0.0001f))
    {
        fprintf(stderr, "%s(%g, %g) got %f expect %f\n", name, x, y, value, expect);
        return -1;
    }

    return 0;
}

static int test_powf()
{
    static const float cases[][3] = {
        // x, y, x ** y
        {2.f, 3.f, 8.f},
        {2.f, -1.f, 0.5f},
        {4.f, 0.5f, 2.f},
        {0.f, 2.f, 0.f},
        {0.f, 0.f, 1.f},
        {3.f, 0.f, 1.f},
        {-3.f, 0.f, 1.f},
        {-3.f, 1.f, -3.f},
        {-2.f, 2.f, 4.f},
        {-2.f, 3.f, -8.f},
        {-2.f, -2.f, 0.25f},
        {-2.f, -3.f, -0.125f},
        {-0.5f, 5.f, -0.03125f}};

    int ret = 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
    {
        ret |= check("powf", cases[i][0], cases[i][1], powf_func(cases[i][0], cases[i][1]), cases[i][2]);
    }

    return ret;
}

static int test_ceilf()
{
    static const float cases[][2] = {
        {-2.5f, -2.f},
        {-1.f, -1.f},
        {-0.5f, 0.f},
        {-1e-9f, 0.f},
        {0.f, 0.f},
        {1e-9f, 1.f},
        {0.5f, 1.f},
        {1.f, 1.f},
        {2.5f, 3.f}};

    int ret = 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
    {
        ret |= check("ceilf", cases[i][0], 0.f, ceilf_func(cases[i][0]), cases[i][1]);
    }

    return ret;
}

static int test_asinhf()
{
    static const float cases[][2] = {
        {0.f, 0.f},
        {1.f, 0.8813736f},
        {100.f, 5.2983424f},
        {5000.f, 9.2103404f}};

    int ret = 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
    {
        const float x = cases[i][0];
        ret |= check("asinhf", x, 0.f, asinhf_func(x), cases[i][1]);
        ret |= check("asinhf", -x, 0.f, asinhf_func(-x), -cases[i][1]);
    }

    return ret;
}

int main()
{
    return 0
           || test_powf()
           || test_ceilf()
           || test_asinhf();
}
