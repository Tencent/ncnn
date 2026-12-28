// SPDX-License-Identifier: BSD-3-Clause

#include "gateddeltarule.h"

namespace ncnn {

GatedDeltaRule::GatedDeltaRule()
{
    one_blob_only = false;
    support_inplace = false;
}

int GatedDeltaRule::load_param(const ParamDict& pd)
{
    qk_l2norm = pd.get(0, 0);
    if (qk_l2norm != 0 && qk_l2norm != 1)
        return -1;

    return 0;
}

void GatedDeltaRule::update(const float* q, const float* k, const float* v, float decay, float beta, float qscale, float kscale,
                            const Mat& prev, Mat& state, float* out) const
{
    const int size = state.w;

    // Read the decayed memory with the key. Use the output row for the residual.
    for (int j = 0; j < size; j++)
        out[j] = 0.f;

    for (int i = 0; i < state.h; i++)
    {
        const float* src = prev.row(i);
        float* dst = state.row(i);
        const float ki = k[i] * kscale;
        for (int j = 0; j < size; j++)
        {
            const float s = src[j] * decay;
            dst[j] = s;
            out[j] += ki * s;
        }
    }

    for (int j = 0; j < size; j++)
        out[j] = (v[j] - out[j]) * beta;

    for (int i = 0; i < state.h; i++)
    {
        float* dst = state.row(i);
        const float ki = k[i] * kscale;
        for (int j = 0; j < size; j++)
            dst[j] += ki * out[j];
    }

    // Read the updated state with the query.
    for (int j = 0; j < size; j++)
        out[j] = 0.f;

    for (int i = 0; i < state.h; i++)
    {
        const float* src = state.row(i);
        const float qi = q[i] * qscale;
        for (int j = 0; j < size; j++)
            out[j] += qi * src[j];
    }
}

int GatedDeltaRule::check_inputs(const std::vector<Mat>& bottom_blobs, const std::vector<Mat>& top_blobs, size_t elemsize) const
{
    if ((bottom_blobs.size() != 5 && bottom_blobs.size() != 6) || (top_blobs.size() != 1 && top_blobs.size() != 2))
        return -1;

    for (size_t i = 0; i < bottom_blobs.size(); i++)
    {
        const Mat& m = bottom_blobs[i];
        if (m.empty() || m.elemsize != elemsize || m.elempack != 1 || m.n != 1)
            return -1;
    }

    const Mat& query = bottom_blobs[0];
    const Mat& key = bottom_blobs[1];
    const Mat& value = bottom_blobs[2];
    const Mat& g = bottom_blobs[3];
    const Mat& beta = bottom_blobs[4];
    const int seqlen = query.h;
    const int heads = value.c;

    if (query.dims != 3 || key.dims != 3 || value.dims != 3 || key.w != query.w || key.h != seqlen || key.c != query.c
        || value.h != seqlen || query.c <= 0 || heads % query.c != 0)
        return -1;
    if (g.dims != 2 || g.w != heads || g.h != seqlen || beta.dims != 2 || beta.w != heads || beta.h != seqlen)
        return -1;

    const bool has_initial = bottom_blobs.size() == 6;
    if (has_initial)
    {
        const Mat& initial = bottom_blobs[5];
        if (initial.dims != 3 || initial.w != value.w || initial.h != query.w || initial.c != heads)
            return -1;
    }

    return 0;
}

int GatedDeltaRule::forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
    if (check_inputs(bottom_blobs, top_blobs, 4u))
        return -1;

    const Mat& query = bottom_blobs[0];
    const Mat& key = bottom_blobs[1];
    const Mat& value = bottom_blobs[2];
    const Mat& g = bottom_blobs[3];
    const Mat& beta = bottom_blobs[4];
    const int seqlen = query.h;
    const int heads = value.c;

    const bool has_initial = bottom_blobs.size() == 6;
    Mat& output = top_blobs[0];
    output.create_like(value, opt.blob_allocator);
    if (output.empty())
        return -100;

    Mat workspace;
    Mat& state = top_blobs.size() == 2 ? top_blobs[1] : workspace;
    // A caller may feed the previous output back as the initial state.
    if (has_initial && state.data == bottom_blobs[5].data)
        state.release();
    state.create(value.w, query.w, heads, (size_t)4u, top_blobs.size() == 2 ? opt.blob_allocator : opt.workspace_allocator);
    if (state.empty())
        return -100;

    const int group_size = heads / query.c;
    const float scale = 1.f / sqrtf((float)query.w);

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int h = 0; h < heads; h++)
    {
        const Mat q = query.channel(h / group_size);
        const Mat k = key.channel(h / group_size);
        const Mat v = value.channel(h);
        Mat y = output.channel(h);
        Mat s = state.channel(h);
        const Mat initial = has_initial ? bottom_blobs[5].channel(h) : s;
        if (!has_initial)
            s.fill(0.f);

        for (int t = 0; t < seqlen; t++)
        {
            const float* qp = q.row(t);
            const float* kp = k.row(t);
            float qscale = scale;
            float kscale = 1.f;
            if (qk_l2norm)
            {
                float qq = 0.f;
                float kk = 0.f;
                for (int i = 0; i < query.w; i++)
                {
                    qq += qp[i] * qp[i];
                    kk += kp[i] * kp[i];
                }
                qscale /= sqrtf(qq + 1e-6f);
                kscale /= sqrtf(kk + 1e-6f);
            }

            update(qp, kp, v.row(t), expf(g.row(t)[h]), beta.row(t)[h], qscale, kscale, t == 0 ? initial : s, s, y.row(t));
        }
    }

    return 0;
}

} // namespace ncnn
