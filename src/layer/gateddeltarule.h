// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_GATEDDELTARULE_H
#define LAYER_GATEDDELTARULE_H

#include "layer.h"

namespace ncnn {

class GatedDeltaRule : public Layer
{
public:
    GatedDeltaRule();

    virtual int load_param(const ParamDict& pd);

    using Layer::forward;
    virtual int forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const;

protected:
    int check_inputs(const std::vector<Mat>& bottom_blobs, const std::vector<Mat>& top_blobs, size_t elemsize) const;

    // The previous and next state may alias after the first token.
    virtual void update(const float* q, const float* k, const float* v, float decay, float beta, float qscale, float kscale,
                        const Mat& prev, Mat& state, float* out) const;

public:
    int qk_l2norm;
};

} // namespace ncnn

#endif // LAYER_GATEDDELTARULE_H
