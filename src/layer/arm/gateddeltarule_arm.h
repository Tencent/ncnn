// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_GATEDDELTARULE_ARM_H
#define LAYER_GATEDDELTARULE_ARM_H

#include "gateddeltarule.h"

namespace ncnn {

class GatedDeltaRule_arm : public GatedDeltaRule
{
public:
    GatedDeltaRule_arm();

    using GatedDeltaRule::forward;
    virtual int forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const;

protected:
    virtual void update(const float* q, const float* k, const float* v, float decay, float beta, float qscale, float kscale,
                        const Mat& prev, Mat& state, float* out) const;
};

} // namespace ncnn

#endif // LAYER_GATEDDELTARULE_ARM_H
