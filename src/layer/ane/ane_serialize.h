// Copyright 2026
// SPDX-License-Identifier: BSD-3-Clause
// Subgraph manifest serialization shared by the AneGraph layer and ncnn2ane tool.

#ifndef NCNN_ANE_SERIALIZE_H
#define NCNN_ANE_SERIALIZE_H

#include "paramdict.h"
#include "platform.h"

#include <stdint.h>
#include <string>
#include <vector>

namespace ncnn {

enum AneSubgraphParamId
{
    ANE_SUBGRAPH_PARAM_VERSION = 0,
    ANE_SUBGRAPH_PARAM_MANIFEST_SIZE = 1
};

struct NCNN_EXPORT AneChildNode
{
    std::string type;
    std::vector<int> bottoms; // local blob indices
    std::vector<int> tops;    // local blob indices
    ParamDict pd;
};

// One MIL program/session stage inside an AneGraph. Stages execute in order; a stage input
// is either an external AneGraph input (input_source_stage == -1) or an output produced by
// an earlier stage (linked via ane_evaluate_linked when the compiled tensor layouts match).
struct NCNN_EXPORT AneStageDesc
{
    std::vector<AneChildNode> nodes;
    std::vector<int> input_blobs;         // local blob id per stage input
    std::vector<int> input_source_stage;  // -1 = external input, else earlier stage index
    std::vector<int> input_source_output; // external input index, or source stage output index
    std::vector<int> output_blobs;        // local blob id per stage output
    std::vector<int> output_external;     // outer top_blob index, or -1 for internal-only outputs
};

// Returns 0 on success. Manifest is padded to a multiple of 4 bytes for ModelBin::load(n, 3).
NCNN_EXPORT int ane_serialize_manifest_stages(const std::vector<AneStageDesc>& stages, std::vector<uint8_t>& out);

NCNN_EXPORT int ane_deserialize_manifest_stages(const uint8_t* data, size_t size, std::vector<AneStageDesc>& stages);

// Single-stage convenience wrappers (external inputs 0..n-1, external outputs 0..m-1).
NCNN_EXPORT int ane_serialize_manifest(const std::vector<AneChildNode>& nodes,
                                      const std::vector<int>& input_blobs,
                                      const std::vector<int>& output_blobs,
                                      std::vector<uint8_t>& out);

NCNN_EXPORT int ane_deserialize_manifest(const uint8_t* data, size_t size,
                                        std::vector<AneChildNode>& nodes,
                                        std::vector<int>& input_blobs,
                                        std::vector<int>& output_blobs);

} // namespace ncnn

#endif // NCNN_ANE_SERIALIZE_H
