// Copyright 2026
// SPDX-License-Identifier: BSD-3-Clause

#include "anegraph.h"

#include "benchmark.h"
#include "platform.h"

#if NCNN_ANE

#include "ane/ane.h"
#include "ane/ane_mil.h"
#include "ane/ane_serialize.h"

#include <algorithm>
#include <map>
#include <memory>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

namespace ncnn {

namespace {

struct AneSessionHolder
{
    ane_session* session;
    std::string mil_text;
    std::vector<uint8_t> weight_blob;
    Mutex eval_mutex;

    AneSessionHolder()
        : session(0)
    {
    }
    ~AneSessionHolder()
    {
        if (session)
        {
            ane_error err;
            memset(&err, 0, sizeof(err));
            ane_close(session, &err);
            session = 0;
        }
    }
};

Mutex g_ane_registry_mutex;
std::map<std::string, std::weak_ptr<AneSessionHolder> > g_ane_registry;

// Locks multiple session mutexes in canonical pointer order to avoid deadlocks when
// multiple stages (possibly shared across Net instances) are evaluated as a chain.
class MultiMutexGuard
{
public:
    explicit MultiMutexGuard(const std::vector<Mutex*>& mutexes)
        : m(mutexes), locked(0)
    {
        for (size_t i = 0; i < m.size(); i++)
        {
            m[i]->lock();
            locked++;
        }
    }

    ~MultiMutexGuard()
    {
        for (size_t i = locked; i > 0; i--)
            m[i - 1]->unlock();
    }

private:
    const std::vector<Mutex*>& m;
    size_t locked;
    MultiMutexGuard(const MultiMutexGuard&);
    MultiMutexGuard& operator=(const MultiMutexGuard&);
};

uint64_t fnv1a64(const void* data, size_t size, uint64_t h = 1469598103934665603ULL)
{
    const uint8_t* p = (const uint8_t*)data;
    for (size_t i = 0; i < size; i++)
    {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

std::string program_hash_key(const std::string& mil, const std::vector<uint8_t>& weights)
{
    const uint64_t h1 = fnv1a64(mil.data(), mil.size());
    const uint64_t h2 = fnv1a64(weights.empty() ? 0 : &weights[0], weights.size(), h1 ^ 0x9e3779b97f4a7c15ULL);
    char buf[80];
    snprintf(buf, sizeof(buf), "%016llx%016llx_%zu_%zu",
             (unsigned long long)h1, (unsigned long long)h2, mil.size(), weights.size());
    return std::string(buf);
}

int resolve_tensor_slot(ane_session* s, ane_direction dir, const char* expected_name, size_t fallback_index)
{
    size_t count = ane_count(s, dir);
    if (count == 0) return -1;

    size_t idx = (size_t)-1;
    ane_error err;
    memset(&err, 0, sizeof(err));
    if (ane_find_tensor(s, dir, expected_name, &idx, &err) == ANE_OK && idx < count)
        return (int)idx;

    // Compiled MIL output names may be decorated (e.g. "out_0@output"); match prefix before '@'.
    const size_t nlen = strlen(expected_name);
    int match = -1;
    for (size_t i = 0; i < count; i++)
    {
        const ane_tensor* t = ane_info(s, dir, i);
        if (!t) continue;
        if (strncmp(t->name, expected_name, nlen) == 0 && (t->name[nlen] == '\0' || t->name[nlen] == '@'))
        {
            if (match != -1)
            {
                match = -1;
                break;
            } // ambiguous
            match = (int)i;
        }
    }
    if (match != -1) return match;

    if (fallback_index < count) return (int)fallback_index;
    return -1;
}

bool copy_mat_to_dense(const Mat& m, const AneTensorShape& shape, std::vector<float>& buf)
{
    if (m.dims != shape.dims || m.elemsize != 4u || m.elempack != 1) return false;
    if (m.w != shape.w || (shape.dims >= 2 && m.h != shape.h) || (shape.dims == 3 && m.c != shape.c))
        return false;

    const size_t C = (size_t)shape.milC();
    const size_t HW = (size_t)shape.milH() * shape.milW();
    if (buf.size() != C * HW) buf.resize(C * HW);

    if (shape.dims == 3)
    {
        for (size_t c = 0; c < C; c++)
        {
            const Mat mc = m.channel((int)c);
            if (!mc.data) return false;
            memcpy(buf.data() + c * HW, mc.data, HW * sizeof(float));
        }
    }
    else
    {
        if (!m.data) return false;
        memcpy(buf.data(), m.data, HW * sizeof(float));
    }
    return true;
}

void create_mat_from_shape(const AneTensorShape& s, Mat& m, Allocator* allocator)
{
    if (s.dims == 1)
        m.create(s.w, (size_t)4u, allocator);
    else if (s.dims == 2)
        m.create(s.w, s.h, (size_t)4u, allocator);
    else
        m.create(s.w, s.h, s.c, (size_t)4u, allocator);
}

} // namespace

class AneGraphPrivate
{
public:
    struct StageRuntime
    {
        AneStageDesc desc;
        std::vector<Layer*> child_layers;
        int local_blob_count;

        StageRuntime()
            : local_blob_count(0)
        {
        }
    };

    struct StagePlan
    {
        std::shared_ptr<AneSessionHolder> holder;
        std::vector<int> input_slots;
        std::vector<int> output_slots;
        std::vector<AneTensorShape> output_shapes;
    };

    struct ShapePlan
    {
        std::vector<StagePlan> stages;
        std::vector<int> output_source_stage;
        std::vector<int> output_source_index;
    };

    ParamDict pd;
    std::vector<StageRuntime> stages;
    std::vector<Layer*> children_with_pipeline;
    int outer_input_count;
    int outer_output_count;
    bool children_pipeline_ready;
    Mutex mutex;

    std::map<std::string, ShapePlan> session_cache;
    std::map<std::string, std::string> failed_shapes;

    // Profiling is opt-in via NCNN_ANE_PROFILE=1: per-forward wall time, plan build
    // (MIL generation + session compile/load), and ANE write/evaluate/read phase
    // timings are accumulated and summarized when the layer is destroyed.
    struct ProfCount
    {
        int count;
        double ms;
        ProfCount()
            : count(0), ms(0.0)
        {
        }
    };

    bool profile_enabled;
    bool profile_printed;
    std::string profile_name;
    ProfCount prof_forward;
    ProfCount prof_plan_build;
    ProfCount prof_write;
    ProfCount prof_eval;
    ProfCount prof_read;
    ProfCount prof_cpu_fallback;
    std::vector<ProfCount> prof_stage_write;
    std::vector<ProfCount> prof_stage_eval;
    std::vector<ProfCount> prof_stage_read;

    static bool env_flag(const char* key)
    {
        const char* v = getenv(key);
        return v && v[0] && strcmp(v, "0") != 0;
    }

    void reset_profile_vectors()
    {
        prof_stage_write.assign(stages.size(), ProfCount());
        prof_stage_eval.assign(stages.size(), ProfCount());
        prof_stage_read.assign(stages.size(), ProfCount());
    }

    void print_profile()
    {
        if (!profile_enabled || profile_printed) return;
        if (prof_forward.count == 0 && prof_plan_build.count == 0) return;
        profile_printed = true;

        const double ane_ms = prof_write.ms + prof_eval.ms + prof_read.ms;
        const double pct = ane_ms > 0.0 ? 100.0 / ane_ms : 0.0;
        const int fwd = prof_forward.count > 0 ? prof_forward.count : 1;
        NCNN_LOGE("AneGraph (%s) profile: forwards=%d plan_builds=%d cpu_fallbacks=%d",
                  profile_name.c_str(), prof_forward.count, prof_plan_build.count, prof_cpu_fallback.count);
        NCNN_LOGE("AneGraph (%s) profile: forward total=%.3f ms avg=%.3f ms",
                  profile_name.c_str(), prof_forward.ms, prof_forward.ms / fwd);
        NCNN_LOGE("AneGraph (%s) profile: plan_build total=%.3f ms avg=%.3f ms",
                  profile_name.c_str(), prof_plan_build.ms, prof_plan_build.count > 0 ? prof_plan_build.ms / prof_plan_build.count : 0.0);
        NCNN_LOGE("AneGraph (%s) profile: ane write total=%.3f ms avg=%.3f ms (%.1f%%)",
                  profile_name.c_str(), prof_write.ms, prof_write.ms / fwd, prof_write.ms * pct);
        NCNN_LOGE("AneGraph (%s) profile: ane eval total=%.3f ms avg=%.3f ms (%.1f%%)",
                  profile_name.c_str(), prof_eval.ms, prof_eval.ms / fwd, prof_eval.ms * pct);
        NCNN_LOGE("AneGraph (%s) profile: ane read total=%.3f ms avg=%.3f ms (%.1f%%)",
                  profile_name.c_str(), prof_read.ms, prof_read.ms / fwd, prof_read.ms * pct);
        NCNN_LOGE("AneGraph (%s) profile: cpu fallback total=%.3f ms avg=%.3f ms",
                  profile_name.c_str(), prof_cpu_fallback.ms, prof_cpu_fallback.ms / fwd);
        for (size_t si = 0; si < stages.size(); si++)
        {
            NCNN_LOGE("AneGraph (%s) profile: stage[%zu] eval avg=%.3f ms (n=%d) write avg=%.3f ms read avg=%.3f ms",
                      profile_name.c_str(), si,
                      prof_stage_eval[si].count ? prof_stage_eval[si].ms / prof_stage_eval[si].count : 0.0,
                      prof_stage_eval[si].count,
                      prof_stage_write[si].count ? prof_stage_write[si].ms / prof_stage_write[si].count : 0.0,
                      prof_stage_read[si].count ? prof_stage_read[si].ms / prof_stage_read[si].count : 0.0);
        }
    }

    AneGraphPrivate()
        : outer_input_count(0), outer_output_count(0), children_pipeline_ready(false), profile_enabled(env_flag("NCNN_ANE_PROFILE")), profile_printed(false)
    {
    }

    ~AneGraphPrivate()
    {
        print_profile();
        for (size_t si = 0; si < stages.size(); si++)
        {
            for (size_t i = 0; i < stages[si].child_layers.size(); i++)
                delete stages[si].child_layers[i];
        }
    }

    int load_model_from_bin(const ModelBin& mb)
    {
#if !NCNN_STRING
        (void)mb;
        return -1;
#else
        const int manifest_size = pd.get(ANE_SUBGRAPH_PARAM_MANIFEST_SIZE, 0);
        if (manifest_size <= 0 || manifest_size > (64 << 20))
        {
            NCNN_LOGE("AneGraph invalid manifest size %d", manifest_size);
            return -1;
        }

        Mat manifest = mb.load(manifest_size, 3);
        if (manifest.empty() || !manifest.data)
        {
            NCNN_LOGE("AneGraph failed to read manifest bytes");
            return -100;
        }

        std::vector<AneStageDesc> descs;
        if (ane_deserialize_manifest_stages((const uint8_t*)manifest.data, (size_t)manifest_size, descs) != 0)
        {
            NCNN_LOGE("AneGraph failed to parse manifest");
            return -1;
        }
        if (descs.empty() || descs.size() > 1024)
            return -1;

        stages.clear();
        stages.resize(descs.size());

        int max_outer_in = -1;
        int max_outer_out = -1;
        for (size_t si = 0; si < descs.size(); si++)
        {
            AneStageDesc& desc = descs[si];
            StageRuntime& rt = stages[si];
            rt.desc = desc;

            if (rt.desc.nodes.empty()) return -1;
            if (rt.desc.input_blobs.empty() || rt.desc.input_blobs.size() > 32) return -1;
            if (rt.desc.output_blobs.empty() || rt.desc.output_blobs.size() > 32) return -1;
            if (rt.desc.input_source_stage.size() != rt.desc.input_blobs.size()) return -1;
            if (rt.desc.input_source_output.size() != rt.desc.input_blobs.size()) return -1;
            if (rt.desc.output_external.size() != rt.desc.output_blobs.size()) return -1;

            int max_local = -1;
            for (size_t i = 0; i < rt.desc.input_blobs.size(); i++)
            {
                if (rt.desc.input_blobs[i] < 0 || rt.desc.input_blobs[i] > 65535) return -1;
                if (rt.desc.input_blobs[i] > max_local) max_local = rt.desc.input_blobs[i];

                const int src_stage = rt.desc.input_source_stage[i];
                const int src_out = rt.desc.input_source_output[i];
                if (src_stage < -1 || src_stage >= (int)si) return -1;
                if (src_stage >= 0)
                {
                    if (src_out < 0 || src_out >= (int)stages[(size_t)src_stage].desc.output_blobs.size()) return -1;
                }
                else
                {
                    if (src_out < 0 || src_out > 1023) return -1;
                    if (src_out > max_outer_in) max_outer_in = src_out;
                }
            }
            for (size_t j = 0; j < rt.desc.output_blobs.size(); j++)
            {
                if (rt.desc.output_blobs[j] < 0 || rt.desc.output_blobs[j] > 65535) return -1;
                if (rt.desc.output_blobs[j] > max_local) max_local = rt.desc.output_blobs[j];

                const int ext = rt.desc.output_external[j];
                if (ext < -1 || ext > 1023) return -1;
                if (ext > max_outer_out) max_outer_out = ext;
            }

            rt.child_layers.resize(rt.desc.nodes.size(), 0);
            for (size_t ni = 0; ni < rt.desc.nodes.size(); ni++)
            {
                const AneChildNode& n = rt.desc.nodes[ni];
                if (n.type.empty() || n.tops.empty() || n.tops.size() > 8) return -1;
                for (size_t j = 0; j < n.tops.size(); j++)
                {
                    if (n.tops[j] < 0 || n.tops[j] > 65535) return -1;
                    if (n.tops[j] > max_local) max_local = n.tops[j];
                }
                for (size_t j = 0; j < n.bottoms.size(); j++)
                {
                    if (n.bottoms[j] < 0 || n.bottoms[j] > 65535) return -1;
                    if (n.bottoms[j] > max_local) max_local = n.bottoms[j];
                }

                // Avoid nested AneGraph inside AneGraph (would recurse into ANE fallback loops).
                if (n.type == "AneGraph") return -1;

                Layer* cl = create_layer_naive(n.type.c_str());
                if (!cl)
                {
                    NCNN_LOGE("AneGraph create_layer_naive(%s) failed", n.type.c_str());
                    return -1;
                }
                rt.child_layers[ni] = cl;
                if (cl->load_param(n.pd) != 0)
                {
                    NCNN_LOGE("AneGraph stage %zu child %zu (%s) load_param failed", si, ni, n.type.c_str());
                    return -1;
                }
            }
            rt.local_blob_count = max_local + 1;
        }

        outer_input_count = max_outer_in + 1;
        outer_output_count = max_outer_out + 1;
        if (outer_input_count <= 0 || outer_input_count > 1024) return -1;
        if (outer_output_count <= 0 || outer_output_count > 1024) return -1;

        std::vector<int> in_seen((size_t)outer_input_count, 0);
        std::vector<int> out_seen((size_t)outer_output_count, 0);
        for (size_t si = 0; si < stages.size(); si++)
        {
            const AneStageDesc& desc = stages[si].desc;
            for (size_t i = 0; i < desc.input_blobs.size(); i++)
            {
                if (desc.input_source_stage[i] < 0)
                    in_seen[(size_t)desc.input_source_output[i]] = 1;
            }
            for (size_t j = 0; j < desc.output_blobs.size(); j++)
            {
                const int ext = desc.output_external[j];
                if (ext < 0) continue;
                if (++out_seen[(size_t)ext] > 1) return -1;
            }
        }
        for (size_t i = 0; i < in_seen.size(); i++)
            if (!in_seen[i]) return -1;
        for (size_t o = 0; o < out_seen.size(); o++)
            if (out_seen[o] != 1) return -1;

        // Child weights are stored in stage order, then node order.
        for (size_t si = 0; si < stages.size(); si++)
        {
            for (size_t ni = 0; ni < stages[si].child_layers.size(); ni++)
            {
                int ret = stages[si].child_layers[ni]->load_model(mb);
                if (ret != 0)
                {
                    NCNN_LOGE("AneGraph stage %zu child %zu (%s) load_model failed %d",
                              si, ni, stages[si].child_layers[ni]->type.c_str(), ret);
                    return ret;
                }
            }
        }
        reset_profile_vectors();
        return 0;
#endif
    }

    int ensure_children_pipeline(const Option& opt)
    {
        if (children_pipeline_ready) return 0;
        for (size_t si = 0; si < stages.size(); si++)
        {
            for (size_t ni = 0; ni < stages[si].child_layers.size(); ni++)
            {
                Layer* cl = stages[si].child_layers[ni];
                int ret = cl->create_pipeline(opt);
                if (ret != 0)
                {
                    NCNN_LOGE("AneGraph stage %zu child %zu create_pipeline failed %d", si, ni, ret);
                    for (size_t k = 0; k < children_with_pipeline.size(); k++)
                        children_with_pipeline[k]->destroy_pipeline(opt);
                    children_with_pipeline.clear();
                    return ret;
                }
                children_with_pipeline.push_back(cl);
            }
        }
        children_pipeline_ready = true;
        return 0;
    }

    void release_children_pipeline(const Option& opt)
    {
        for (size_t k = 0; k < children_with_pipeline.size(); k++)
            children_with_pipeline[k]->destroy_pipeline(opt);
        children_with_pipeline.clear();
        children_pipeline_ready = false;
    }

    int run_cpu_timed(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt)
    {
        if (!profile_enabled)
            return forward_cpu(bottom_blobs, top_blobs, opt);
        const double t0 = get_current_time();
        const int ret = forward_cpu(bottom_blobs, top_blobs, opt);
        prof_cpu_fallback.count++;
        prof_cpu_fallback.ms += get_current_time() - t0;
        return ret;
    }

    int forward_dispatch(const char* layer_name, const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt)
    {
        const char* disable = getenv("NCNN_ANE_DISABLE");
        if (disable && disable[0] && strcmp(disable, "0") != 0)
            return run_cpu_timed(bottom_blobs, top_blobs, opt);

        if (bottom_blobs.size() != (size_t)outer_input_count)
            return run_cpu_timed(bottom_blobs, top_blobs, opt);

        std::string shape_key;
        bool can_try_ane = true;
        for (size_t i = 0; i < bottom_blobs.size(); i++)
        {
            const Mat& m = bottom_blobs[i];
            if (m.empty() || m.dims < 1 || m.dims > 3 || m.elemsize != 4u || m.elempack != 1)
            {
                can_try_ane = false;
                break;
            }
            char part[64];
            snprintf(part, sizeof(part), "%d:%d,%d,%d;", m.dims, m.w, m.dims >= 2 ? m.h : 1, m.dims == 3 ? m.c : 1);
            shape_key += part;
        }

        if (!can_try_ane)
            return run_cpu_timed(bottom_blobs, top_blobs, opt);

        if (failed_shapes.find(shape_key) != failed_shapes.end())
            return run_cpu_timed(bottom_blobs, top_blobs, opt);

        ShapePlan* plan_ptr = 0;
        std::map<std::string, ShapePlan>::iterator it = session_cache.find(shape_key);
        if (it != session_cache.end())
        {
            plan_ptr = &it->second;
        }
        else
        {
            ShapePlan plan;
            std::string err_msg;
            const double t_build0 = profile_enabled ? get_current_time() : 0.0;
            const int build_ret = build_plan(bottom_blobs, plan, err_msg);
            if (profile_enabled)
            {
                prof_plan_build.count++;
                prof_plan_build.ms += get_current_time() - t_build0;
            }
            if (build_ret != 0)
            {
                NCNN_LOGE("AneGraph (%s) ANE plan failed: %s; using CPU fallback", layer_name, err_msg.c_str());
                failed_shapes[shape_key] = err_msg;
                return run_cpu_timed(bottom_blobs, top_blobs, opt);
            }
            plan_ptr = &session_cache.insert(std::make_pair(shape_key, plan)).first->second;
        }

        if (forward_ane(bottom_blobs, top_blobs, opt, *plan_ptr, layer_name) != 0)
            return run_cpu_timed(bottom_blobs, top_blobs, opt);
        return 0;
    }

    int forward_cpu(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt)
    {
        if (bottom_blobs.size() != (size_t)outer_input_count)
            return -1;
        if (ensure_children_pipeline(opt) != 0)
            return -1;

        Option opt_child(opt);
        opt_child.use_packing_layout = false;
        opt_child.use_fp16_storage = false;
        opt_child.use_bf16_storage = false;
        opt_child.use_int8_storage = false;

        std::vector<std::vector<Mat> > stage_outputs(stages.size());
        std::vector<Mat> outer_outputs((size_t)outer_output_count);

        for (size_t si = 0; si < stages.size(); si++)
        {
            const AneStageDesc& desc = stages[si].desc;
            std::vector<Mat> blob_mats((size_t)stages[si].local_blob_count);

            for (size_t i = 0; i < desc.input_blobs.size(); i++)
            {
                const int src_stage = desc.input_source_stage[i];
                const int src_out = desc.input_source_output[i];
                if (src_stage < 0)
                    blob_mats[(size_t)desc.input_blobs[i]] = bottom_blobs[(size_t)src_out];
                else
                    blob_mats[(size_t)desc.input_blobs[i]] = stage_outputs[(size_t)src_stage][(size_t)src_out];
            }

            for (size_t ni = 0; ni < desc.nodes.size(); ni++)
            {
                const AneChildNode& n = desc.nodes[ni];
                std::vector<Mat> cin(n.bottoms.size());
                for (size_t j = 0; j < n.bottoms.size(); j++)
                    cin[j] = blob_mats[(size_t)n.bottoms[j]];

                std::vector<Mat> cout(n.tops.size());
                Layer* cl = stages[si].child_layers[ni];
                int ret;
                if (cl->one_blob_only && cin.size() == 1 && cout.size() == 1)
                    ret = cl->forward(cin[0], cout[0], opt_child);
                else
                    ret = cl->forward(cin, cout, opt_child);

                if (ret != 0)
                {
                    NCNN_LOGE("AneGraph CPU stage %zu child %zu (%s) forward failed %d", si, ni, cl->type.c_str(), ret);
                    return ret;
                }

                for (size_t j = 0; j < n.tops.size(); j++)
                    blob_mats[(size_t)n.tops[j]] = cout[j];
            }

            stage_outputs[si].resize(desc.output_blobs.size());
            for (size_t j = 0; j < desc.output_blobs.size(); j++)
            {
                stage_outputs[si][j] = blob_mats[(size_t)desc.output_blobs[j]];
                const int ext = desc.output_external[j];
                if (ext >= 0)
                    outer_outputs[(size_t)ext] = stage_outputs[si][j];
            }
        }

        top_blobs.resize((size_t)outer_output_count);
        for (size_t o = 0; o < outer_outputs.size(); o++)
            top_blobs[o] = outer_outputs[o];
        return 0;
    }

    std::shared_ptr<AneSessionHolder> acquire_global_session(const std::string& mil, const std::vector<uint8_t>& weights, std::string& err_msg)
    {
        const std::string key = program_hash_key(mil, weights);

        MutexLockGuard g(g_ane_registry_mutex);
        std::map<std::string, std::weak_ptr<AneSessionHolder> >::iterator it = g_ane_registry.find(key);
        if (it != g_ane_registry.end())
        {
            std::shared_ptr<AneSessionHolder> existing = it->second.lock();
            if (existing && existing->mil_text == mil && existing->weight_blob == weights)
                return existing;
        }

        ane_weight w;
        w.name = "weights.bin";
        w.data = weights.empty() ? (const void*)0 : (const void*)&weights[0];
        w.bytes = weights.size();

        uint32_t record_count = 0;
        if (weights.size() >= 8)
            memcpy(&record_count, &weights[0], 4);

        ane_program prog;
        prog.mil = mil.data();
        prog.bytes = mil.size();
        prog.weights = record_count > 0 ? &w : 0;
        prog.weight_count = record_count > 0 ? 1 : 0;

        ane_session* raw = 0;
        ane_setup_times times;
        times.compile_ns = 0;
        times.load_ns = 0;
        ane_error err;
        memset(&err, 0, sizeof(err));

        ane_status st = ane_open(&prog, &raw, &times, &err);
        if (st != ANE_OK || !raw)
        {
            err_msg = err.message[0] ? err.message : "ane_open failed without message";
            char codebuf[16];
            snprintf(codebuf, sizeof(codebuf), " (status=%d)", (int)st);
            err_msg += codebuf;
            return std::shared_ptr<AneSessionHolder>();
        }

        std::shared_ptr<AneSessionHolder> holder = std::make_shared<AneSessionHolder>();
        holder->session = raw;
        holder->mil_text = mil;
        holder->weight_blob = weights;

        if (g_ane_registry.size() > 128)
        {
            for (std::map<std::string, std::weak_ptr<AneSessionHolder> >::iterator jt = g_ane_registry.begin(); jt != g_ane_registry.end();)
            {
                if (jt->second.expired())
                    jt = g_ane_registry.erase(jt);
                else
                    ++jt;
            }
        }
        g_ane_registry[key] = holder;

        NCNN_LOGE("AneGraph: ANE session compiled (compile=%.1f ms, load=%.1f ms)",
                  times.compile_ns / 1e6, times.load_ns / 1e6);
        return holder;
    }

    int build_plan(const std::vector<Mat>& bottom_blobs, ShapePlan& plan, std::string& err_msg)
    {
        const size_t input_count = bottom_blobs.size();
        std::vector<AneTensorShape> outer_input_shapes(input_count);
        for (size_t i = 0; i < input_count; i++)
        {
            const Mat& m = bottom_blobs[i];
            if (m.empty() || m.dims < 1 || m.dims > 3 || m.elemsize != 4u || m.elempack != 1)
            {
                err_msg = "unsupported input tensor layout";
                return -1;
            }
            outer_input_shapes[i] = AneTensorShape(m.dims, m.w, m.dims >= 2 ? m.h : 1, m.dims == 3 ? m.c : 1);
        }

        plan.stages.resize(stages.size());
        plan.output_source_stage.assign((size_t)outer_output_count, -1);
        plan.output_source_index.assign((size_t)outer_output_count, -1);

        for (size_t si = 0; si < stages.size(); si++)
        {
            const AneStageDesc& desc = stages[si].desc;
            std::vector<AneTensorShape> stage_input_shapes(desc.input_blobs.size());
            for (size_t i = 0; i < desc.input_blobs.size(); i++)
            {
                const int src_stage = desc.input_source_stage[i];
                const int src_out = desc.input_source_output[i];
                if (src_stage < 0)
                    stage_input_shapes[i] = outer_input_shapes[(size_t)src_out];
                else
                    stage_input_shapes[i] = plan.stages[(size_t)src_stage].output_shapes[(size_t)src_out];
            }

            std::string mil_text;
            std::vector<uint8_t> weights;
            std::vector<AneTensorShape> out_shapes;
            int mil_ret = ane_generate_mil(desc.nodes, stages[si].child_layers,
                                           (int)desc.input_blobs.size(), desc.input_blobs,
                                           (int)desc.output_blobs.size(), desc.output_blobs,
                                           stage_input_shapes, mil_text, weights, out_shapes);
            if (mil_ret != 0)
            {
                err_msg = "unsupported mil lowering";
                return -1;
            }

            std::string open_err;
            std::shared_ptr<AneSessionHolder> holder = acquire_global_session(mil_text, weights, open_err);
            if (!holder)
            {
                err_msg = open_err;
                return -1;
            }

            StagePlan& sp = plan.stages[si];
            sp.holder = holder;
            sp.output_shapes = out_shapes;

            const size_t in_count = desc.input_blobs.size();
            const size_t out_count = desc.output_blobs.size();
            if (ane_count(holder->session, ANE_INPUT) != in_count || ane_count(holder->session, ANE_OUTPUT) != out_count)
            {
                err_msg = "compiled I/O count mismatch";
                return -1;
            }

            for (size_t i = 0; i < in_count; i++)
            {
                const std::string slot_name = "in_" + std::to_string(i);
                const int slot = resolve_tensor_slot(holder->session, ANE_INPUT, slot_name.c_str(), i);
                if (slot < 0)
                {
                    err_msg = "input slot resolution failed";
                    return -1;
                }
                const ane_tensor* info = ane_info(holder->session, ANE_INPUT, (size_t)slot);
                if (!info || info->elements != stage_input_shapes[i].elements())
                {
                    err_msg = "input tensor shape mismatch";
                    return -1;
                }
                sp.input_slots.push_back(slot);
            }

            for (size_t j = 0; j < out_count; j++)
            {
                const std::string slot_name = "out_" + std::to_string(j);
                const int slot = resolve_tensor_slot(holder->session, ANE_OUTPUT, slot_name.c_str(), j);
                if (slot < 0)
                {
                    err_msg = "output slot resolution failed";
                    return -1;
                }
                const ane_tensor* info = ane_info(holder->session, ANE_OUTPUT, (size_t)slot);
                if (!info || info->elements != out_shapes[j].elements())
                {
                    err_msg = "output tensor shape mismatch";
                    return -1;
                }
                sp.output_slots.push_back(slot);

                const int ext = desc.output_external[j];
                if (ext >= 0)
                {
                    if (plan.output_source_stage[(size_t)ext] != -1)
                    {
                        err_msg = "duplicate outer output";
                        return -1;
                    }
                    plan.output_source_stage[(size_t)ext] = (int)si;
                    plan.output_source_index[(size_t)ext] = (int)j;
                }
            }

            for (size_t i = 0; i < in_count; i++)
            {
                const int src_stage = desc.input_source_stage[i];
                if (src_stage < 0) continue;

                const StagePlan& ssp = plan.stages[(size_t)src_stage];
                if (ssp.holder.get() == holder.get())
                {
                    err_msg = "self-linked session";
                    return -1;
                }
                const int src_out = desc.input_source_output[i];
                const ane_tensor* dst = ane_info(holder->session, ANE_INPUT, (size_t)sp.input_slots[i]);
                const ane_tensor* src = ane_info(ssp.holder->session, ANE_OUTPUT, (size_t)ssp.output_slots[(size_t)src_out]);
                if (!dst || !src || dst->dtype != src->dtype || dst->channels != src->channels || dst->height != src->height || dst->width != src->width || dst->row_bytes != src->row_bytes || dst->plane_bytes != src->plane_bytes || dst->batch_bytes != src->batch_bytes || ane_procedure_count(ssp.holder->session) == 0)
                {
                    err_msg = "incompatible linked tensor layout";
                    return -1;
                }
            }
        }

        for (size_t oi = 0; oi < (size_t)outer_output_count; oi++)
        {
            if (plan.output_source_stage[oi] < 0)
            {
                err_msg = "unassigned outer output";
                return -1;
            }
        }
        return 0;
    }

    int forward_ane(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt, const ShapePlan& plan, const char* layer_name)
    {
        std::vector<AneSessionHolder*> unique_holders;
        for (size_t si = 0; si < plan.stages.size(); si++)
        {
            AneSessionHolder* h = plan.stages[si].holder.get();
            bool found = false;
            for (size_t k = 0; k < unique_holders.size(); k++)
            {
                if (unique_holders[k] == h)
                {
                    found = true;
                    break;
                }
            }
            if (!found) unique_holders.push_back(h);
        }
        std::sort(unique_holders.begin(), unique_holders.end(), holder_ptr_less);
        std::vector<Mutex*> mutexes;
        mutexes.reserve(unique_holders.size());
        for (size_t k = 0; k < unique_holders.size(); k++)
            mutexes.push_back(&unique_holders[k]->eval_mutex);
        MultiMutexGuard lock_all(mutexes);

        std::vector<float> scratch;

        for (size_t si = 0; si < stages.size(); si++)
        {
            const AneStageDesc& desc = stages[si].desc;
            const StagePlan& sp = plan.stages[si];
            AneSessionHolder* h = sp.holder.get();

            ane_error err;
            memset(&err, 0, sizeof(err));

            double t_write0 = profile_enabled ? get_current_time() : 0.0;
            bool wrote_input = false;
            for (size_t i = 0; i < desc.input_blobs.size(); i++)
            {
                if (desc.input_source_stage[i] >= 0) continue;
                const int ext = desc.input_source_output[i];
                const Mat& m = bottom_blobs[(size_t)ext];
                const AneTensorShape shape(m.dims, m.w, m.dims >= 2 ? m.h : 1, m.dims == 3 ? m.c : 1);
                if (!copy_mat_to_dense(m, shape, scratch))
                    return -1;
                ane_status st = ane_write(h->session, (size_t)sp.input_slots[i], scratch.data(), scratch.size(), &err);
                if (st != ANE_OK)
                {
                    NCNN_LOGE("AneGraph (%s) stage %zu ane_write failed (%d): %s", layer_name, si, (int)st, err.message);
                    return -1;
                }
                wrote_input = true;
            }
            if (profile_enabled && wrote_input && si < prof_stage_write.size())
            {
                const double dt = get_current_time() - t_write0;
                prof_write.count++;
                prof_write.ms += dt;
                prof_stage_write[si].count++;
                prof_stage_write[si].ms += dt;
            }

            std::vector<ane_link> links;
            for (size_t i = 0; i < desc.input_blobs.size(); i++)
            {
                const int src_stage = desc.input_source_stage[i];
                if (src_stage < 0) continue;
                const StagePlan& ssp = plan.stages[(size_t)src_stage];
                ane_link l;
                l.input = (size_t)sp.input_slots[i];
                l.source = ssp.holder->session;
                l.source_procedure = 0;
                l.output = (size_t)ssp.output_slots[(size_t)desc.input_source_output[i]];
                links.push_back(l);
            }

            const double t_eval0 = profile_enabled ? get_current_time() : 0.0;
            ane_status st;
            if (links.empty())
                st = ane_evaluate(h->session, &err);
            else
                st = ane_evaluate_linked(h->session, &links[0], links.size(), &err);
            if (profile_enabled && si < prof_stage_eval.size())
            {
                const double dt = get_current_time() - t_eval0;
                prof_eval.count++;
                prof_eval.ms += dt;
                prof_stage_eval[si].count++;
                prof_stage_eval[si].ms += dt;
            }
            if (st != ANE_OK)
            {
                NCNN_LOGE("AneGraph (%s) stage %zu evaluate%s failed (%d): %s",
                          layer_name, si, links.empty() ? "" : "_linked", (int)st, err.message);
                return -1;
            }
        }

        top_blobs.resize((size_t)outer_output_count);
        for (int oi = 0; oi < outer_output_count; oi++)
        {
            const int si = plan.output_source_stage[(size_t)oi];
            const int j = plan.output_source_index[(size_t)oi];
            const StagePlan& sp = plan.stages[(size_t)si];
            AneSessionHolder* h = sp.holder.get();
            const AneTensorShape& os = sp.output_shapes[(size_t)j];
            const ane_tensor* info = ane_info(h->session, ANE_OUTPUT, (size_t)sp.output_slots[(size_t)j]);
            if (!info || info->elements != os.elements())
                return -1;

            const double t_read0 = profile_enabled ? get_current_time() : 0.0;
            scratch.resize(info->elements);
            ane_error err;
            memset(&err, 0, sizeof(err));
            ane_status st = ane_read(h->session, (size_t)sp.output_slots[(size_t)j], scratch.data(), scratch.size(), &err);
            if (st != ANE_OK)
            {
                NCNN_LOGE("AneGraph (%s) ane_read failed (%d): %s", layer_name, (int)st, err.message);
                return -1;
            }

            Mat out;
            create_mat_from_shape(os, out, opt.blob_allocator);
            if (out.empty()) return -100;

            if (os.dims == 3)
            {
                const size_t HW = (size_t)os.milH() * os.milW();
                for (int c = 0; c < os.c; c++)
                {
                    Mat oc = out.channel(c);
                    memcpy(oc.data, scratch.data() + (size_t)c * HW, HW * sizeof(float));
                }
            }
            else
            {
                memcpy(out.data, scratch.data(), os.elements() * sizeof(float));
            }
            top_blobs[(size_t)oi] = out;
            if (profile_enabled && si >= 0 && (size_t)si < prof_stage_read.size())
            {
                const double dt = get_current_time() - t_read0;
                prof_read.count++;
                prof_read.ms += dt;
                prof_stage_read[(size_t)si].count++;
                prof_stage_read[(size_t)si].ms += dt;
            }
        }
        return 0;
    }

    static bool holder_ptr_less(AneSessionHolder* a, AneSessionHolder* b)
    {
        return (uintptr_t)a < (uintptr_t)b;
    }
};

AneGraph::AneGraph()
    : d(new AneGraphPrivate)
{
    one_blob_only = false;
    support_inplace = false;
    support_packing = false;
    support_fp16_storage = false;
    support_bf16_storage = false;
    support_int8_storage = false;
    support_batch = false;
    support_vulkan = false;
}

AneGraph::~AneGraph()
{
    d->session_cache.clear();
    Option opt;
    d->release_children_pipeline(opt);
    delete d;
}

int AneGraph::load_param(const ParamDict& pd)
{
    d->pd = pd;
    return 0;
}

int AneGraph::load_model(const ModelBin& mb)
{
    return d->load_model_from_bin(mb);
}

int AneGraph::destroy_pipeline(const Option& opt)
{
    MutexLockGuard g(d->mutex);
    d->session_cache.clear();
    d->failed_shapes.clear();
    d->release_children_pipeline(opt);
    d->print_profile();
    return 0;
}

int AneGraph::forward(const std::vector<Mat>& bottom_blobs, std::vector<Mat>& top_blobs, const Option& opt) const
{
    MutexLockGuard g(d->mutex);

    if (!d->profile_enabled && AneGraphPrivate::env_flag("NCNN_ANE_PROFILE"))
        d->profile_enabled = true;
    if (d->profile_name.empty() && !name.empty())
        d->profile_name = name;

    const bool prof = d->profile_enabled;
    const double t_fwd0 = prof ? get_current_time() : 0.0;
    const int ret = d->forward_dispatch(name.c_str(), bottom_blobs, top_blobs, opt);
    if (prof)
    {
        d->prof_forward.count++;
        d->prof_forward.ms += get_current_time() - t_fwd0;
    }
    return ret;
}

} // namespace ncnn

#endif // NCNN_ANE
