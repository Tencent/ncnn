#ifndef ANE_NATIVE_H
#define ANE_NATIVE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct ane_session ane_session;
typedef enum {
    ANE_OK,
    ANE_ARGUMENT,
    ANE_UNAVAILABLE,
    ANE_ABI,
    ANE_STAGE,
    ANE_COMPILE,
    ANE_LOAD,
    ANE_LAYOUT,
    ANE_IO,
    ANE_EVALUATE,
    ANE_STATE,
    ANE_INTERNAL
} ane_status;
typedef struct {
    char message[512];
} ane_error;
typedef struct {
    unsigned cores;
} ane_device;
typedef struct {
    const char *name;
    const void *data;
    size_t bytes;
} ane_weight;
typedef struct {
    const char *mil;
    size_t bytes;
    const ane_weight *weights;
    size_t weight_count;
} ane_program;
typedef enum { ANE_INPUT, ANE_OUTPUT } ane_direction;
typedef enum { ANE_FP16, ANE_FP32 } ane_dtype;
typedef struct {
    char name[128];
    ane_dtype dtype;
    size_t channels, height, width, elements;
    size_t row_bytes, plane_bytes, batch_bytes;
} ane_tensor;
typedef struct {
    uint64_t compile_ns, load_ns;
} ane_setup_times;

/* All error pointers are optional. Inputs: trusted local MIL, batch=depth=1.
   MIL must be UTF-8 text; pass the byte count excluding any NUL terminator.
   Weights must be canonical MILBlob v2 files (BlobDataType 1..17: float, integer, and packed
   sub-byte types; the framework determines device support). Weight names are ASCII basenames,
   referenced as @model_path/weights/<name>.
   Serialize calls on a session. Only one open of an identical model may be active. */
ane_status ane_probe(ane_device *, ane_error *);
/* Static framework-reported inventory; neither count describes active cores.
   Unlike ane_probe, this does not require the model-execution selectors. */
typedef struct {
    unsigned engines, cores;
    char architecture[64];
} ane_topology;
ane_status ane_probe_topology(ane_topology *, ane_error *);
/* Offline text/weight envelope validation, also performed by open. No framework load,
   file staging, compilation, or semantic validation of MIL or its blob references. */
ane_status ane_preflight(const ane_program *, ane_error *);
/* Compile and load synchronously. Program and weight buffers need only survive this call.
   On failure *out is NULL; timings may be NULL. Close every successful open once. */
ane_status ane_open(const ane_program *program, ane_session **out, ane_setup_times *times,
                    ane_error *error);
/* Row-major C[M,N] = op(lhs)[M,K] * op(rhs)[K,N]. Both FP16 operands
   are ordinary, independently writable inputs, named lhs and rhs. Transpose
   flags describe the supplied storage and must be 0 or 1. */
typedef struct {
    size_t m, n, k;
    int transpose_lhs, transpose_rhs;
} ane_matmul;
ane_status ane_open_matmul(const ane_matmul *, ane_session **, ane_setup_times *, ane_error *);
/* Same operands and result as ane_open_matmul. Partition the M output rows in the submitted
   graph into blocks of rows_per_block (1..M, at most 32 blocks); the last may be shorter.
   One session and one evaluate call. Does not select physical ANE tile sizes. */
ane_status ane_open_matmul_by_rows(const ane_matmul *, size_t rows_per_block, ane_session **,
                                   ane_setup_times *, ane_error *);
/* Same operands and result as ane_open_matmul. Partition the N output columns in the submitted
   graph into blocks of widths_per_block (1..N, at most 32 blocks); the last may be shorter.
   Lets M*N*K exceed the single-op 2^28 multiply-accumulate ceiling as long as every emitted
   sub-matmul stays under it. One session and one evaluate call. */
ane_status ane_open_matmul_by_width(const ane_matmul *, size_t widths_per_block, ane_session **,
                                    ane_setup_times *, ane_error *);

/* Experimental. Request 4..31 fractional bits in the ANE fixed-point accumulator.
   Higher values retain smaller products but reduce headroom for intermediate sums.
   Operands and outputs remain FP16. Support for the private MIL attribute ANEBinaryPoint
   depends on the device and OS. The ordinary calls omit the attribute. */
enum { ANE_BINARY_POINT_MIN = 4, ANE_BINARY_POINT_MAX = 31 };
ane_status ane_open_matmul_with_binary_point(const ane_matmul *, int fractional_bits,
                                            ane_session **, ane_setup_times *, ane_error *);
ane_status ane_open_matmul_by_rows_with_binary_point(const ane_matmul *, size_t rows_per_block,
                                                    int fractional_bits, ane_session **,
                                                    ane_setup_times *, ane_error *);
ane_status ane_open_matmul_by_width_with_binary_point(const ane_matmul *, size_t widths_per_block,
                                                     int fractional_bits, ane_session **,
                                                     ane_setup_times *, ane_error *);

/* Build one FP16 procedure without writing MIL. Shapes and buffers are in dense C,H,W
   order (unit batch). Values are borrowed handles: use only with their live graph.
   Serialize calls on each graph. Failed edits leave it usable and clear the value output. */
typedef struct ane_graph ane_graph;
typedef struct {
    size_t channels, height, width;
} ane_shape;
typedef struct {
    const ane_graph *owner;
    size_t index;
} ane_value;
ane_status ane_graph_create(ane_graph **out, ane_error *);
void ane_graph_destroy(ane_graph *); /* NULL is allowed. */
/* Experimental, program-wide. Call before the graph is sealed. The last successful
   setting wins. Values outside ANE_BINARY_POINT_MIN..ANE_BINARY_POINT_MAX return
   ANE_ARGUMENT and leave the graph unchanged. Omit to use the compiler default. */
ane_status ane_graph_set_binary_point(ane_graph *, int fractional_bits, ane_error *);
ane_status ane_graph_input(ane_graph *, const char *name, ane_shape, ane_value *out, ane_error *);
/* Constants are copied immediately, rounded to binary16 from float or copied bit-for-bit. */
ane_status ane_graph_constant(ane_graph *, ane_shape, const float *, size_t elements,
                              ane_value *out, ane_error *);
ane_status ane_graph_constant_f16(ane_graph *, ane_shape, const uint16_t *, size_t elements,
                                  ane_value *out, ane_error *);
/* Matmul uses single-channel matrices. Transpose flags (0 or 1) describe stored operands.
   Add and mul broadcast independently on each axis: extents must match or one must be 1. */
ane_status ane_graph_matmul(ane_graph *, ane_value lhs, ane_value rhs, int transpose_lhs,
                            int transpose_rhs, ane_value *out, ane_error *);
/* Split the effective lhs rows in the submitted graph; same limits as ane_open_matmul_by_rows. */
ane_status ane_graph_matmul_by_rows(ane_graph *, ane_value lhs, ane_value rhs,
                                    size_t rows_per_block, int transpose_lhs, int transpose_rhs,
                                    ane_value *out, ane_error *);
/* Split the effective rhs columns in the submitted graph; limits mirror the row variant and
   the submitted result may exceed the single-op 2^28 multiply-accumulate ceiling. */
ane_status ane_graph_matmul_by_width(ane_graph *, ane_value lhs, ane_value rhs,
                                     size_t widths_per_block, int transpose_lhs, int transpose_rhs,
                                     ane_value *out, ane_error *);
ane_status ane_graph_add(ane_graph *, ane_value, ane_value, ane_value *out, ane_error *);
ane_status ane_graph_mul(ane_graph *, ane_value, ane_value, ane_value *out, ane_error *);
ane_status ane_graph_relu(ane_graph *, ane_value, ane_value *out, ane_error *);
/* Unary activations preserve the input shape. GELU uses the exact erf definition. */
ane_status ane_graph_tanh(ane_graph *, ane_value, ane_value *out, ane_error *);
ane_status ane_graph_gelu(ane_graph *, ane_value, ane_value *out, ane_error *);
ane_status ane_graph_sigmoid(ane_graph *, ane_value, ane_value *out, ane_error *);
/* Axes are 0 for channels, 1 for height and 2 for width. Softmax preserves the shape. */
ane_status ane_graph_softmax(ane_graph *, ane_value, int axis, ane_value *out, ane_error *);
/* Each output axis names the input axis it reads; the three values must be a permutation
   of 0, 1 and 2. The unit batch axis is not exposed or reordered. */
ane_status ane_graph_transpose(ane_graph *, ane_value, int channel_axis, int height_axis,
                               int width_axis, ane_value *out, ane_error *);
/* Reduction flags are 0 or 1, with at least one set. Reduced axes keep extent 1 because
   graph tensors always have channel, height and width axes. */
ane_status ane_graph_reduce_mean(ane_graph *, ane_value, int reduce_channels, int reduce_height,
                                 int reduce_width, ane_value *out, ane_error *);
ane_status ane_graph_shape(const ane_graph *, ane_value, ane_shape *out, ane_error *);
/* Export a computed value by name. I/O names are unique ASCII identifiers starting with a
   letter, up to 63 characters; the ane_ prefix is reserved. Look up compiled slots by name. */
ane_status ane_graph_output(ane_graph *, const char *name, ane_value, ane_error *);
/* Offline. Requires an input, an output, and a path from every value to an output. Success
   seals the graph: further edits return ANE_STATE. Repeated builds return the same program.
   Program buffers are borrowed until graph destruction. A failed build clears *out. */
ane_status ane_graph_build(ane_graph *, ane_program *out, ane_error *);
/* Build, open and check the compiled I/O names and shapes. Session outlives the graph. */
ane_status ane_graph_open(ane_graph *, ane_session **out, ane_setup_times *, ane_error *);
/* Procedures share one loaded model but own separate inputs, outputs and result state.
   Enumerated in increasing framework ID. ID 0 is initially selected. Indices in
   this API are enumeration positions; do not treat the private ID as an index. */
typedef struct {
    char name[128];
    size_t id;
} ane_procedure;
size_t ane_procedure_count(const ane_session *);
/* Borrowed until close. NULL for an invalid index. */
const ane_procedure *ane_procedure_info(const ane_session *, size_t index);
/* Name lookups are exact and case-sensitive. On failure an output index is set to SIZE_MAX.
   A missing name returns ANE_ARGUMENT. Procedure indices are session-wide. */
ane_status ane_find_procedure(const ane_session *session, const char *name, size_t *index,
                              ane_error *error);
ane_status ane_select_procedure(ane_session *, size_t index, ane_error *);
size_t ane_count(const ane_session *, ane_direction);
/* Borrowed descriptor, valid until close. Index is request slot, not MIL text order. */
const ane_tensor *ane_info(const ane_session *, ane_direction, size_t index);
/* Resolve a name within one direction of the selected procedure. Same failure contract
   as ane_find_procedure; ANE_LAYOUT if the compiled name is ambiguous. */
ane_status ane_find_tensor(const ane_session *session, ane_direction direction, const char *name,
                           size_t *index, ane_error *error);
/* Arrays contain dense, host-order FP32 values in C,H,W order. All inputs must
   be written before the first eval. A write invalidates reads until next eval. */
ane_status ane_write(ane_session *, size_t index, const float *, size_t elements, ane_error *);
ane_status ane_evaluate(ane_session *, ane_error *);
/* Inspect the selected procedure's persistent ordinary request (not a previous
   temporary linked request). Read-only snapshot; presence does not prove freshness
   or a usable duration. Optional selectors are checked only when called. */
typedef struct {
    uint32_t model_mask;
    int has_stats_object;
} ane_request_diagnostics;
ane_status ane_inspect_request(const ane_session *, ane_request_diagnostics *, ane_error *);
/* Replace selected inputs for one synchronous evaluation with ready outputs from
   other procedures or sessions. Layout (including pitches) must match exactly.
   A link never overwrites the destination's ordinary input. Source sessions must
   stay live and all participating sessions must be serialized until return. */
typedef struct {
    size_t input;
    const ane_session *source;
    size_t source_procedure, output;
} ane_link;
ane_status ane_evaluate_linked(ane_session *, const ane_link *, size_t count, ane_error *);
ane_status ane_read(ane_session *, size_t index, float *, size_t elements, ane_error *);
/* Dense IEEE binary16 words for FP16 surfaces only. No host float conversion. */
ane_status ane_write_f16(ane_session *, size_t index, const uint16_t *, size_t elements,
                         ane_error *);
ane_status ane_read_f16(ane_session *, size_t index, uint16_t *, size_t elements, ane_error *);
/* Consumes the session even if unloading fails. NULL is allowed. */
ane_status ane_close(ane_session *, ane_error *);
#ifdef __cplusplus
}
#endif
#endif
