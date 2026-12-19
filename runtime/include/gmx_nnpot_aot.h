#ifndef GMX_NNPOT_AOT_H_
#define GMX_NNPOT_AOT_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Versioned C ABI for the GMX-JAX native AOT runtime.
 *
 * Design invariants (see docs/GMX-NNPot-JAX_Construction_Plan.md):
 *  - Zero dependency on GROMACS headers, Python, or PyTorch.
 *  - Every argument struct starts with `struct_size` for ABI evolution.
 *  - Physical units at the ABI boundary:
 *      positions / box : nm (row vectors, [N, 3] and [3, 3])
 *      energy          : kJ/mol
 *      forces          : kJ/mol/nm ([N, 3])
 *      strain_deriv    : kJ/mol ([3, 3], converted to GMX virial by adapter)
 *      edge direction  : i receives from j, d_ij = x_j - x_i + image_ij @ box
 */

#define GMX_NNPOT_AOT_ABI_MAJOR 0u
#define GMX_NNPOT_AOT_ABI_MINOR 1u

typedef struct gmx_nnpot_aot_handle gmx_nnpot_aot_handle_t;
typedef struct gmx_nnpot_aot_binding gmx_nnpot_aot_binding_t;

typedef enum gmx_nnpot_aot_status {
    GMX_NNPOT_AOT_OK = 0,
    GMX_NNPOT_AOT_ERR_INVALID_ARGUMENT = 1,
    GMX_NNPOT_AOT_ERR_ABI_MISMATCH = 2,
    GMX_NNPOT_AOT_ERR_UNSUPPORTED_TARGET = 3,
    GMX_NNPOT_AOT_ERR_PACKAGE_CORRUPT = 4,
    GMX_NNPOT_AOT_ERR_PLUGIN_LOAD = 5,
    GMX_NNPOT_AOT_ERR_DEVICE_MISMATCH = 6,
    GMX_NNPOT_AOT_ERR_CAPACITY_EXCEEDED = 7,
    GMX_NNPOT_AOT_ERR_EXECUTION_FAILED = 8,
    GMX_NNPOT_AOT_ERR_NOT_IMPLEMENTED = 9
} gmx_nnpot_aot_status_t;

typedef enum gmx_nnpot_aot_dtype {
    GMX_NNPOT_AOT_DTYPE_F32 = 1,
    GMX_NNPOT_AOT_DTYPE_F64 = 2,
    GMX_NNPOT_AOT_DTYPE_I32 = 3,
    GMX_NNPOT_AOT_DTYPE_I64 = 4,
    GMX_NNPOT_AOT_DTYPE_U8 = 5
} gmx_nnpot_aot_dtype_t;

typedef enum gmx_nnpot_aot_memory_space {
    GMX_NNPOT_AOT_MEM_HOST = 0,
    GMX_NNPOT_AOT_MEM_CUDA_DEVICE = 1
} gmx_nnpot_aot_memory_space_t;

typedef enum gmx_nnpot_aot_ownership {
    /* Caller owns the buffer; runtime must NOT donate or free it. */
    GMX_NNPOT_AOT_OWNERSHIP_BORROWED_READONLY = 0,
    /* Caller owns the buffer; runtime may write into it on the bound stream. */
    GMX_NNPOT_AOT_OWNERSHIP_BORROWED_MUTABLE = 1
} gmx_nnpot_aot_ownership_t;

typedef enum gmx_nnpot_aot_output_mask {
    GMX_NNPOT_AOT_OUT_ENERGY = 1u << 0,
    GMX_NNPOT_AOT_OUT_FORCES = 1u << 1,
    GMX_NNPOT_AOT_OUT_STRAIN_DERIV = 1u << 2
} gmx_nnpot_aot_output_mask_t;

typedef struct gmx_nnpot_aot_tensor_desc {
    size_t struct_size;
    void* data;
    gmx_nnpot_aot_dtype_t dtype;
    gmx_nnpot_aot_memory_space_t memory_space;
    gmx_nnpot_aot_ownership_t ownership;
    uint32_t rank;
    int64_t dims[4];
    int64_t byte_strides[4];
} gmx_nnpot_aot_tensor_desc_t;

typedef struct gmx_nnpot_aot_load_args {
    size_t struct_size;
    uint32_t abi_major;
    uint32_t abi_minor;
    const char* pjrt_plugin_path;   /* Absolute path to PJRT plugin .so */
    const void* package_bytes;      /* Embedded AOT package bytes from TPR */
    size_t package_size;
    int32_t device_ordinal;         /* P0: -1 CPU, 0 single visible CUDA device */
    uint32_t strict_no_recompile;   /* Non-zero: forbid runtime compilation */
    gmx_nnpot_aot_handle_t** out_handle;
} gmx_nnpot_aot_load_args_t;

typedef struct gmx_nnpot_aot_bind_args {
    size_t struct_size;
    gmx_nnpot_aot_handle_t* handle;
    uint32_t num_atoms;
    uint32_t edge_capacity;
    uint32_t requested_outputs;     /* Bitmask of gmx_nnpot_aot_output_mask_t */
    void* cuda_stream;              /* Opaque cudaStream_t (nullable for host ref) */
    gmx_nnpot_aot_binding_t** out_binding;
} gmx_nnpot_aot_bind_args_t;

typedef struct gmx_nnpot_aot_enqueue_args {
    size_t struct_size;
    gmx_nnpot_aot_binding_t* binding;
    uint64_t step_id;

    /* Inputs */
    gmx_nnpot_aot_tensor_desc_t positions;    /* [N, 3] f32/f64, nm */
    gmx_nnpot_aot_tensor_desc_t box;          /* [3, 3] f32/f64, nm */
    gmx_nnpot_aot_tensor_desc_t src_indices;  /* [C] i32 */
    gmx_nnpot_aot_tensor_desc_t dst_indices;  /* [C] i32 */
    gmx_nnpot_aot_tensor_desc_t edge_shifts;  /* [C, 3] i32 */
    gmx_nnpot_aot_tensor_desc_t edge_mask;    /* [C] u8/f32 */

    /* Outputs */
    gmx_nnpot_aot_tensor_desc_t out_energy;       /* [1] */
    gmx_nnpot_aot_tensor_desc_t out_forces;       /* [N, 3] */
    gmx_nnpot_aot_tensor_desc_t out_strain_deriv; /* [3, 3], optional */

    /* Opaque synchronization handles (e.g. cudaEvent_t) */
    void* wait_event;
    void* signal_event;
} gmx_nnpot_aot_enqueue_args_t;

/* P0 synchronous reference: serial calls per model, host F64 and U8 mask,
 * contiguous byte strides (or all zero), EF or EFS matching the package.
 * Inputs/outputs must be distinct. Bind once, enqueue repeatedly. No JIT.
 * CUDA streams, device pointers and events are not accepted by this path. */
gmx_nnpot_aot_status_t gmx_nnpot_aot_load(const gmx_nnpot_aot_load_args_t* args);

gmx_nnpot_aot_status_t gmx_nnpot_aot_bind(const gmx_nnpot_aot_bind_args_t* args);

gmx_nnpot_aot_status_t gmx_nnpot_aot_enqueue(const gmx_nnpot_aot_enqueue_args_t* args);

void gmx_nnpot_aot_release_binding(gmx_nnpot_aot_binding_t* binding);

void gmx_nnpot_aot_release(gmx_nnpot_aot_handle_t* handle);

const char* gmx_nnpot_aot_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* GMX_NNPOT_AOT_H_ */
