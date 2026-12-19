#ifndef GMX_JAX_NNPOT_H
#define GMX_JAX_NNPOT_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define NNPOT_ABI 1u
typedef struct nnpot_handle nnpot_handle;
typedef enum { NNPOT_OK=0, NNPOT_INVALID=1, NNPOT_RUNTIME=2 } nnpot_status;
typedef struct {
    size_t size;
    uint32_t abi;
    const char *plugin;       /* Absolute trusted PJRT library path, one per process */
    const char *target;       /* cpu or cuda, exactly one visible device */
    const void *package;      /* Trusted package bytes, needed only during load */
    size_t bytes;
} nnpot_config;

typedef struct {
    size_t size;
    uint32_t abi, atoms, capacity, edges;
    const double *x, *box;    /* [atoms,3], [3,3] nm, contiguous row-major */
    const int32_t *src, *dst, *image; /* edges entries, image [edges,3] */
} nnpot_frame;

typedef struct {
    size_t size;
    uint32_t abi;
    double *energy, *forces, *strain; /* scalar, 3*N, optional 9 doubles */
    size_t force_count, strain_count; /* number of doubles, not bytes */
} nnpot_output;

/* Synchronous host reference. One caller per handle. Bind copies the frame.
 * One enqueue per successful bind. A failed bind invalidates the previous frame.
 * The caller owns all output memory. Units kJ/mol, kJ/mol/nm, kJ/mol.
 * Supply distinct writable buffers. Call release even after execution errors. */
nnpot_status nnpot_load(const nnpot_config*, nnpot_handle**);
nnpot_status nnpot_bind(nnpot_handle*, const nnpot_frame*);
nnpot_status nnpot_enqueue(nnpot_handle*, const nnpot_output*);
void nnpot_release(nnpot_handle*);
const char* nnpot_error(void); /* current thread, valid until next operation */
#ifdef __cplusplus
}
#endif
#endif
