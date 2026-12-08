/* The C interface of the CUDA library. It is C because the host programs (GCC 14.1) and the
   library (nvcc 11.0 with devtoolset-8 GCC 8.3, whose libstdc++ keeps the old string ABI)
   cannot pass each other standard library types or exceptions. The library is C++17 inside;
   descartes_orbit_ball/cuda_device.hpp gives the host its types back. Layouts are those of
   section A1: a record is 4W + 3 words, a quadruple with its excluded label 4W + 1, a
   coordinate W. */
#ifndef DESCARTES_DEVICE_DEVICE_H
#define DESCARTES_DEVICE_DEVICE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* code 0 is success; otherwise message says what failed. */
typedef struct descartes_status
{
    int code;
    char message[256];
} descartes_status;

/* The parameters of one kernel launch (steps 11 and 17 of sections M7 and M8): l, a_l, h_l,
   u = o_{l,r} and v = o_{l+1,r} (both 0 in the GPU program), and the candidate numbers
   first_candidate .. first_candidate + candidates - 1. */
typedef struct descartes_layer_step
{
    uint64_t layer;
    uint64_t layer_start;
    uint64_t fanout;
    uint64_t parent_offset;
    uint64_t child_offset;
    uint64_t first_candidate;
    uint64_t candidates;
} descartes_layer_step;

/* l_* and E (lemma M11); present = 0 when l_* is infinity or at least d. */
typedef struct descartes_special
{
    uint64_t present;
    uint64_t layer;
    uint64_t count;
    uint64_t numbers[2];
} descartes_special;

typedef struct descartes_device_information
{
    char name[256];
    char pci_bus[32];
    int ordinal;
    int major;
    int minor;
    uint64_t total_memory;
    int driver_version;
    int runtime_version;
} descartes_device_information;

/* A device's load now: the percentage of time a kernel ran over NVML's last sample period, and
   the device memory in use. */
typedef struct descartes_device_load
{
    double busy_percent;
    double memory_mib;
} descartes_device_load;

/* What a layer holds: full records (section M7), or quadruples with excluded labels with the
   replaced coordinates of the newest layer (section A3.3). */
enum descartes_layer_kind
{
    DESCARTES_RECORDS = 0,
    DESCARTES_COORDINATES = 1
};

/* A device for a run: its stream and memory pools of device and of pinned host memory, so that
   repeated builds reuse their memory. */
typedef struct descartes_context descartes_context;

/* Microbenchmark rates for the conditional execution model of parallel_analysis section 1.
   Empirical rates do not turn that model into a hardware worst-case guarantee. */
typedef struct descartes_calibration
{
    double steps_per_second;
    double chain_steps_per_second;
    double memory_bytes_per_second;
    double launch_seconds;
    double transfer_latency_seconds;
    double transfer_bytes_per_second;
    uint64_t subgroup_size;
} descartes_calibration;

/* Two device layers drawn from a context, which must outlive them.
   For layer operations and destruction, the context's device must be current
   on the calling thread. Layer and pool operations must not overlap. */
typedef struct descartes_layers descartes_layers;

descartes_status descartes_context_create(int ordinal, descartes_context** context);
void descartes_context_destroy(descartes_context* context);
descartes_status descartes_describe(const descartes_context* context, descartes_device_information* information);
/* The device's load from NVML; fails when NVML is not available. Safe while kernels run. */
descartes_status descartes_measure_load(const descartes_context* context, descartes_device_load* load);
descartes_status descartes_calibrate_device(descartes_context* context, uint64_t samples, descartes_calibration* rates);

/* Pinned host memory from the context's pool, which device transfers reach without staging. */
descartes_status descartes_pinned_allocate(descartes_context* context, uint64_t bytes, uint64_t alignment, void** memory);
void descartes_pinned_free(descartes_context* context, void* memory, uint64_t bytes, uint64_t alignment);

descartes_status descartes_layers_create(descartes_context* context, int words, enum descartes_layer_kind kind,
    uint64_t capacity, const descartes_special* special, descartes_layers** layers);
void descartes_layers_destroy(descartes_layers* layers);
/* Copies `count` host entries of the layers' kind and width into the device layer `layer`
   (F_l or G_l); the bytes are only copied. */
descartes_status descartes_load(descartes_layers* layers, uint64_t layer, const void* entries, uint64_t count);
/* Expands layer step->layer into layer step->layer + 1 (steps 12-16) and waits for it.
   With zero candidates, advances the layer without a kernel launch. */
descartes_status descartes_expand(descartes_layers* layers, const descartes_layer_step* step);
/* Copies `count` entries of layer `layer` to the host: its records, or its coordinates delta,
   which the device keeps for the newest layer only. */
descartes_status descartes_store(descartes_layers* layers, uint64_t layer, void* entries, uint64_t count);

#ifdef __cplusplus
}
#endif

#endif /* DESCARTES_DEVICE_DEVICE_H */
