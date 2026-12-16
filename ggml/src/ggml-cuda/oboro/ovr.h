#ifndef OBORO_VRAM_H
#define OBORO_VRAM_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* All status functions return 0 on success. Error messages are thread local.
   API uses CUDA ordinals of the calling process, not nvidia-smi indices.
   Serialize all calls on a bridge AND its buffers as a single group, or
   create one bridge per submitting thread. */
typedef struct ovr_bridge ovr_bridge;
typedef struct ovr_buffer ovr_buffer;
enum ovr_route { OVR_AUTO = 0, OVR_PIPELINE = 1, OVR_RUNTIME = 2 };
const char *ovr_error(void);
const char *ovr_version(void);
/* chunk=0 and slots=0 select defaults. OVR_RUNTIME calls cudaMemcpyPeerAsync,
   whose implementation may itself stage through the host. */
int ovr_create(ovr_bridge **out, int dev_a, int dev_b, size_t chunk, unsigned slots, int route);
/* Destroy refuses a bridge with live buffers (returns -1, handle still valid).
   Otherwise destroy and free consume their respective handles even on a
   CUDA cleanup error. Never retry cleanup on a consumed handle. */
int ovr_destroy(ovr_bridge *bridge);
int ovr_sync(ovr_bridge *bridge);
int ovr_peer(ovr_bridge *bridge, int from, int to, int *can_access);
size_t ovr_pinned_bytes(ovr_bridge *bridge);
/* Raw device pointers must describe live, disjoint, contiguous allocations.
   ovr_copy needs data ready on entry. Returns after completion. For ovr_submit,
   streams are cudaStream_t cast to void* (NULL = default), producer on src
   device, consumer on dst. Producer must cover the last write, consumer all
   prior access to the destination range. Both are waited on. Lifetime must extend
   until ovr_sync or the consumer finishes. Do not overwrite src until then. */
int ovr_copy(ovr_bridge *bridge, void *dst, const void *src, size_t bytes);
int ovr_submit(ovr_bridge *bridge, void *dst, const void *src, size_t bytes, void *producer,
               void *consumer);
/* A logical buffer spans at most two physical allocations. First a_bytes on
   dev_a, remainder on dev_b. SIZE_MAX selects automatic placement, preferring
   dev_a. reserve is minimum free space to leave on EACH used device (bytes).
   No CPU fallback. Free buffers before destroying the bridge. */
int ovr_alloc(ovr_bridge *bridge, ovr_buffer **out, size_t bytes, size_t a_bytes, size_t reserve);
int ovr_free(ovr_buffer *buffer);
size_t ovr_size(const ovr_buffer *buffer);
int ovr_shard(ovr_buffer *buffer, unsigned index, int *device, void **ptr, size_t *offset,
              size_t *bytes);
/* Blocking, bounds-checked ranges, crossing the boundary if needed.
   read/write use host pointers. gather/scatter use local GPU scratch space. */
int ovr_read(ovr_buffer *buffer, size_t offset, void *host, size_t bytes);
int ovr_write(ovr_buffer *buffer, size_t offset, const void *host, size_t bytes);
int ovr_gather(ovr_buffer *buffer, size_t offset, void *gpu, size_t bytes);
int ovr_scatter(ovr_buffer *buffer, size_t offset, const void *gpu, size_t bytes);
#ifdef __cplusplus
}
#endif
#endif
