#ifndef VSTAB_H
#define VSTAB_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct vstab_stream vstab_stream;
enum { VSTAB_GRAY8, VSTAB_BGR24, VSTAB_BGRA32, VSTAB_RGBA32, VSTAB_NV12 };

/* One caller per stream. Fixed geometry, 66..8192, even for NV12.
 * Default RobustLinear, ten frames of delay and 32 pixels cropped per edge.
 * Returns NULL on error. */
vstab_stream *vstab_create(int width, int height, int format);
void vstab_destroy(vstab_stream *stream);

/* Submit one tightly packed frame (Y then UV for NV12), or NULL,0 to
 * drain at EOF. Create a new stream after draining. Input is copied.
 * Returns -1 on error (discard stream), 0 if no output, 1 for an image
 * without valid motion, 2 for an image with valid motion. On 1 or 2,
 * *output borrows a packed (width-64) x (height-64) frame until the next
 * call. motion receives measurement then correction, each A,B,TX,TY. */
int vstab_step(vstab_stream *stream, const uint8_t *input, size_t bytes,
               const uint8_t **output, double motion[8]);
#ifdef __cplusplus
}
#endif
#endif
