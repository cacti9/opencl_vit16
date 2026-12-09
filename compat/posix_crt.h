#ifndef VIT_POSIX_CRT_H
#define VIT_POSIX_CRT_H

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

// Compatibility for the few MSVC CRT names used by the original course sources.
typedef int errno_t;

#ifndef CLK_TCK
#define CLK_TCK CLOCKS_PER_SEC
#endif

static inline errno_t fopen_s(FILE **file, const char *path, const char *mode) {
  *file = fopen(path, mode);
  return *file ? 0 : errno;
}

static inline errno_t strncpy_s(char *dst, size_t size, const char *src, size_t count) {
  if (!dst || !size) return EINVAL;
  if (!src) { dst[0] = '\0'; return EINVAL; }
  size_t n = 0;
  while (n < count && src[n]) ++n;
  if (n >= size) { dst[0] = '\0'; return ERANGE; }
  memcpy(dst, src, n);
  dst[n] = '\0';
  return 0;
}

#endif
