// Test-only process observations. No runtime code calls these functions.
#include "moonbit.h"
#include <stdint.h>
#include <stdio.h>

#ifdef _WIN32
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <psapi.h>
#else
#include <dirent.h>
#include <sys/resource.h>
#endif

MOONBIT_FFI_EXPORT int32_t probe_handles(void) {
#ifdef _WIN32
  DWORD count;
  return GetProcessHandleCount(GetCurrentProcess(), &count) ? (int32_t)count : -1;
#else
  DIR *dir = opendir("/dev/fd");
  if (!dir) return -1;
  int count = -1; // Exclude this directory descriptor.
  struct dirent *entry;
  while ((entry = readdir(dir))) {
    if (entry->d_name[0] != '.') ++count;
  }
  closedir(dir);
  return count;
#endif
}

MOONBIT_FFI_EXPORT uint64_t probe_peak_bytes(void) {
#ifdef _WIN32
  PROCESS_MEMORY_COUNTERS info;
  if (!K32GetProcessMemoryInfo(GetCurrentProcess(), &info, sizeof info)) return 0;
  return info.PeakWorkingSetSize;
#else
  struct rusage usage;
  if (getrusage(RUSAGE_SELF, &usage)) return 0;
#ifdef __APPLE__
  return usage.ru_maxrss;
#else
  return (uint64_t)usage.ru_maxrss * 1024;
#endif
#endif
}

MOONBIT_FFI_EXPORT int32_t probe_wait(void) {
  puts("snapshot-open");
  fflush(stdout);
  return getchar();
}

// Only the explicit --stream test mode writes raw data. Frame each tensor
// separately so an incorrect length cannot silently shift adjacent tensors.
MOONBIT_FFI_EXPORT int32_t probe_stream(const uint8_t *data, int32_t length) {
#ifdef _WIN32
  if (_setmode(_fileno(stdout), _O_BINARY) == -1) return 0;
#endif
  uint32_t n = (uint32_t)length;
  uint8_t size[4] = {(uint8_t)n, (uint8_t)(n >> 8), (uint8_t)(n >> 16), (uint8_t)(n >> 24)};
  return fwrite(size, 1, 4, stdout) == 4 &&
         fwrite(data, 1, n, stdout) == n && fflush(stdout) == 0;
}
