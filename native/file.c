#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#endif
#include "moonbit.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { ST_OK, ST_MISSING, ST_NOT_REGULAR, ST_IO, ST_CHANGED, ST_SHORT };

#ifdef _WIN32
#include <windows.h>

typedef HANDLE LocalFile;
#define close_file CloseHandle

static int open_file(const char *path, LocalFile *file) {
  int length = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
  if (!length) return ST_IO;
  wchar_t *wide = malloc((size_t)length * sizeof(*wide));
  if (!wide) return ST_IO;
  if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide, length)) {
    free(wide);
    return ST_IO;
  }
  *file = CreateFileW(wide, GENERIC_READ,
      FILE_SHARE_READ, NULL, OPEN_EXISTING,
      FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS, NULL);
  DWORD error = GetLastError();
  free(wide);
  if (*file == INVALID_HANDLE_VALUE) {
    if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND) return ST_MISSING;
    return ST_IO;
  }
  if (GetFileType(*file) != FILE_TYPE_DISK) {
    close_file(*file);
    return ST_NOT_REGULAR;
  }
  return ST_OK;
}

static int snapshot_file(LocalFile file, uint64_t *snapshot) {
  BY_HANDLE_FILE_INFORMATION info;
  FILE_BASIC_INFO basic;
  if (!GetFileInformationByHandle(file, &info)) return ST_IO;
  if (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))
    return ST_NOT_REGULAR;
  if (!GetFileInformationByHandleEx(file, FileBasicInfo, &basic, sizeof basic))
    return ST_IO;
  snapshot[0] = ((uint64_t)info.nFileSizeHigh << 32) | info.nFileSizeLow;
  snapshot[1] = info.dwVolumeSerialNumber;
  snapshot[2] = ((uint64_t)info.nFileIndexHigh << 32) | info.nFileIndexLow;
  snapshot[3] = (uint64_t)basic.LastWriteTime.QuadPart;
  snapshot[4] = (uint64_t)basic.ChangeTime.QuadPart;
  snapshot[5] = (uint64_t)basic.CreationTime.QuadPart;
  snapshot[6] = 0;
  return ST_OK;
}

static int read_at(LocalFile file, uint64_t offset, uint8_t *dest, int length) {
  LARGE_INTEGER position;
  position.QuadPart = (LONGLONG)offset;
  if (!SetFilePointerEx(file, position, NULL, FILE_BEGIN)) return -1;
  DWORD count = 0;
  if (!ReadFile(file, dest, (DWORD)length, &count, NULL)) {
    if (GetLastError() != ERROR_HANDLE_EOF) return -1;
  }
  return (int)count;
}

#else
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#include <poll.h>
#include <stdio.h>
#include <sys/inotify.h>
#endif

typedef int LocalFile;
#define close_file close

static int open_file(const char *path, LocalFile *file) {
  // NOFOLLOW rejects symlinks and NONBLOCK prevents a FIFO from blocking open.
  *file = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  if (*file >= 0) return ST_OK;
  if (errno == ENOENT || errno == ENOTDIR) return ST_MISSING;
  if (errno == ELOOP) return ST_NOT_REGULAR;
  return ST_IO;
}

static int snapshot_file(LocalFile file, uint64_t *snapshot) {
  struct stat info;
  if (fstat(file, &info) < 0) return ST_IO;
  if (!S_ISREG(info.st_mode)) return ST_NOT_REGULAR;
  snapshot[0] = (uint64_t)info.st_size;
  snapshot[1] = (uint64_t)info.st_dev;
  snapshot[2] = (uint64_t)info.st_ino;
#ifdef __APPLE__
  snapshot[3] = (uint64_t)info.st_mtimespec.tv_sec;
  snapshot[4] = (uint64_t)info.st_mtimespec.tv_nsec;
  snapshot[5] = (uint64_t)info.st_ctimespec.tv_sec;
  snapshot[6] = (uint64_t)info.st_ctimespec.tv_nsec;
#else
  snapshot[3] = (uint64_t)info.st_mtim.tv_sec;
  snapshot[4] = (uint64_t)info.st_mtim.tv_nsec;
  snapshot[5] = (uint64_t)info.st_ctim.tv_sec;
  snapshot[6] = (uint64_t)info.st_ctim.tv_nsec;
#endif
  return ST_OK;
}

static int read_at(LocalFile file, uint64_t offset, uint8_t *dest, int length) {
  ssize_t count;
  do {
    count = pread(file, dest, (size_t)length, (off_t)offset);
  } while (count < 0 && errno == EINTR);
  return (int)count;
}
#endif

struct FileSnapshot {
  LocalFile file;
  uint64_t expected[7];
  int opened;
#ifdef _WIN32
  SRWLOCK lock;
#elif defined(__linux__)
  int events;
#endif
};

static void release_file(void *payload) {
  struct FileSnapshot *source = payload;
#ifdef __linux__
  if (source->events >= 0) close(source->events);
#endif
  if (source->opened) close_file(source->file);
}

#ifdef __linux__
// Two writes in one filesystem timestamp tick can have identical stat data.
// Watch the open inode, not a second resolution of the untrusted pathname.
static int watch_file(struct FileSnapshot *source) {
  char path[64];
  int n = snprintf(path, sizeof path, "/proc/self/fd/%d", source->file);
  if (n < 0 || (size_t)n >= sizeof path) return ST_IO;
  source->events = inotify_init1(IN_CLOEXEC | IN_NONBLOCK);
  if (source->events < 0) return ST_IO;
  if (inotify_add_watch(source->events, path,
      IN_MODIFY | IN_ATTRIB | IN_MOVE_SELF | IN_DELETE_SELF | IN_ONESHOT) < 0)
    return ST_IO;
  return ST_OK;
}
#endif

MOONBIT_FFI_EXPORT
void *st_file_open(const uint8_t *path, int32_t *status, uint64_t *size) {
  struct FileSnapshot *source =
      moonbit_make_external_object(release_file, sizeof(*source));
  source->opened = 0;
#ifdef __linux__
  source->events = -1;
#endif
  *status = open_file((const char *)path, &source->file);
  if (*status == ST_OK) {
    source->opened = 1;
    *status = snapshot_file(source->file, source->expected);
#ifdef __linux__
    if (*status == ST_OK) *status = watch_file(source);
#endif
    if (*status == ST_OK) *size = source->expected[0];
  }
#ifdef _WIN32
  InitializeSRWLock(&source->lock);
#endif
  return source;
}

static int compare_snapshot(const struct FileSnapshot *source, uint64_t *size) {
  uint64_t observed[7];
  int status = snapshot_file(source->file, observed);
  if (status != ST_OK) return status;
  *size = observed[0];
#ifdef __linux__
  // Never drain the event. Once invalidated, this snapshot stays invalid.
  struct pollfd event = { source->events, POLLIN, 0 };
  int ready;
  do {
    ready = poll(&event, 1, 0);
  } while (ready < 0 && errno == EINTR);
  if (ready < 0 || (event.revents & (POLLERR | POLLNVAL))) return ST_IO;
  if (ready) return ST_CHANGED;
#endif
  return memcmp(source->expected, observed, sizeof observed) == 0 ? ST_OK : ST_CHANGED;
}

MOONBIT_FFI_EXPORT
int st_file_transfer(struct FileSnapshot *source, uint64_t offset, int length,
    uint8_t *dest, uint64_t *result) {
  int status = compare_snapshot(source, &result[0]);
  if (status != ST_OK || length == 0) return status;
#ifdef _WIN32
  AcquireSRWLockExclusive(&source->lock);
#endif
  // A logical range can exceed the platform's per-call transfer limit.
  // Continue after positive short reads, stopping only at EOF or an error.
  const int chunk = 32 * 1024 * 1024;
  int count = 0;
  int failed = 0;
  while (count < length) {
    int remaining = length - count;
    int n = read_at(source->file, offset + (uint64_t)count, dest + count,
                    remaining < chunk ? remaining : chunk);
    if (n <= 0) {
      failed = n < 0;
      break;
    }
    count += n;
  }
#ifdef _WIN32
  ReleaseSRWLockExclusive(&source->lock);
#endif
  result[1] = (uint64_t)count;
  status = compare_snapshot(source, &result[0]);
  if (status != ST_OK) return status;
  if (failed) return count > 0 ? ST_SHORT : ST_IO;
  if (count != length) return ST_SHORT;
  return ST_OK;
}

MOONBIT_FFI_EXPORT
int st_windows_paths(void) {
#ifdef _WIN32
  return 1;
#else
  return 0;
#endif
}
