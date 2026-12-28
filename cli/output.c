#include "moonbit.h"
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>

#ifdef _WIN32
#include <windows.h>

static int write_console(HANDLE console, const uint16_t *text, DWORD length) {
  while (length > 0) {
    DWORD count = length > 4096 ? 4096 : length;
    if (count < length && text[count - 1] >= 0xd800 && text[count - 1] <= 0xdbff)
      --count;
    DWORD written;
    if (!WriteConsoleW(console, text, count, &written, NULL) || written == 0)
      return 0;
    text += written;
    length -= written;
  }
  return 1;
}
#else
#include <errno.h>
#include <unistd.h>
#include <signal.h>
#endif

static const uint8_t oversized_diagnostic[] = "error: diagnostic too large\n";

static int write_redirected_line(const uint8_t *utf8, size_t length,
                                 int to_stderr) {
  size_t short_length = sizeof oversized_diagnostic - 1;
  size_t maximum = 4096;
#ifndef _WIN32
  if (to_stderr) {
    long pipe_buf = fpathconf(STDERR_FILENO, _PC_PIPE_BUF);
    if (pipe_buf > 0 && (size_t)pipe_buf < maximum) maximum = (size_t)pipe_buf;
    if (pipe_buf < 0) maximum = 512;
  }
#endif
  if (to_stderr && length + 1 > maximum) {
    utf8 = oversized_diagnostic;
    length = short_length - 1;
  }

  if (!to_stderr) {
    return fwrite(utf8, 1, length, stdout) == length &&
           fputc('\n', stdout) != EOF && !ferror(stdout);
  }

#ifdef _WIN32
  HANDLE handle = GetStdHandle(to_stderr ? STD_ERROR_HANDLE : STD_OUTPUT_HANDLE);
  if (handle == NULL || handle == INVALID_HANDLE_VALUE || length + 1 > MAXDWORD)
    return 0;
  uint8_t *line = (uint8_t *)malloc(length + 1);
  if (line == NULL) return 0;
  memcpy(line, utf8, length);
  line[length] = '\n';
  DWORD written = 0;
  int ok = WriteFile(handle, line, (DWORD)(length + 1), &written, NULL) &&
           written == length + 1;
  free(line);
  return ok;
#else
  int fd = to_stderr ? STDERR_FILENO : STDOUT_FILENO;
  uint8_t *line = (uint8_t *)malloc(length + 1);
  if (line == NULL) return 0;
  memcpy(line, utf8, length);
  line[length] = '\n';
  ssize_t written;
  do {
    written = write(fd, line, length + 1);
  } while (written < 0 && errno == EINTR);
  int ok = written == (ssize_t)(length + 1);
  free(line);
  return ok;
#endif
}

MOONBIT_FFI_EXPORT
int st_cli_init_output(void) {
#ifdef _WIN32
  return 1;
#else
  // Let the CLI handle a closed pipe as an output error.
  return signal(SIGPIPE, SIG_IGN) != SIG_ERR;
#endif
}

MOONBIT_FFI_EXPORT
int st_cli_write_line(const uint16_t *text, const uint8_t *utf8, int to_stderr) {
#ifdef _WIN32
  HANDLE console = GetStdHandle(to_stderr ? STD_ERROR_HANDLE : STD_OUTPUT_HANDLE);
  if (console == NULL || console == INVALID_HANDLE_VALUE) return 0;
  DWORD mode;
  if (GetConsoleMode(console, &mode)) {
    static const uint16_t newline[] = {'\n'};
    return write_console(console, text, (DWORD)Moonbit_array_length(text)) &&
           write_console(console, newline, 1);
  }
#else
  (void)text;
#endif
  size_t length = (size_t)Moonbit_array_length(utf8);
  if (length == SIZE_MAX) return 0;
  return write_redirected_line(utf8, length, to_stderr);
}

MOONBIT_FFI_EXPORT
int st_cli_flush_output(int to_stderr) {
  return fflush(to_stderr ? stderr : stdout) == 0;
}
