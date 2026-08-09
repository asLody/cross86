#include <stdint.h>
#include <stdio.h>
#include <sys/mman.h>
#include <unistd.h>

static int fail(const char* message) {
  fprintf(stderr, "smc-rep-stos: %s\n", message);
  return 1;
}

int main(void) {
  const long page_size = sysconf(_SC_PAGESIZE);
  if (page_size <= 0) {
    return fail("invalid page size");
  }

  uint8_t* code = mmap(NULL, (size_t)page_size * 2,
                       PROT_READ | PROT_WRITE | PROT_EXEC,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (code == MAP_FAILED) {
    return fail("mmap failed");
  }
  if (mprotect(code + page_size, (size_t)page_size, PROT_NONE) != 0) {
    return fail("mprotect failed");
  }

  const uint8_t function[] = {0xb8, 0x2a, 0, 0, 0, 0xc3};
  for (size_t i = 0; i < sizeof(function); i++) {
    code[i] = function[i];
  }
  __builtin___clear_cache((char*)code, (char*)code + sizeof(function));

  int (*entry)(void) = (int (*)(void))code;
  if (entry() != 42) {
    return fail("generated code returned the wrong value");
  }

  uint8_t* const start = code + page_size - 512;
  uint8_t* cursor = start;
  size_t remaining = 256;
  __asm__ volatile("cld; rep stosb"
                   : "+D"(cursor), "+c"(remaining)
                   : "a"(0x90)
                   : "cc", "memory");

  if (remaining != 0 || cursor != start + 256) {
    return fail("REP progress state is incorrect");
  }
  for (size_t i = 0; i < 256; i++) {
    if (start[i] != 0x90) {
      return fail("SMC write did not complete");
    }
  }

  if (munmap(code, (size_t)page_size * 2) != 0) {
    return fail("munmap failed");
  }
  return 0;
}
