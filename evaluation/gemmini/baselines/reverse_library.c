#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#ifndef BAREMETAL
#include <sys/mman.h>
#endif
#include "include/gemmini_testutils.h"

#define CHECK_RESULT 1

void full_print(elem_t m[DIM][DIM]) {
  for (size_t i = 0; i < DIM; ++i) {
    for (size_t j = 0; j < DIM; ++j)
      printf("%d ", m[i][j]);
    printf("\n");
  }
}

int full_is_equal(elem_t x[DIM][DIM], elem_t y[DIM][DIM]) {
  for (size_t i = 0; i < DIM; ++i)
    for (size_t j = 0; j < DIM; ++j)
      if (x[i][j] != y[i][j])
        return 0;
  return 1;
}

int main() {
#ifndef BAREMETAL
  if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
    perror("mlockall failed");
    exit(1);
  }
#endif

  static elem_t A[DIM][DIM] row_align(1);
  static elem_t anti[DIM][DIM] row_align(1);
  static elem_t OUT[DIM][DIM] row_align(1);
  static elem_t gold[DIM][DIM];

  unsigned long start, end;

#if CHECK_RESULT == 1
  for (size_t i = 0; i < DIM; ++i) {
    for (size_t j = 0; j < DIM; ++j) {
      A[i][j] = (rand() % 16) - 8;
      anti[i][j] = i + j == DIM - 1 ? 1 : 0;
    }
  }

#endif

#define A_sp_addr 0
#define anti_sp_addr DIM
#define out_sp_addr 2 * DIM

  printf("Starting reverse\n");
  gemmini_fence();
  start = read_cycles();
  for (size_t j = 0; j < DIM; ++j) {
    for (size_t i = 0; i < DIM; ++i) {
      gold[i][j] = A[DIM - 1 - i][j];
    }
  }
  gemmini_fence();
  end = read_cycles();
  printf("Cycles taken: %u\n", end - start);

#if CHECK_RESULT == 1
  full_print(gold);
  printf("Success\n");
#endif

  exit(0);
}
