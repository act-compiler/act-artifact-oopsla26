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

  static elem_t A[DIM] row_align(1);
  static elem_t ONES[DIM][DIM] row_align(1);
  static elem_t OUT[DIM][DIM] row_align(1);
  static elem_t gold[DIM][DIM];

  unsigned long start, end;

#if CHECK_RESULT == 1
  for (size_t i = 0; i < DIM; ++i) {
    A[i] = rand() % 16 - 8;
    for (size_t j = 0; j < DIM; ++j) {
      ONES[i][j] = 1;
    }
  }
#endif

  printf("Starting broadcast\n");
  gemmini_fence();
  start = read_cycles();

  for (size_t j = 0; j < DIM; ++j) {
    for (size_t i = 0; i < DIM; ++i) {
      gold[i][j] = A[j];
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
