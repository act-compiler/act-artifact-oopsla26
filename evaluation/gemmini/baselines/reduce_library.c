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

void full_print(acc_t v[DIM]) {
  for (size_t i = 0; i < DIM; ++i) {
    printf("%d ", (int)v[i]);
  }
  printf("\n");
}

int full_is_equal(acc_t x[DIM], acc_t y[DIM]) {
  for (size_t i = 0; i < DIM; ++i) {
    if (x[i] != y[i]) {
      return 0;
    }
  }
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
  static elem_t ones[DIM] row_align(1);
  static elem_t OUT[DIM] row_align(1);
  static acc_t gold[DIM];

  unsigned long start, end;

#if CHECK_RESULT == 1
  for (size_t i = 0; i < DIM; ++i) {
    ones[i] = 1;
    for (size_t j = 0; j < DIM; ++j) {
      A[i][j] = (rand() % 16) - 8;
    }
  }
#endif

  printf("Starting reduce\n");
  gemmini_fence();
  start = read_cycles();
  for (size_t j = 0; j < DIM; ++j) {
    gold[j] = 0;
    for (size_t i = 0; i < DIM; ++i) {
      gold[j] += (acc_t) A[i][j];
    }
  }
  gemmini_fence();
  end = read_cycles();
  printf("Cycles taken: %u\n", end - start); // 504

#if CHECK_RESULT == 1
  full_print(gold);
  printf("Success\n");
#endif

  exit(0);
}
