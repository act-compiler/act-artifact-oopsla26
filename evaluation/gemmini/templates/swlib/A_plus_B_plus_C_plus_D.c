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
  static elem_t B[DIM][DIM] row_align(1);
  static elem_t C[DIM][DIM] row_align(1);
  static elem_t D[DIM][DIM] row_align(1);
  static elem_t OUT[DIM][DIM] row_align(1);

#if CHECK_RESULT == 1
  static elem_t gold[DIM][DIM];
  for (size_t i = 0; i < DIM; ++i) {
    for (size_t j = 0; j < DIM; ++j) {
      A[i][j] = (rand() % 64) - 32;
      B[i][j] = (rand() % 8) - 4;
      C[i][j] = (rand() % 32) - 16;
      D[i][j] = (rand() % 32) - 16;
      gold[i][j] = A[i][j] + B[i][j] + C[i][j] + D[i][j];
    }
  }
#endif
  printf("Starting A_plus_B_plus_C_plus_D\n");

  gemmini_fence();
  unsigned long start = read_cycles();

  gemmini_extended_config_st(DIM * sizeof(elem_t), 0, MVIN_SCALE_IDENTITY);
  gemmini_extended3_config_ld(DIM * sizeof(elem_t), MVIN_SCALE_IDENTITY, false, 0);
  gemmini_extended3_config_ld(DIM * sizeof(elem_t), MVIN_SCALE_IDENTITY, true, 1);
  gemmini_extended_config_ex(WS, 0, 0, 1, false, false);

  /* ACT_INSTRUCTIONS */

  gemmini_fence();

  gemmini_fence();
  unsigned long end = read_cycles();
  printf("Cycles taken: %u\n", end - start);

#if CHECK_RESULT == 1
  if (!full_is_equal(OUT, gold)) {
    printf("OUT:\n");
    full_print(OUT);
    printf("Gold:\n");
    full_print(gold);

    exit(1);
  }
  printf("Success\n");
#endif

  exit(0);
}
