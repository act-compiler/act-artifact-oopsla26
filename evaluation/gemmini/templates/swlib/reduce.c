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
  static acc_t OUT[DIM] row_align(1);
  static acc_t gold[DIM];

  unsigned long start, end;

#if CHECK_RESULT == 1
  for (size_t i = 0; i < DIM; ++i) {
    ones[i] = 1;
    for (size_t j = 0; j < DIM; ++j) {
      A[i][j] = (rand() % 16) - 8;
    }
  }

  for (size_t j = 0; j < DIM; ++j) {
    gold[j] = 0;
    for (size_t i = 0; i < DIM; ++i) {
      gold[j] += A[i][j];
    }
  }
#endif

#define A_sp_addr 0
#define ones_sp_addr DIM
uint32_t out_sp_addr = (uint32_t)((1 << (ADDR_LEN - 1))| (1 << (ADDR_LEN - 3)));

  printf("Starting reduce\n");
  gemmini_fence();
  start = read_cycles();

  gemmini_extended_config_st(DIM * sizeof(elem_t), 0, MVIN_SCALE_IDENTITY);
  gemmini_extended3_config_ld(DIM * sizeof(elem_t), MVIN_SCALE_IDENTITY, false, 0);
  gemmini_extended3_config_ld(DIM * sizeof(elem_t), MVIN_SCALE_IDENTITY, true, 1);
  gemmini_extended_config_ex(WS, 0, 0, 1, false, false);

  /* ACT_INSTRUCTIONS */

  gemmini_fence();

  gemmini_fence();
  end = read_cycles();
  printf("Cycles taken: %u\n", end - start); // 88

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
