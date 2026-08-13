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

#define MATMUL(A_, B_, C_){\
  gemmini_extended_config_ex(WS, 0, 0, 1, false, false);\
  gemmini_extended_config_st(DIM * sizeof(elem_t), 0, MVIN_SCALE_IDENTITY);\
  gemmini_extended3_config_ld(DIM * sizeof(elem_t), MVIN_SCALE_IDENTITY, false,0);\
  gemmini_extended3_config_ld(DIM * sizeof(elem_t), MVIN_SCALE_IDENTITY, false,1);\
  gemmini_extended3_config_ld(DIM * sizeof(elem_t), MVIN_SCALE_IDENTITY, true, 2);\
  gemmini_loop_ws(1, 1, 1, 0, 0, 0, A_, B_, NULL, C_, DIM, DIM, DIM, DIM, false,false, false, true, false, false);\
  gemmini_fence(); \
  }
#define MAC(A_, B_, C_, D_){\
  gemmini_extended_config_ex(WS, 0, 0, 1, false, false);\
  gemmini_extended_config_st(DIM * sizeof(elem_t), 0, MVIN_SCALE_IDENTITY);\
  gemmini_extended3_config_ld(DIM * sizeof(elem_t), MVIN_SCALE_IDENTITY, false,0);\
  gemmini_extended3_config_ld(DIM * sizeof(elem_t), MVIN_SCALE_IDENTITY, false,1);\
  gemmini_extended3_config_ld(DIM * sizeof(elem_t), MVIN_SCALE_IDENTITY, true, 2);\
  gemmini_loop_ws(1, 1, 1, 0, 0, 0, A_, B_, D_, C_, DIM, DIM, DIM, DIM, false,false, false, true, true, false);\
  gemmini_fence(); \
}
#define RESADD(A, B, OUT){\
  gemmini_extended_config_st(DIM * sizeof(elem_t), NO_ACTIVATION, MVIN_SCALE_IDENTITY);\
  gemmini_config_ex(WS, 0, 0);\
  gemmini_extended4_config_ld(DIM * sizeof(elem_t), MVIN_SCALE_IDENTITY, true, DIM, 0);\
  gemmini_extended4_config_ld(DIM * sizeof(elem_t), MVIN_SCALE_IDENTITY, true, DIM, 1);\
  gemmini_extended_mvin((elem_t *)A, (uint32_t)(1 << (ADDR_LEN - 1)), DIM, DIM);\
  gemmini_extended_mvin2((elem_t *)B, (uint32_t)(3 << (ADDR_LEN - 2)), DIM, DIM);\
  gemmini_extended_mvout((elem_t *)OUT, (uint32_t)(1 << (ADDR_LEN - 1)), DIM, DIM);\
  gemmini_fence(); \
}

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
  static elem_t AB[DIM][DIM] row_align(1);
  static elem_t ABC[DIM][DIM] row_align(1);
  static elem_t B[DIM][DIM] row_align(1);
  static elem_t C[DIM][DIM] row_align(1);
  static elem_t OUT[DIM][DIM] row_align(1);
  elem_t gold_tmp[DIM][DIM] row_align(1);
  elem_t gold_tmp2[DIM][DIM] row_align(1);
  elem_t gold[DIM][DIM] row_align(1);

#if CHECK_RESULT == 1
  for (size_t i = 0; i < DIM; ++i) {
    for (size_t j = 0; j < DIM; ++j) {
      A[i][j] = (rand() % 2);
      B[i][j] = (rand() % 2);
      C[i][j] = (rand() % 2);
    }
  }
  for (size_t r = 0; r < DIM; r++){
    for (size_t c = 0; c < DIM; c++) {
        gold_tmp[r][c] = 0;
      for (size_t k = 0; k < DIM; k++){
        gold_tmp[r][c] += A[r][k]*B[k][c];
      }
    }
  }
  for (size_t r = 0; r < DIM; r++){
    for (size_t c = 0; c < DIM; c++) {
        gold_tmp2[r][c] = 0;
      for (size_t k = 0; k < DIM; k++){
        gold_tmp2[r][c] += gold_tmp[r][k]*C[k][c];
      }
    }
  }
  for (size_t r = 0; r < DIM; r++){
    for (size_t c = 0; c < DIM; c++) {
        gold[r][c] = 0;
      for (size_t k = 0; k < DIM; k++){
        if((int) gold[r][c] + (int)gold_tmp2[r][k]*(int)A[k][c] > 127){
          gold[r][c] = 127;
        }
        else gold[r][c] += gold_tmp2[r][k]*A[k][c];
      }
    }
  }
#endif
  printf("Starting AxBxCxA\n");
  gemmini_fence();
  unsigned long start = read_cycles();

  MATMUL(A, B, AB);
  MATMUL(AB, C, ABC);
  MATMUL(ABC, A, OUT);
  //MAC(A, B, AB, ZERO);
  //MAC(AB, C, ABC, ZERO);
  //MAC(ABC, A, OUT, ZERO);

  unsigned long end = read_cycles();
  printf("Cycles taken: %u\n", end-start);

#if CHECK_RESULT == 1
  if (!full_is_equal(OUT, gold)) {
    printf("D:\n");
    full_print(OUT);
    printf("Gold:\n");
    full_print(gold);

    exit(1);
  }
  printf("Success\n");
#endif

  exit(0);
}
