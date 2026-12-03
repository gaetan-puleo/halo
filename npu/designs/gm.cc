#define NOCPP
#include <stdint.h>
#include <aie_api/aie.hpp>
// One GEMM tile per call: C[32][64] (int32) = A[32][256] (int8) x B[256][64] (int8), 524288 MACs.
// in: A as tiles [4 i][32 k][8x8 row-major], then B as tiles [32 k][8 j][8x8 row-major]; out: C tiles [4 i][8 j][8x8 int32]
extern "C" void gm(uint8_t *in, uint8_t *out, int32_t n) {
  const int8 *A = (const int8 *)in, *B = (const int8 *)in + 4 * 32 * 64;
  int32_t *C = (int32_t *)out;
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 8; j += 2) {
      aie::mmul<8, 8, 8, int8, int8> c0, c1;
      const int8 *a = A + i * 32 * 64, *b = B + j * 64;
      for (int k = 0; k < 32; k++) {
        const aie::vector<int8, 64> av = aie::load_v<64>(a + k * 64);
        c0.mac(av, aie::load_v<64>(b + k * 8 * 64));
        c1.mac(av, aie::load_v<64>(b + k * 8 * 64 + 64));
      }
      aie::store_v(C + (i * 8 + j) * 64, c0.template to_vector<int32>());
      aie::store_v(C + (i * 8 + j + 1) * 64, c1.template to_vector<int32>());
    }
}
