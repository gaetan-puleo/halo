#define NOCPP
#include <stdint.h>
#include <aie_api/aie.hpp>
// compute-only bench: in[0..3] = iterations; 4 chains of mmul<8,8,8,int8,int8> (512 MACs each) on operands from the input
extern "C" void mb(uint8_t *in, uint8_t *out, int32_t n) {
  const uint32_t it = *(const uint32_t *)in;
  aie::vector<int8, 64> a0 = aie::load_v<64>((const int8 *)in + 64), b0 = aie::load_v<64>((const int8 *)in + 128);
  aie::vector<int8, 64> a1 = aie::load_v<64>((const int8 *)in + 192), b1 = aie::load_v<64>((const int8 *)in + 256);
  aie::mmul<8, 8, 8, int8, int8> c0, c1, c2, c3;
  for (uint32_t i = 0; i < it; i++) { c0.mac(a0, b0); c1.mac(a1, b0); c2.mac(a0, b1); c3.mac(a1, b1); }
  aie::store_v((int32_t *)out, c0.template to_vector<int32>());
  aie::store_v((int32_t *)out + 64, c1.template to_vector<int32>());
  aie::store_v((int32_t *)out + 128, c2.template to_vector<int32>());
  aie::store_v((int32_t *)out + 192, c3.template to_vector<int32>());
  for (int i = 1024; i < n; i++) out[i] = in[i];
}
