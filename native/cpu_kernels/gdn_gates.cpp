// Private W8A8 projection for the two 32-head GDN gates. The caller checks
// dot-product support, K = 2048 or 2560, and contiguous input/output sizes.
#include "rk_npu_cpu_kernels.h"
#include <arm_neon.h>
#include <cstddef>
#include <cstring>

namespace {
template<int Rows>
void project(const float* input, const int8_t* packed, const float* scales,
             float* output, int k) {
    alignas(64) int8_t codes[Rows * 2560];
    int8_t* dst = codes;
    float activation[Rows];
    constexpr int zero = 0;
    // Use the NPU path's per-token maxabs, reciprocal and round-away packing.
    rknpu2_matmul_open::cpu::i8_pack_a_f32_dynamic_normal_split(
        Rows, k, 1, &zero, &k, &k, input, activation, &dst);

    for (int n = 0; n < 64; n += 16) {
        int32x4_t sums[Rows][4]{};
        for (int i = 0; i < k; i += 4) {
            // Each vector holds four outputs, four consecutive K codes each.
            int8x16_t w[4];
            for (int j = 0; j < 4; ++j)
                w[j] = vld1q_s8(packed + 16 * j);
            packed += 64;
            for (int r = 0; r < Rows; ++r) {
                int32_t lane;
                std::memcpy(&lane, codes + r * k + i, sizeof(lane));
                const int8x16_t x = vreinterpretq_s8_s32(vdupq_n_s32(lane));
                for (int j = 0; j < 4; ++j)
                    sums[r][j] = vdotq_s32(sums[r][j], w[j], x);
            }
        }
        for (int r = 0; r < Rows; ++r) {
            for (int j = 0; j < 4; ++j) {
                const auto v = vmulq_n_f32(vcvtq_f32_s32(sums[r][j]), activation[r]);
                vst1q_f32(output + 64 * r + n + j * 4,
                          vmulq_f32(v, vld1q_f32(scales + n + j * 4)));
            }
        }
    }
}
} // namespace

extern "C" void rknpu2_gdn_gates_w8(const float* input, const int8_t* packed,
                                     const float* scales, float* output,
                                     size_t rows, int k) {
    for (; rows >= 4; rows -= 4, input += 4 * k, output += 4 * 64)
        project<4>(input, packed, scales, output, k);
    for (; rows > 0; --rows, input += k, output += 64)
        project<1>(input, packed, scales, output, k);
}
