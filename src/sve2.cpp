// Built separately. Never link an SVE2 instruction into the baseline code path.
#include <arm_sve.h>
#include <cstdint>
namespace vstab {
void maxRowSVE2(uint16_t* best, const uint8_t* a, const uint8_t* b, int n, int rank) {
    for (int i = 0; i < n; i += svcnth()) {
        svbool_t mask = svwhilelt_b16(i, n);
        auto delta = svabd_u16_x(mask, svld1ub_u16(mask, a + i), svld1ub_u16(mask, b + i));
        auto score = svmla_n_u16_x(mask, svdup_u16(rank), delta, 32);
        svst1(mask, best + i, svmax_u16_x(mask, score, svld1(mask, best + i)));
    }
}
} // namespace vstab
