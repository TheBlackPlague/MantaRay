#ifndef MANTARAY_BACKEND_ISA_AVX2VNNI_H
#define MANTARAY_BACKEND_ISA_AVX2VNNI_H

#if defined(__AVX2__) && defined(__AVXVNNI__)

#include <immintrin.h>

#include "AVX2.h"

namespace MantaRay::Backend::ISA
{

    struct AVX2VNNI : AVX2
    {

        constexpr static bool VNNI = true;
        constexpr static s00 DotInFlight = 6;

        [[clang::always_inline]]
        static Vector DotU08I08(const Vector sum, const Vector u8, const Vector i8) noexcept
        { return _mm256_dpbusd_avx_epi32(sum, u8, i8); }

        [[clang::always_inline]]
        static Vector DotU08I08Wide(const Vector sum, const Vector u8, const Vector i8) noexcept
        { return _mm256_dpbusd_avx_epi32(sum, u8, i8); }

        [[clang::always_inline]]
        static Vector DotI16(const Vector sum, const Vector left, const Vector right) noexcept
        { return _mm256_dpwssd_avx_epi32(sum, left, right); }

    };

}

#endif

#endif //MANTARAY_BACKEND_ISA_AVX2VNNI_H
