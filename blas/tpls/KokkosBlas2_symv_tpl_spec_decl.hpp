// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBLAS2_SYMV_TPL_SPEC_DECL_HPP_
#define KOKKOSBLAS2_SYMV_TPL_SPEC_DECL_HPP_

// cuBLAS
#ifdef KOKKOSKERNELS_ENABLE_TPL_CUBLAS
#include <KokkosBlas_tpl_spec.hpp>

namespace KokkosBlas {
namespace Impl {

// Only LayoutLeft is supported (the vectors are contiguous, unit stride)
#define KOKKOSBLAS2_SYMV_CUBLAS(SCALAR_TYPE, CUDA_SCALAR_TYPE, CUBLAS_FN)                                                 \
  template <bool ETI_SPEC_AVAIL>                                                                                         \
  struct SYMV<                                                                                                           \
      Kokkos::Cuda,                                                                                                      \
      Kokkos::View<const SCALAR_TYPE**, Kokkos::LayoutLeft, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,     \
      Kokkos::View<const SCALAR_TYPE*, Kokkos::LayoutLeft, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,      \
      Kokkos::View<SCALAR_TYPE*, Kokkos::LayoutLeft, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true,      \
      ETI_SPEC_AVAIL> {                                                                                                  \
    using SCALAR = SCALAR_TYPE;                                                                                          \
    using AViewType =                                                                                                    \
        Kokkos::View<const SCALAR**, Kokkos::LayoutLeft, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;        \
    using XViewType =                                                                                                    \
        Kokkos::View<const SCALAR*, Kokkos::LayoutLeft, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;         \
    using YViewType =                                                                                                    \
        Kokkos::View<SCALAR*, Kokkos::LayoutLeft, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;               \
                                                                                                                         \
    static void symv(const Kokkos::Cuda& space, const char uplo[], typename YViewType::const_value_type& alpha,         \
                     const AViewType& A, const XViewType& x, typename YViewType::const_value_type& beta,                \
                     const YViewType& y) {                                                                              \
      Kokkos::Profiling::pushRegion("KokkosBlas::symv[TPL_CUBLAS," #SCALAR_TYPE "]");                                    \
      const int N   = static_cast<int>(A.extent(0));                                                                     \
      const int AST = A.stride(1), LDA = (AST == 0) ? 1 : AST;                                                           \
      constexpr int one = 1;                                                                                             \
                                                                                                                         \
      const cublasFillMode_t uplo_ = uplo_mode_kk_to_cublas(uplo);                                                       \
                                                                                                                         \
      KokkosBlas::Impl::CudaBlasSingleton& s = KokkosBlas::Impl::CudaBlasSingleton::singleton();                         \
      KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, space.cuda_stream()));                                  \
      KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(CUBLAS_FN(s.handle, uplo_, N, reinterpret_cast<const CUDA_SCALAR_TYPE*>(&alpha),   \
                                                 reinterpret_cast<const CUDA_SCALAR_TYPE*>(A.data()), LDA,               \
                                                 reinterpret_cast<const CUDA_SCALAR_TYPE*>(x.data()), one,               \
                                                 reinterpret_cast<const CUDA_SCALAR_TYPE*>(&beta),                       \
                                                 reinterpret_cast<CUDA_SCALAR_TYPE*>(y.data()), one));                   \
      KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, NULL));                                                 \
      Kokkos::Profiling::popRegion();                                                                                    \
    }                                                                                                                    \
  };

KOKKOSBLAS2_SYMV_CUBLAS(double, double, cublasDsymv)
KOKKOSBLAS2_SYMV_CUBLAS(float, float, cublasSsymv)
KOKKOSBLAS2_SYMV_CUBLAS(Kokkos::complex<double>, cuDoubleComplex, cublasZsymv)
KOKKOSBLAS2_SYMV_CUBLAS(Kokkos::complex<float>, cuComplex, cublasCsymv)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_CUBLAS

// rocBLAS
#ifdef KOKKOSKERNELS_ENABLE_TPL_ROCBLAS
#include <KokkosBlas_tpl_spec.hpp>

namespace KokkosBlas {
namespace Impl {

// Only LayoutLeft is supported (the vectors are contiguous, unit stride)
#define KOKKOSBLAS2_SYMV_ROCBLAS(SCALAR_TYPE, ROCBLAS_SCALAR_TYPE, ROCBLAS_FN)                                            \
  template <bool ETI_SPEC_AVAIL>                                                                                         \
  struct SYMV<                                                                                                           \
      Kokkos::HIP,                                                                                                       \
      Kokkos::View<const SCALAR_TYPE**, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,      \
      Kokkos::View<const SCALAR_TYPE*, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,       \
      Kokkos::View<SCALAR_TYPE*, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true,       \
      ETI_SPEC_AVAIL> {                                                                                                  \
    using SCALAR = SCALAR_TYPE;                                                                                          \
    using AViewType =                                                                                                    \
        Kokkos::View<const SCALAR**, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;         \
    using XViewType =                                                                                                    \
        Kokkos::View<const SCALAR*, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;          \
    using YViewType = Kokkos::View<SCALAR*, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >; \
                                                                                                                         \
    static void symv(const Kokkos::HIP& space, const char uplo[], typename YViewType::const_value_type& alpha,          \
                     const AViewType& A, const XViewType& x, typename YViewType::const_value_type& beta,                \
                     const YViewType& y) {                                                                              \
      Kokkos::Profiling::pushRegion("KokkosBlas::symv[TPL_ROCBLAS," #SCALAR_TYPE "]");                                   \
      const int N   = static_cast<int>(A.extent(0));                                                                     \
      const int AST = A.stride(1), LDA = (AST == 0) ? 1 : AST;                                                           \
      constexpr int one = 1;                                                                                             \
                                                                                                                         \
      const rocblas_fill uplo_ = uplo_mode_kk_to_rocblas(uplo);                                                          \
                                                                                                                         \
      KokkosBlas::Impl::RocBlasSingleton& s = KokkosBlas::Impl::RocBlasSingleton::singleton();                           \
      KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_set_stream(s.handle, space.hip_stream()));                               \
      KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(ROCBLAS_FN(s.handle, uplo_, N,                                                   \
                                                   reinterpret_cast<const ROCBLAS_SCALAR_TYPE*>(&alpha),                 \
                                                   reinterpret_cast<const ROCBLAS_SCALAR_TYPE*>(A.data()), LDA,          \
                                                   reinterpret_cast<const ROCBLAS_SCALAR_TYPE*>(x.data()), one,          \
                                                   reinterpret_cast<const ROCBLAS_SCALAR_TYPE*>(&beta),                  \
                                                   reinterpret_cast<ROCBLAS_SCALAR_TYPE*>(y.data()), one));              \
      KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_set_stream(s.handle, NULL));                                             \
      Kokkos::Profiling::popRegion();                                                                                    \
    }                                                                                                                    \
  };

KOKKOSBLAS2_SYMV_ROCBLAS(double, double, rocblas_dsymv)
KOKKOSBLAS2_SYMV_ROCBLAS(float, float, rocblas_ssymv)
KOKKOSBLAS2_SYMV_ROCBLAS(Kokkos::complex<double>, rocblas_double_complex, rocblas_zsymv)
KOKKOSBLAS2_SYMV_ROCBLAS(Kokkos::complex<float>, rocblas_float_complex, rocblas_csymv)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_ROCBLAS

// oneMKL
#if defined(KOKKOSKERNELS_ENABLE_TPL_MKL) && defined(KOKKOS_ENABLE_SYCL)
#include <mkl.h>
#include <oneapi/mkl/blas.hpp>
#include <KokkosBlas_tpl_spec.hpp>

namespace KokkosBlas {
namespace Impl {

// Only LayoutLeft is supported (the vectors are contiguous, unit stride).
// oneMKL provides symv only for real scalar types.
#define KOKKOSBLAS2_SYMV_ONEMKL(SCALAR)                                                                                \
  template <bool ETI_SPEC_AVAIL>                                                                                       \
  struct SYMV<Kokkos::SYCL,                                                                                            \
              Kokkos::View<const SCALAR**, Kokkos::LayoutLeft, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
              Kokkos::View<const SCALAR*, Kokkos::LayoutLeft, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,  \
              Kokkos::View<SCALAR*, Kokkos::LayoutLeft, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true,  \
              ETI_SPEC_AVAIL> {                                                                                        \
    using AViewType =                                                                                                  \
        Kokkos::View<const SCALAR**, Kokkos::LayoutLeft, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;      \
    using XViewType =                                                                                                  \
        Kokkos::View<const SCALAR*, Kokkos::LayoutLeft, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;       \
    using YViewType =                                                                                                  \
        Kokkos::View<SCALAR*, Kokkos::LayoutLeft, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;             \
                                                                                                                       \
    static void symv(const Kokkos::SYCL& space, const char uplo[], typename YViewType::const_value_type& alpha,       \
                     const AViewType& A, const XViewType& x, typename YViewType::const_value_type& beta,              \
                     const YViewType& y) {                                                                            \
      Kokkos::Profiling::pushRegion("KokkosBlas::symv[TPL_ONEMKL," #SCALAR "]");                                       \
      const std::int64_t N   = A.extent(0);                                                                            \
      const std::int64_t AST = A.stride(1), LDA = (AST == 0) ? 1 : AST;                                                \
                                                                                                                       \
      oneapi::mkl::blas::column_major::symv(space.sycl_queue(), uplo_mode_kk_to_onemkl(uplo), N, alpha, A.data(), LDA, \
                                            x.data(), 1, beta, y.data(), 1);                                           \
      Kokkos::Profiling::popRegion();                                                                                  \
    }                                                                                                                  \
  };

KOKKOSBLAS2_SYMV_ONEMKL(double)
KOKKOSBLAS2_SYMV_ONEMKL(float)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_MKL && KOKKOS_ENABLE_SYCL

#endif  // KOKKOSBLAS2_SYMV_TPL_SPEC_DECL_HPP_
