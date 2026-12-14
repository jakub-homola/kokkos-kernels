// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBLAS3_SYRK_TPL_SPEC_DECL_HPP_
#define KOKKOSBLAS3_SYRK_TPL_SPEC_DECL_HPP_

// cuBLAS
#ifdef KOKKOSKERNELS_ENABLE_TPL_CUBLAS
#include <KokkosBlas_tpl_spec.hpp>

namespace KokkosBlas {
namespace Impl {

// Only LayoutLeft is supported
#define KOKKOSBLAS3_SYRK_CUBLAS(SCALAR_TYPE, CUDA_SCALAR_TYPE, CUBLAS_FN)                                                 \
  template <bool ETI_SPEC_AVAIL>                                                                                         \
  struct SYRK<                                                                                                           \
      Kokkos::Cuda,                                                                                                      \
      Kokkos::View<const SCALAR_TYPE**, Kokkos::LayoutLeft, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,     \
      Kokkos::View<SCALAR_TYPE**, Kokkos::LayoutLeft, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true,     \
      ETI_SPEC_AVAIL> {                                                                                                  \
    using SCALAR = SCALAR_TYPE;                                                                                          \
    using AViewType =                                                                                                    \
        Kokkos::View<const SCALAR**, Kokkos::LayoutLeft, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;        \
    using CViewType =                                                                                                    \
        Kokkos::View<SCALAR**, Kokkos::LayoutLeft, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;              \
                                                                                                                         \
    static void syrk(const Kokkos::Cuda& space, const char uplo[], const char trans[],                                  \
                     typename CViewType::const_value_type& alpha, const AViewType& A,                                   \
                     typename CViewType::const_value_type& beta, const CViewType& C) {                                  \
      Kokkos::Profiling::pushRegion("KokkosBlas::syrk[TPL_CUBLAS," #SCALAR_TYPE "]");                                    \
      const bool not_trans = (trans[0] == 'N') || (trans[0] == 'n');                                                     \
      const int N          = static_cast<int>(C.extent(0));                                                              \
      const int K          = static_cast<int>(not_trans ? A.extent(1) : A.extent(0));                                    \
                                                                                                                         \
      const int AST = A.stride(1), LDA = (AST == 0) ? 1 : AST;                                                           \
      const int CST = C.stride(1), LDC = (CST == 0) ? 1 : CST;                                                           \
                                                                                                                         \
      const cublasFillMode_t uplo_   = uplo_mode_kk_to_cublas(uplo);                                                     \
      const cublasOperation_t trans_ = not_trans ? CUBLAS_OP_N : CUBLAS_OP_T;                                            \
                                                                                                                         \
      KokkosBlas::Impl::CudaBlasSingleton& s = KokkosBlas::Impl::CudaBlasSingleton::singleton();                         \
      KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, space.cuda_stream()));                                  \
      KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(CUBLAS_FN(s.handle, uplo_, trans_, N, K,                                          \
                                                 reinterpret_cast<const CUDA_SCALAR_TYPE*>(&alpha),                      \
                                                 reinterpret_cast<const CUDA_SCALAR_TYPE*>(A.data()), LDA,               \
                                                 reinterpret_cast<const CUDA_SCALAR_TYPE*>(&beta),                       \
                                                 reinterpret_cast<CUDA_SCALAR_TYPE*>(C.data()), LDC));                   \
      KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, NULL));                                                 \
      Kokkos::Profiling::popRegion();                                                                                    \
    }                                                                                                                    \
  };

KOKKOSBLAS3_SYRK_CUBLAS(double, double, cublasDsyrk)
KOKKOSBLAS3_SYRK_CUBLAS(float, float, cublasSsyrk)
KOKKOSBLAS3_SYRK_CUBLAS(Kokkos::complex<double>, cuDoubleComplex, cublasZsyrk)
KOKKOSBLAS3_SYRK_CUBLAS(Kokkos::complex<float>, cuComplex, cublasCsyrk)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_CUBLAS

// rocBLAS
#ifdef KOKKOSKERNELS_ENABLE_TPL_ROCBLAS
#include <KokkosBlas_tpl_spec.hpp>

namespace KokkosBlas {
namespace Impl {

// Only LayoutLeft is supported
#define KOKKOSBLAS3_SYRK_ROCBLAS(SCALAR_TYPE, ROCBLAS_SCALAR_TYPE, ROCBLAS_FN)                                             \
  template <bool ETI_SPEC_AVAIL>                                                                                          \
  struct SYRK<                                                                                                            \
      Kokkos::HIP,                                                                                                        \
      Kokkos::View<const SCALAR_TYPE**, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,       \
      Kokkos::View<SCALAR_TYPE**, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true,       \
      ETI_SPEC_AVAIL> {                                                                                                   \
    using SCALAR = SCALAR_TYPE;                                                                                           \
    using AViewType =                                                                                                     \
        Kokkos::View<const SCALAR**, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;          \
    using CViewType = Kokkos::View<SCALAR**, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >; \
                                                                                                                          \
    static void syrk(const Kokkos::HIP& space, const char uplo[], const char trans[],                                    \
                     typename CViewType::const_value_type& alpha, const AViewType& A,                                    \
                     typename CViewType::const_value_type& beta, const CViewType& C) {                                   \
      Kokkos::Profiling::pushRegion("KokkosBlas::syrk[TPL_ROCBLAS," #SCALAR_TYPE "]");                                    \
      const bool not_trans = (trans[0] == 'N') || (trans[0] == 'n');                                                      \
      const int N          = static_cast<int>(C.extent(0));                                                               \
      const int K          = static_cast<int>(not_trans ? A.extent(1) : A.extent(0));                                     \
                                                                                                                          \
      const int AST = A.stride(1), LDA = (AST == 0) ? 1 : AST;                                                            \
      const int CST = C.stride(1), LDC = (CST == 0) ? 1 : CST;                                                            \
                                                                                                                          \
      const rocblas_fill uplo_       = uplo_mode_kk_to_rocblas(uplo);                                                     \
      const rocblas_operation trans_ = not_trans ? rocblas_operation_none : rocblas_operation_transpose;                  \
                                                                                                                          \
      KokkosBlas::Impl::RocBlasSingleton& s = KokkosBlas::Impl::RocBlasSingleton::singleton();                            \
      KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_set_stream(s.handle, space.hip_stream()));                                \
      KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(ROCBLAS_FN(s.handle, uplo_, trans_, N, K,                                         \
                                                   reinterpret_cast<const ROCBLAS_SCALAR_TYPE*>(&alpha),                  \
                                                   reinterpret_cast<const ROCBLAS_SCALAR_TYPE*>(A.data()), LDA,           \
                                                   reinterpret_cast<const ROCBLAS_SCALAR_TYPE*>(&beta),                   \
                                                   reinterpret_cast<ROCBLAS_SCALAR_TYPE*>(C.data()), LDC));               \
      KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_set_stream(s.handle, NULL));                                              \
      Kokkos::Profiling::popRegion();                                                                                     \
    }                                                                                                                     \
  };

KOKKOSBLAS3_SYRK_ROCBLAS(double, double, rocblas_dsyrk)
KOKKOSBLAS3_SYRK_ROCBLAS(float, float, rocblas_ssyrk)
KOKKOSBLAS3_SYRK_ROCBLAS(Kokkos::complex<double>, rocblas_double_complex, rocblas_zsyrk)
KOKKOSBLAS3_SYRK_ROCBLAS(Kokkos::complex<float>, rocblas_float_complex, rocblas_csyrk)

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

// Only LayoutLeft is supported
#define KOKKOSBLAS3_SYRK_ONEMKL(SCALAR)                                                                                \
  template <bool ETI_SPEC_AVAIL>                                                                                       \
  struct SYRK<Kokkos::SYCL,                                                                                            \
              Kokkos::View<const SCALAR**, Kokkos::LayoutLeft, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
              Kokkos::View<SCALAR**, Kokkos::LayoutLeft, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true, \
              ETI_SPEC_AVAIL> {                                                                                        \
    using AViewType =                                                                                                  \
        Kokkos::View<const SCALAR**, Kokkos::LayoutLeft, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;      \
    using CViewType =                                                                                                  \
        Kokkos::View<SCALAR**, Kokkos::LayoutLeft, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;            \
    using onemkl_scalar = typename kokkos_to_std_type_map<SCALAR, KokkosKernels::ArithTraits<SCALAR>::is_complex>::type; \
                                                                                                                       \
    static void syrk(const Kokkos::SYCL& space, const char uplo[], const char trans[],                                \
                     typename CViewType::const_value_type& alpha, const AViewType& A,                                 \
                     typename CViewType::const_value_type& beta, const CViewType& C) {                                \
      Kokkos::Profiling::pushRegion("KokkosBlas::syrk[TPL_ONEMKL," #SCALAR "]");                                       \
      const bool not_trans = (trans[0] == 'N') || (trans[0] == 'n');                                                   \
      const std::int64_t N = C.extent(0);                                                                              \
      const std::int64_t K = not_trans ? A.extent(1) : A.extent(0);                                                    \
                                                                                                                       \
      const std::int64_t AST = A.stride(1), LDA = (AST == 0) ? 1 : AST;                                                \
      const std::int64_t CST = C.stride(1), LDC = (CST == 0) ? 1 : CST;                                                \
                                                                                                                       \
      oneapi::mkl::blas::column_major::syrk(                                                                           \
          space.sycl_queue(), uplo_mode_kk_to_onemkl(uplo),                                                            \
          not_trans ? oneapi::mkl::transpose::nontrans : oneapi::mkl::transpose::trans, N, K,                          \
          kokkos_to_onemkl_scalar(alpha), reinterpret_cast<const onemkl_scalar*>(A.data()), LDA,                       \
          kokkos_to_onemkl_scalar(beta), reinterpret_cast<onemkl_scalar*>(C.data()), LDC);                             \
      Kokkos::Profiling::popRegion();                                                                                  \
    }                                                                                                                  \
  };

KOKKOSBLAS3_SYRK_ONEMKL(double)
KOKKOSBLAS3_SYRK_ONEMKL(float)
KOKKOSBLAS3_SYRK_ONEMKL(Kokkos::complex<double>)
KOKKOSBLAS3_SYRK_ONEMKL(Kokkos::complex<float>)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_MKL && KOKKOS_ENABLE_SYCL

#endif  // KOKKOSBLAS3_SYRK_TPL_SPEC_DECL_HPP_
