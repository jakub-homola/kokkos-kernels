// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBLAS3_SYMM_TPL_SPEC_DECL_HPP_
#define KOKKOSBLAS3_SYMM_TPL_SPEC_DECL_HPP_

// cuBLAS
#ifdef KOKKOSKERNELS_ENABLE_TPL_CUBLAS
#include <KokkosBlas_tpl_spec.hpp>

namespace KokkosBlas {
namespace Impl {

// Only LayoutLeft is supported
#define KOKKOSBLAS3_SYMM_CUBLAS(SCALAR_TYPE, CUDA_SCALAR_TYPE, CUBLAS_FN)                                                 \
  template <bool ETI_SPEC_AVAIL>                                                                                         \
  struct SYMM<                                                                                                           \
      Kokkos::Cuda,                                                                                                      \
      Kokkos::View<const SCALAR_TYPE**, Kokkos::LayoutLeft, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,     \
      Kokkos::View<const SCALAR_TYPE**, Kokkos::LayoutLeft, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,     \
      Kokkos::View<SCALAR_TYPE**, Kokkos::LayoutLeft, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true,     \
      ETI_SPEC_AVAIL> {                                                                                                  \
    using SCALAR = SCALAR_TYPE;                                                                                          \
    using AViewType =                                                                                                    \
        Kokkos::View<const SCALAR**, Kokkos::LayoutLeft, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;        \
    using BViewType =                                                                                                    \
        Kokkos::View<const SCALAR**, Kokkos::LayoutLeft, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;        \
    using CViewType =                                                                                                    \
        Kokkos::View<SCALAR**, Kokkos::LayoutLeft, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;              \
                                                                                                                         \
    static void symm(const Kokkos::Cuda& space, const char side[], const char uplo[],                                   \
                     typename CViewType::const_value_type& alpha, const AViewType& A, const BViewType& B,               \
                     typename CViewType::const_value_type& beta, const CViewType& C) {                                  \
      Kokkos::Profiling::pushRegion("KokkosBlas::symm[TPL_CUBLAS," #SCALAR_TYPE "]");                                    \
      const int M = static_cast<int>(C.extent(0));                                                                       \
      const int N = static_cast<int>(C.extent(1));                                                                       \
                                                                                                                         \
      const int AST = A.stride(1), LDA = (AST == 0) ? 1 : AST;                                                           \
      const int BST = B.stride(1), LDB = (BST == 0) ? 1 : BST;                                                           \
      const int CST = C.stride(1), LDC = (CST == 0) ? 1 : CST;                                                           \
                                                                                                                         \
      const cublasSideMode_t side_ = side_mode_kk_to_cublas(side);                                                       \
      const cublasFillMode_t uplo_ = uplo_mode_kk_to_cublas(uplo);                                                       \
                                                                                                                         \
      KokkosBlas::Impl::CudaBlasSingleton& s = KokkosBlas::Impl::CudaBlasSingleton::singleton();                         \
      KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, space.cuda_stream()));                                  \
      KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(CUBLAS_FN(s.handle, side_, uplo_, M, N,                                           \
                                                 reinterpret_cast<const CUDA_SCALAR_TYPE*>(&alpha),                      \
                                                 reinterpret_cast<const CUDA_SCALAR_TYPE*>(A.data()), LDA,               \
                                                 reinterpret_cast<const CUDA_SCALAR_TYPE*>(B.data()), LDB,               \
                                                 reinterpret_cast<const CUDA_SCALAR_TYPE*>(&beta),                       \
                                                 reinterpret_cast<CUDA_SCALAR_TYPE*>(C.data()), LDC));                   \
      KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, NULL));                                                 \
      Kokkos::Profiling::popRegion();                                                                                    \
    }                                                                                                                    \
  };

KOKKOSBLAS3_SYMM_CUBLAS(double, double, cublasDsymm)
KOKKOSBLAS3_SYMM_CUBLAS(float, float, cublasSsymm)
KOKKOSBLAS3_SYMM_CUBLAS(Kokkos::complex<double>, cuDoubleComplex, cublasZsymm)
KOKKOSBLAS3_SYMM_CUBLAS(Kokkos::complex<float>, cuComplex, cublasCsymm)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_CUBLAS

// rocBLAS
#ifdef KOKKOSKERNELS_ENABLE_TPL_ROCBLAS
#include <KokkosBlas_tpl_spec.hpp>

namespace KokkosBlas {
namespace Impl {

// Only LayoutLeft is supported
#define KOKKOSBLAS3_SYMM_ROCBLAS(SCALAR_TYPE, ROCBLAS_SCALAR_TYPE, ROCBLAS_FN)                                             \
  template <bool ETI_SPEC_AVAIL>                                                                                          \
  struct SYMM<                                                                                                            \
      Kokkos::HIP,                                                                                                        \
      Kokkos::View<const SCALAR_TYPE**, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,       \
      Kokkos::View<const SCALAR_TYPE**, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,       \
      Kokkos::View<SCALAR_TYPE**, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true,       \
      ETI_SPEC_AVAIL> {                                                                                                   \
    using SCALAR = SCALAR_TYPE;                                                                                           \
    using AViewType =                                                                                                     \
        Kokkos::View<const SCALAR**, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;          \
    using BViewType =                                                                                                     \
        Kokkos::View<const SCALAR**, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;          \
    using CViewType = Kokkos::View<SCALAR**, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >; \
                                                                                                                          \
    static void symm(const Kokkos::HIP& space, const char side[], const char uplo[],                                     \
                     typename CViewType::const_value_type& alpha, const AViewType& A, const BViewType& B,                \
                     typename CViewType::const_value_type& beta, const CViewType& C) {                                   \
      Kokkos::Profiling::pushRegion("KokkosBlas::symm[TPL_ROCBLAS," #SCALAR_TYPE "]");                                    \
      const int M = static_cast<int>(C.extent(0));                                                                        \
      const int N = static_cast<int>(C.extent(1));                                                                        \
                                                                                                                          \
      const int AST = A.stride(1), LDA = (AST == 0) ? 1 : AST;                                                            \
      const int BST = B.stride(1), LDB = (BST == 0) ? 1 : BST;                                                            \
      const int CST = C.stride(1), LDC = (CST == 0) ? 1 : CST;                                                            \
                                                                                                                          \
      const rocblas_side side_ = side_mode_kk_to_rocblas(side);                                                           \
      const rocblas_fill uplo_ = uplo_mode_kk_to_rocblas(uplo);                                                           \
                                                                                                                          \
      KokkosBlas::Impl::RocBlasSingleton& s = KokkosBlas::Impl::RocBlasSingleton::singleton();                            \
      KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_set_stream(s.handle, space.hip_stream()));                                \
      KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(ROCBLAS_FN(s.handle, side_, uplo_, M, N,                                          \
                                                   reinterpret_cast<const ROCBLAS_SCALAR_TYPE*>(&alpha),                  \
                                                   reinterpret_cast<const ROCBLAS_SCALAR_TYPE*>(A.data()), LDA,           \
                                                   reinterpret_cast<const ROCBLAS_SCALAR_TYPE*>(B.data()), LDB,           \
                                                   reinterpret_cast<const ROCBLAS_SCALAR_TYPE*>(&beta),                   \
                                                   reinterpret_cast<ROCBLAS_SCALAR_TYPE*>(C.data()), LDC));               \
      KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_set_stream(s.handle, NULL));                                              \
      Kokkos::Profiling::popRegion();                                                                                     \
    }                                                                                                                     \
  };

KOKKOSBLAS3_SYMM_ROCBLAS(double, double, rocblas_dsymm)
KOKKOSBLAS3_SYMM_ROCBLAS(float, float, rocblas_ssymm)
KOKKOSBLAS3_SYMM_ROCBLAS(Kokkos::complex<double>, rocblas_double_complex, rocblas_zsymm)
KOKKOSBLAS3_SYMM_ROCBLAS(Kokkos::complex<float>, rocblas_float_complex, rocblas_csymm)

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
#define KOKKOSBLAS3_SYMM_ONEMKL(SCALAR)                                                                                \
  template <bool ETI_SPEC_AVAIL>                                                                                       \
  struct SYMM<Kokkos::SYCL,                                                                                            \
              Kokkos::View<const SCALAR**, Kokkos::LayoutLeft, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
              Kokkos::View<const SCALAR**, Kokkos::LayoutLeft, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
              Kokkos::View<SCALAR**, Kokkos::LayoutLeft, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true, \
              ETI_SPEC_AVAIL> {                                                                                        \
    using AViewType =                                                                                                  \
        Kokkos::View<const SCALAR**, Kokkos::LayoutLeft, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;      \
    using BViewType =                                                                                                  \
        Kokkos::View<const SCALAR**, Kokkos::LayoutLeft, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;      \
    using CViewType =                                                                                                  \
        Kokkos::View<SCALAR**, Kokkos::LayoutLeft, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;            \
    using onemkl_scalar = typename kokkos_to_std_type_map<SCALAR, KokkosKernels::ArithTraits<SCALAR>::is_complex>::type; \
                                                                                                                       \
    static void symm(const Kokkos::SYCL& space, const char side[], const char uplo[],                                 \
                     typename CViewType::const_value_type& alpha, const AViewType& A, const BViewType& B,             \
                     typename CViewType::const_value_type& beta, const CViewType& C) {                                \
      Kokkos::Profiling::pushRegion("KokkosBlas::symm[TPL_ONEMKL," #SCALAR "]");                                       \
      const std::int64_t M = C.extent(0);                                                                              \
      const std::int64_t N = C.extent(1);                                                                              \
                                                                                                                       \
      const std::int64_t AST = A.stride(1), LDA = (AST == 0) ? 1 : AST;                                                \
      const std::int64_t BST = B.stride(1), LDB = (BST == 0) ? 1 : BST;                                                \
      const std::int64_t CST = C.stride(1), LDC = (CST == 0) ? 1 : CST;                                                \
                                                                                                                       \
      oneapi::mkl::blas::column_major::symm(                                                                           \
          space.sycl_queue(), side_mode_kk_to_onemkl(side), uplo_mode_kk_to_onemkl(uplo), M, N,                        \
          kokkos_to_onemkl_scalar(alpha), reinterpret_cast<const onemkl_scalar*>(A.data()), LDA,                       \
          reinterpret_cast<const onemkl_scalar*>(B.data()), LDB, kokkos_to_onemkl_scalar(beta),                        \
          reinterpret_cast<onemkl_scalar*>(C.data()), LDC);                                                            \
      Kokkos::Profiling::popRegion();                                                                                  \
    }                                                                                                                  \
  };

KOKKOSBLAS3_SYMM_ONEMKL(double)
KOKKOSBLAS3_SYMM_ONEMKL(float)
KOKKOSBLAS3_SYMM_ONEMKL(Kokkos::complex<double>)
KOKKOSBLAS3_SYMM_ONEMKL(Kokkos::complex<float>)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_MKL && KOKKOS_ENABLE_SYCL

#endif  // KOKKOSBLAS3_SYMM_TPL_SPEC_DECL_HPP_
