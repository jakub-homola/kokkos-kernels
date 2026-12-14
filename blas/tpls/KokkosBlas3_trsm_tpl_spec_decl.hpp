// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBLAS3_TRSM_TPL_SPEC_DECL_HPP_
#define KOKKOSBLAS3_TRSM_TPL_SPEC_DECL_HPP_

#ifdef KOKKOSKERNELS_ENABLE_TPL_BLAS
#include "KokkosBlas_Host_tpl.hpp"

namespace KokkosBlas {
namespace Impl {

#define KOKKOSBLAS3_DTRSM_BLAS(LAYOUTA, LAYOUTB)                                                                     \
  template <typename ExecSpace, bool ETI_SPEC_AVAIL>                                                                 \
    requires(std::is_same_v<typename ExecSpace::memory_space, Kokkos::HostSpace>)                                    \
  struct TRSM<ExecSpace, Kokkos::View<const double**, LAYOUTA, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
              Kokkos::View<double**, LAYOUTB, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true,            \
              ETI_SPEC_AVAIL> {                                                                                      \
    using SCALAR    = double;                                                                                        \
    using AViewType = Kokkos::View<const SCALAR**, LAYOUTA, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;    \
    using BViewType = Kokkos::View<SCALAR**, LAYOUTB, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;          \
                                                                                                                     \
    static void trsm(const ExecSpace& /*space*/, const char side[], const char uplo[], const char trans[],           \
                     const char diag[], typename BViewType::const_value_type& alpha, const AViewType& A,             \
                     const BViewType& B) {                                                                           \
      Kokkos::Profiling::pushRegion("KokkosBlas::trsm[TPL_BLAS,double]");                                            \
      const int M = static_cast<int>(B.extent(0));                                                                   \
      const int N = static_cast<int>(B.extent(1));                                                                   \
                                                                                                                     \
      bool A_is_ll = std::is_same<Kokkos::LayoutLeft, LAYOUTA>::value;                                               \
      bool B_is_ll = std::is_same<Kokkos::LayoutLeft, LAYOUTB>::value;                                               \
                                                                                                                     \
      const int AST = A_is_ll ? A.stride(1) : A.stride(0), LDA = (AST == 0) ? 1 : AST;                               \
      const int BST = B_is_ll ? B.stride(1) : B.stride(0), LDB = (BST == 0) ? 1 : BST;                               \
                                                                                                                     \
      char side_;                                                                                                    \
      char uplo_;                                                                                                    \
                                                                                                                     \
      if (A_is_ll) {                                                                                                 \
        if ((side[0] == 'L') || (side[0] == 'l'))                                                                    \
          side_ = 'L';                                                                                               \
        else                                                                                                         \
          side_ = 'R';                                                                                               \
        if ((uplo[0] == 'L') || (uplo[0] == 'l'))                                                                    \
          uplo_ = 'L';                                                                                               \
        else                                                                                                         \
          uplo_ = 'U';                                                                                               \
      } else {                                                                                                       \
        if ((side[0] == 'L') || (side[0] == 'l'))                                                                    \
          side_ = 'R';                                                                                               \
        else                                                                                                         \
          side_ = 'L';                                                                                               \
        if ((uplo[0] == 'L') || (uplo[0] == 'l'))                                                                    \
          uplo_ = 'U';                                                                                               \
        else                                                                                                         \
          uplo_ = 'L';                                                                                               \
      }                                                                                                              \
                                                                                                                     \
      if (A_is_ll)                                                                                                   \
        HostBlas<double>::trsm(side_, uplo_, trans[0], diag[0], M, N, alpha, A.data(), LDA, B.data(), LDB);          \
      else                                                                                                           \
        HostBlas<double>::trsm(side_, uplo_, trans[0], diag[0], N, M, alpha, A.data(), LDA, B.data(), LDB);          \
      Kokkos::Profiling::popRegion();                                                                                \
    }                                                                                                                \
  };

#define KOKKOSBLAS3_STRSM_BLAS(LAYOUTA, LAYOUTB)                                                                    \
  template <typename ExecSpace, bool ETI_SPEC_AVAIL>                                                                \
    requires(std::is_same_v<typename ExecSpace::memory_space, Kokkos::HostSpace>)                                   \
  struct TRSM<ExecSpace, Kokkos::View<const float**, LAYOUTA, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
              Kokkos::View<float**, LAYOUTB, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true,            \
              ETI_SPEC_AVAIL> {                                                                                     \
    using SCALAR    = float;                                                                                        \
    using AViewType = Kokkos::View<const SCALAR**, LAYOUTA, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;   \
    using BViewType = Kokkos::View<SCALAR**, LAYOUTB, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;         \
                                                                                                                    \
    static void trsm(const ExecSpace& /*space*/, const char side[], const char uplo[], const char trans[],          \
                     const char diag[], typename BViewType::const_value_type& alpha, const AViewType& A,            \
                     const BViewType& B) {                                                                          \
      Kokkos::Profiling::pushRegion("KokkosBlas::trsm[TPL_BLAS,float]");                                            \
      const int M = static_cast<int>(B.extent(0));                                                                  \
      const int N = static_cast<int>(B.extent(1));                                                                  \
                                                                                                                    \
      bool A_is_ll = std::is_same<Kokkos::LayoutLeft, LAYOUTA>::value;                                              \
      bool B_is_ll = std::is_same<Kokkos::LayoutLeft, LAYOUTB>::value;                                              \
                                                                                                                    \
      const int AST = A_is_ll ? A.stride(1) : A.stride(0), LDA = (AST == 0) ? 1 : AST;                              \
      const int BST = B_is_ll ? B.stride(1) : B.stride(0), LDB = (BST == 0) ? 1 : BST;                              \
                                                                                                                    \
      char side_;                                                                                                   \
      char uplo_;                                                                                                   \
                                                                                                                    \
      if (A_is_ll) {                                                                                                \
        if ((side[0] == 'L') || (side[0] == 'l'))                                                                   \
          side_ = 'L';                                                                                              \
        else                                                                                                        \
          side_ = 'R';                                                                                              \
        if ((uplo[0] == 'L') || (uplo[0] == 'l'))                                                                   \
          uplo_ = 'L';                                                                                              \
        else                                                                                                        \
          uplo_ = 'U';                                                                                              \
      } else {                                                                                                      \
        if ((side[0] == 'L') || (side[0] == 'l'))                                                                   \
          side_ = 'R';                                                                                              \
        else                                                                                                        \
          side_ = 'L';                                                                                              \
        if ((uplo[0] == 'L') || (uplo[0] == 'l'))                                                                   \
          uplo_ = 'U';                                                                                              \
        else                                                                                                        \
          uplo_ = 'L';                                                                                              \
      }                                                                                                             \
                                                                                                                    \
      if (A_is_ll)                                                                                                  \
        HostBlas<float>::trsm(side_, uplo_, trans[0], diag[0], M, N, alpha, A.data(), LDA, B.data(), LDB);          \
      else                                                                                                          \
        HostBlas<float>::trsm(side_, uplo_, trans[0], diag[0], N, M, alpha, A.data(), LDA, B.data(), LDB);          \
      Kokkos::Profiling::popRegion();                                                                               \
    }                                                                                                               \
  };

#define KOKKOSBLAS3_ZTRSM_BLAS(LAYOUTA, LAYOUTB)                                                                   \
  template <typename ExecSpace, bool ETI_SPEC_AVAIL>                                                               \
    requires(std::is_same_v<typename ExecSpace::memory_space, Kokkos::HostSpace>)                                  \
  struct TRSM<                                                                                                     \
      ExecSpace,                                                                                                   \
      Kokkos::View<const Kokkos::complex<double>**, LAYOUTA, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<Kokkos::complex<double>**, LAYOUTB, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true, \
      ETI_SPEC_AVAIL> {                                                                                            \
    using SCALAR    = Kokkos::complex<double>;                                                                     \
    using AViewType = Kokkos::View<const SCALAR**, LAYOUTA, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;  \
    using BViewType = Kokkos::View<SCALAR**, LAYOUTB, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;        \
                                                                                                                   \
    static void trsm(const ExecSpace& /*space*/, const char side[], const char uplo[], const char trans[],         \
                     const char diag[], typename BViewType::const_value_type& alpha, const AViewType& A,           \
                     const BViewType& B) {                                                                         \
      Kokkos::Profiling::pushRegion("KokkosBlas::trsm[TPL_BLAS,complex<double>]");                                 \
      const int M = static_cast<int>(B.extent(0));                                                                 \
      const int N = static_cast<int>(B.extent(1));                                                                 \
                                                                                                                   \
      bool A_is_ll = std::is_same<Kokkos::LayoutLeft, LAYOUTA>::value;                                             \
      bool B_is_ll = std::is_same<Kokkos::LayoutLeft, LAYOUTB>::value;                                             \
                                                                                                                   \
      const int AST = A_is_ll ? A.stride(1) : A.stride(0), LDA = (AST == 0) ? 1 : AST;                             \
      const int BST = B_is_ll ? B.stride(1) : B.stride(0), LDB = (BST == 0) ? 1 : BST;                             \
                                                                                                                   \
      char side_;                                                                                                  \
      char uplo_;                                                                                                  \
                                                                                                                   \
      if (A_is_ll) {                                                                                               \
        if ((side[0] == 'L') || (side[0] == 'l'))                                                                  \
          side_ = 'L';                                                                                             \
        else                                                                                                       \
          side_ = 'R';                                                                                             \
        if ((uplo[0] == 'L') || (uplo[0] == 'l'))                                                                  \
          uplo_ = 'L';                                                                                             \
        else                                                                                                       \
          uplo_ = 'U';                                                                                             \
      } else {                                                                                                     \
        if ((side[0] == 'L') || (side[0] == 'l'))                                                                  \
          side_ = 'R';                                                                                             \
        else                                                                                                       \
          side_ = 'L';                                                                                             \
        if ((uplo[0] == 'L') || (uplo[0] == 'l'))                                                                  \
          uplo_ = 'U';                                                                                             \
        else                                                                                                       \
          uplo_ = 'L';                                                                                             \
      }                                                                                                            \
                                                                                                                   \
      const std::complex<double> alpha_val = alpha;                                                                \
      if (A_is_ll)                                                                                                 \
        HostBlas<std::complex<double> >::trsm(side_, uplo_, trans[0], diag[0], M, N, alpha_val,                    \
                                              reinterpret_cast<const std::complex<double>*>(A.data()), LDA,        \
                                              reinterpret_cast<std::complex<double>*>(B.data()), LDB);             \
      else                                                                                                         \
        HostBlas<std::complex<double> >::trsm(side_, uplo_, trans[0], diag[0], N, M, alpha_val,                    \
                                              reinterpret_cast<const std::complex<double>*>(A.data()), LDA,        \
                                              reinterpret_cast<std::complex<double>*>(B.data()), LDB);             \
      Kokkos::Profiling::popRegion();                                                                              \
    }                                                                                                              \
  };

#define KOKKOSBLAS3_CTRSM_BLAS(LAYOUTA, LAYOUTB)                                                                  \
  template <typename ExecSpace, bool ETI_SPEC_AVAIL>                                                              \
    requires(std::is_same_v<typename ExecSpace::memory_space, Kokkos::HostSpace>)                                 \
  struct TRSM<                                                                                                    \
      ExecSpace,                                                                                                  \
      Kokkos::View<const Kokkos::complex<float>**, LAYOUTA, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<Kokkos::complex<float>**, LAYOUTB, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true, \
      ETI_SPEC_AVAIL> {                                                                                           \
    using SCALAR    = Kokkos::complex<float>;                                                                     \
    using AViewType = Kokkos::View<const SCALAR**, LAYOUTA, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >; \
    using BViewType = Kokkos::View<SCALAR**, LAYOUTB, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;       \
                                                                                                                  \
    static void trsm(const ExecSpace& /*space*/, const char side[], const char uplo[], const char trans[],        \
                     const char diag[], typename BViewType::const_value_type& alpha, const AViewType& A,          \
                     const BViewType& B) {                                                                        \
      Kokkos::Profiling::pushRegion("KokkosBlas::trsm[TPL_BLAS,complex<float>]");                                 \
      const int M = static_cast<int>(B.extent(0));                                                                \
      const int N = static_cast<int>(B.extent(1));                                                                \
                                                                                                                  \
      bool A_is_ll = std::is_same<Kokkos::LayoutLeft, LAYOUTA>::value;                                            \
      bool B_is_ll = std::is_same<Kokkos::LayoutLeft, LAYOUTB>::value;                                            \
                                                                                                                  \
      const int AST = A_is_ll ? A.stride(1) : A.stride(0), LDA = (AST == 0) ? 1 : AST;                            \
      const int BST = B_is_ll ? B.stride(1) : B.stride(0), LDB = (BST == 0) ? 1 : BST;                            \
                                                                                                                  \
      char side_;                                                                                                 \
      char uplo_;                                                                                                 \
                                                                                                                  \
      if (A_is_ll) {                                                                                              \
        if ((side[0] == 'L') || (side[0] == 'l'))                                                                 \
          side_ = 'L';                                                                                            \
        else                                                                                                      \
          side_ = 'R';                                                                                            \
        if ((uplo[0] == 'L') || (uplo[0] == 'l'))                                                                 \
          uplo_ = 'L';                                                                                            \
        else                                                                                                      \
          uplo_ = 'U';                                                                                            \
      } else {                                                                                                    \
        if ((side[0] == 'L') || (side[0] == 'l'))                                                                 \
          side_ = 'R';                                                                                            \
        else                                                                                                      \
          side_ = 'L';                                                                                            \
        if ((uplo[0] == 'L') || (uplo[0] == 'l'))                                                                 \
          uplo_ = 'U';                                                                                            \
        else                                                                                                      \
          uplo_ = 'L';                                                                                            \
      }                                                                                                           \
                                                                                                                  \
      const std::complex<float> alpha_val = alpha;                                                                \
      if (A_is_ll)                                                                                                \
        HostBlas<std::complex<float> >::trsm(side_, uplo_, trans[0], diag[0], M, N, alpha_val,                    \
                                             reinterpret_cast<const std::complex<float>*>(A.data()), LDA,         \
                                             reinterpret_cast<std::complex<float>*>(B.data()), LDB);              \
      else                                                                                                        \
        HostBlas<std::complex<float> >::trsm(side_, uplo_, trans[0], diag[0], N, M, alpha_val,                    \
                                             reinterpret_cast<const std::complex<float>*>(A.data()), LDA,         \
                                             reinterpret_cast<std::complex<float>*>(B.data()), LDB);              \
      Kokkos::Profiling::popRegion();                                                                             \
    }                                                                                                             \
  };

KOKKOSBLAS3_DTRSM_BLAS(Kokkos::LayoutLeft, Kokkos::LayoutLeft)
KOKKOSBLAS3_DTRSM_BLAS(Kokkos::LayoutRight, Kokkos::LayoutRight)

KOKKOSBLAS3_STRSM_BLAS(Kokkos::LayoutLeft, Kokkos::LayoutLeft)
KOKKOSBLAS3_STRSM_BLAS(Kokkos::LayoutRight, Kokkos::LayoutRight)

KOKKOSBLAS3_ZTRSM_BLAS(Kokkos::LayoutLeft, Kokkos::LayoutLeft)
KOKKOSBLAS3_ZTRSM_BLAS(Kokkos::LayoutRight, Kokkos::LayoutRight)

KOKKOSBLAS3_CTRSM_BLAS(Kokkos::LayoutLeft, Kokkos::LayoutLeft)
KOKKOSBLAS3_CTRSM_BLAS(Kokkos::LayoutRight, Kokkos::LayoutRight)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_BLAS

// cuBLAS
#ifdef KOKKOSKERNELS_ENABLE_TPL_CUBLAS
#include <KokkosBlas_tpl_spec.hpp>

namespace KokkosBlas {
namespace Impl {

#define KOKKOSBLAS3_DTRSM_CUBLAS(LAYOUTA, LAYOUTB)                                                                     \
  template <bool ETI_SPEC_AVAIL>                                                                                       \
  struct TRSM<                                                                                                         \
      Kokkos::Cuda, Kokkos::View<const double**, LAYOUTA, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,     \
      Kokkos::View<double**, LAYOUTB, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true, ETI_SPEC_AVAIL> { \
    using SCALAR    = double;                                                                                          \
    using AViewType = Kokkos::View<const SCALAR**, LAYOUTA, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;   \
    using BViewType = Kokkos::View<SCALAR**, LAYOUTB, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;         \
                                                                                                                       \
    static void trsm(const Kokkos::Cuda& space, const char side[], const char uplo[], const char trans[],              \
                     const char diag[], typename BViewType::const_value_type& alpha, const AViewType& A,               \
                     const BViewType& B) {                                                                             \
      Kokkos::Profiling::pushRegion("KokkosBlas::trsm[TPL_CUBLAS,double]");                                            \
      const int M = static_cast<int>(B.extent(0));                                                                     \
      const int N = static_cast<int>(B.extent(1));                                                                     \
                                                                                                                       \
      bool A_is_ll = std::is_same<Kokkos::LayoutLeft, LAYOUTA>::value;                                                 \
      bool B_is_ll = std::is_same<Kokkos::LayoutLeft, LAYOUTB>::value;                                                 \
                                                                                                                       \
      const int AST = A_is_ll ? A.stride(1) : A.stride(0), LDA = (AST == 0) ? 1 : AST;                                 \
      const int BST = B_is_ll ? B.stride(1) : B.stride(0), LDB = (BST == 0) ? 1 : BST;                                 \
                                                                                                                       \
      cublasSideMode_t side_;                                                                                          \
      cublasFillMode_t uplo_;                                                                                          \
      cublasOperation_t trans_;                                                                                        \
      cublasDiagType_t diag_;                                                                                          \
                                                                                                                       \
      if (A_is_ll) {                                                                                                   \
        if ((side[0] == 'L') || (side[0] == 'l'))                                                                      \
          side_ = CUBLAS_SIDE_LEFT;                                                                                    \
        else                                                                                                           \
          side_ = CUBLAS_SIDE_RIGHT;                                                                                   \
        if ((uplo[0] == 'L') || (uplo[0] == 'l'))                                                                      \
          uplo_ = CUBLAS_FILL_MODE_LOWER;                                                                              \
        else                                                                                                           \
          uplo_ = CUBLAS_FILL_MODE_UPPER;                                                                              \
      } else {                                                                                                         \
        if ((side[0] == 'L') || (side[0] == 'l'))                                                                      \
          side_ = CUBLAS_SIDE_RIGHT;                                                                                   \
        else                                                                                                           \
          side_ = CUBLAS_SIDE_LEFT;                                                                                    \
        if ((uplo[0] == 'L') || (uplo[0] == 'l'))                                                                      \
          uplo_ = CUBLAS_FILL_MODE_UPPER;                                                                              \
        else                                                                                                           \
          uplo_ = CUBLAS_FILL_MODE_LOWER;                                                                              \
      }                                                                                                                \
                                                                                                                       \
      if ((trans[0] == 'N') || (trans[0] == 'n'))                                                                      \
        trans_ = CUBLAS_OP_N;                                                                                          \
      else if ((trans[0] == 'T') || (trans[0] == 't'))                                                                 \
        trans_ = CUBLAS_OP_T;                                                                                          \
      else                                                                                                             \
        trans_ = CUBLAS_OP_C;                                                                                          \
      if ((diag[0] == 'U') || (diag[0] == 'u'))                                                                        \
        diag_ = CUBLAS_DIAG_UNIT;                                                                                      \
      else                                                                                                             \
        diag_ = CUBLAS_DIAG_NON_UNIT;                                                                                  \
                                                                                                                       \
      KokkosBlas::Impl::CudaBlasSingleton& s = KokkosBlas::Impl::CudaBlasSingleton::singleton();                       \
      KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, space.cuda_stream()));                                \
      if (A_is_ll) {                                                                                                   \
        KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(                                                                              \
            cublasDtrsm(s.handle, side_, uplo_, trans_, diag_, M, N, &alpha, A.data(), LDA, B.data(), LDB));           \
      } else {                                                                                                         \
        KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(                                                                              \
            cublasDtrsm(s.handle, side_, uplo_, trans_, diag_, N, M, &alpha, A.data(), LDA, B.data(), LDB));           \
      }                                                                                                                \
      KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, NULL));                                               \
      Kokkos::Profiling::popRegion();                                                                                  \
    }                                                                                                                  \
  };

#define KOKKOSBLAS3_STRSM_CUBLAS(LAYOUTA, LAYOUTB)                                                                    \
  template <bool ETI_SPEC_AVAIL>                                                                                      \
  struct TRSM<                                                                                                        \
      Kokkos::Cuda, Kokkos::View<const float**, LAYOUTA, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,     \
      Kokkos::View<float**, LAYOUTB, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true, ETI_SPEC_AVAIL> { \
    using SCALAR    = float;                                                                                          \
    using AViewType = Kokkos::View<const SCALAR**, LAYOUTA, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;  \
    using BViewType = Kokkos::View<SCALAR**, LAYOUTB, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;        \
                                                                                                                      \
    static void trsm(const Kokkos::Cuda& space, const char side[], const char uplo[], const char trans[],             \
                     const char diag[], typename BViewType::const_value_type& alpha, const AViewType& A,              \
                     const BViewType& B) {                                                                            \
      Kokkos::Profiling::pushRegion("KokkosBlas::trsm[TPL_CUBLAS,float]");                                            \
      const int M = static_cast<int>(B.extent(0));                                                                    \
      const int N = static_cast<int>(B.extent(1));                                                                    \
                                                                                                                      \
      bool A_is_ll = std::is_same<Kokkos::LayoutLeft, LAYOUTA>::value;                                                \
      bool B_is_ll = std::is_same<Kokkos::LayoutLeft, LAYOUTB>::value;                                                \
                                                                                                                      \
      const int AST = A_is_ll ? A.stride(1) : A.stride(0), LDA = (AST == 0) ? 1 : AST;                                \
      const int BST = B_is_ll ? B.stride(1) : B.stride(0), LDB = (BST == 0) ? 1 : BST;                                \
                                                                                                                      \
      cublasSideMode_t side_;                                                                                         \
      cublasFillMode_t uplo_;                                                                                         \
      cublasOperation_t trans_;                                                                                       \
      cublasDiagType_t diag_;                                                                                         \
                                                                                                                      \
      if (A_is_ll) {                                                                                                  \
        if ((side[0] == 'L') || (side[0] == 'l'))                                                                     \
          side_ = CUBLAS_SIDE_LEFT;                                                                                   \
        else                                                                                                          \
          side_ = CUBLAS_SIDE_RIGHT;                                                                                  \
        if ((uplo[0] == 'L') || (uplo[0] == 'l'))                                                                     \
          uplo_ = CUBLAS_FILL_MODE_LOWER;                                                                             \
        else                                                                                                          \
          uplo_ = CUBLAS_FILL_MODE_UPPER;                                                                             \
      } else {                                                                                                        \
        if ((side[0] == 'L') || (side[0] == 'l'))                                                                     \
          side_ = CUBLAS_SIDE_RIGHT;                                                                                  \
        else                                                                                                          \
          side_ = CUBLAS_SIDE_LEFT;                                                                                   \
        if ((uplo[0] == 'L') || (uplo[0] == 'l'))                                                                     \
          uplo_ = CUBLAS_FILL_MODE_UPPER;                                                                             \
        else                                                                                                          \
          uplo_ = CUBLAS_FILL_MODE_LOWER;                                                                             \
      }                                                                                                               \
                                                                                                                      \
      if ((trans[0] == 'N') || (trans[0] == 'n'))                                                                     \
        trans_ = CUBLAS_OP_N;                                                                                         \
      else if ((trans[0] == 'T') || (trans[0] == 't'))                                                                \
        trans_ = CUBLAS_OP_T;                                                                                         \
      else                                                                                                            \
        trans_ = CUBLAS_OP_C;                                                                                         \
      if ((diag[0] == 'U') || (diag[0] == 'u'))                                                                       \
        diag_ = CUBLAS_DIAG_UNIT;                                                                                     \
      else                                                                                                            \
        diag_ = CUBLAS_DIAG_NON_UNIT;                                                                                 \
                                                                                                                      \
      KokkosBlas::Impl::CudaBlasSingleton& s = KokkosBlas::Impl::CudaBlasSingleton::singleton();                      \
      KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, space.cuda_stream()));                               \
      if (A_is_ll) {                                                                                                  \
        KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(                                                                             \
            cublasStrsm(s.handle, side_, uplo_, trans_, diag_, M, N, &alpha, A.data(), LDA, B.data(), LDB));          \
      } else {                                                                                                        \
        KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(                                                                             \
            cublasStrsm(s.handle, side_, uplo_, trans_, diag_, N, M, &alpha, A.data(), LDA, B.data(), LDB));          \
      }                                                                                                               \
      KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, NULL));                                              \
                                                                                                                      \
      Kokkos::Profiling::popRegion();                                                                                 \
    }                                                                                                                 \
  };

#define KOKKOSBLAS3_ZTRSM_CUBLAS(LAYOUTA, LAYOUTB)                                                                    \
  template <bool ETI_SPEC_AVAIL>                                                                                      \
  struct TRSM<                                                                                                        \
      Kokkos::Cuda,                                                                                                   \
      Kokkos::View<const Kokkos::complex<double>**, LAYOUTA, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<Kokkos::complex<double>**, LAYOUTB, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true, \
      ETI_SPEC_AVAIL> {                                                                                               \
    using SCALAR    = Kokkos::complex<double>;                                                                        \
    using AViewType = Kokkos::View<const SCALAR**, LAYOUTA, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;  \
    using BViewType = Kokkos::View<SCALAR**, LAYOUTB, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;        \
                                                                                                                      \
    static void trsm(const Kokkos::Cuda& space, const char side[], const char uplo[], const char trans[],             \
                     const char diag[], typename BViewType::const_value_type& alpha, const AViewType& A,              \
                     const BViewType& B) {                                                                            \
      Kokkos::Profiling::pushRegion("KokkosBlas::trsm[TPL_CUBLAS,complex<double>]");                                  \
      const int M = static_cast<int>(B.extent(0));                                                                    \
      const int N = static_cast<int>(B.extent(1));                                                                    \
                                                                                                                      \
      bool A_is_ll = std::is_same<Kokkos::LayoutLeft, LAYOUTA>::value;                                                \
      bool B_is_ll = std::is_same<Kokkos::LayoutLeft, LAYOUTB>::value;                                                \
                                                                                                                      \
      const int AST = A_is_ll ? A.stride(1) : A.stride(0), LDA = (AST == 0) ? 1 : AST;                                \
      const int BST = B_is_ll ? B.stride(1) : B.stride(0), LDB = (BST == 0) ? 1 : BST;                                \
                                                                                                                      \
      cublasSideMode_t side_;                                                                                         \
      cublasFillMode_t uplo_;                                                                                         \
      cublasOperation_t trans_;                                                                                       \
      cublasDiagType_t diag_;                                                                                         \
                                                                                                                      \
      if (A_is_ll) {                                                                                                  \
        if ((side[0] == 'L') || (side[0] == 'l'))                                                                     \
          side_ = CUBLAS_SIDE_LEFT;                                                                                   \
        else                                                                                                          \
          side_ = CUBLAS_SIDE_RIGHT;                                                                                  \
        if ((uplo[0] == 'L') || (uplo[0] == 'l'))                                                                     \
          uplo_ = CUBLAS_FILL_MODE_LOWER;                                                                             \
        else                                                                                                          \
          uplo_ = CUBLAS_FILL_MODE_UPPER;                                                                             \
      } else {                                                                                                        \
        if ((side[0] == 'L') || (side[0] == 'l'))                                                                     \
          side_ = CUBLAS_SIDE_RIGHT;                                                                                  \
        else                                                                                                          \
          side_ = CUBLAS_SIDE_LEFT;                                                                                   \
        if ((uplo[0] == 'L') || (uplo[0] == 'l'))                                                                     \
          uplo_ = CUBLAS_FILL_MODE_UPPER;                                                                             \
        else                                                                                                          \
          uplo_ = CUBLAS_FILL_MODE_LOWER;                                                                             \
      }                                                                                                               \
                                                                                                                      \
      if ((trans[0] == 'N') || (trans[0] == 'n'))                                                                     \
        trans_ = CUBLAS_OP_N;                                                                                         \
      else if ((trans[0] == 'T') || (trans[0] == 't'))                                                                \
        trans_ = CUBLAS_OP_T;                                                                                         \
      else                                                                                                            \
        trans_ = CUBLAS_OP_C;                                                                                         \
      if ((diag[0] == 'U') || (diag[0] == 'u'))                                                                       \
        diag_ = CUBLAS_DIAG_UNIT;                                                                                     \
      else                                                                                                            \
        diag_ = CUBLAS_DIAG_NON_UNIT;                                                                                 \
                                                                                                                      \
      KokkosBlas::Impl::CudaBlasSingleton& s = KokkosBlas::Impl::CudaBlasSingleton::singleton();                      \
      KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, space.cuda_stream()));                               \
      if (A_is_ll) {                                                                                                  \
        KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasZtrsm(s.handle, side_, uplo_, trans_, diag_, M, N,                     \
                                                     reinterpret_cast<const cuDoubleComplex*>(&alpha),                \
                                                     reinterpret_cast<const cuDoubleComplex*>(A.data()), LDA,         \
                                                     reinterpret_cast<cuDoubleComplex*>(B.data()), LDB));             \
      } else {                                                                                                        \
        KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasZtrsm(s.handle, side_, uplo_, trans_, diag_, N, M,                     \
                                                     reinterpret_cast<const cuDoubleComplex*>(&alpha),                \
                                                     reinterpret_cast<const cuDoubleComplex*>(A.data()), LDA,         \
                                                     reinterpret_cast<cuDoubleComplex*>(B.data()), LDB));             \
      }                                                                                                               \
      KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, NULL));                                              \
                                                                                                                      \
      Kokkos::Profiling::popRegion();                                                                                 \
    }                                                                                                                 \
  };

#define KOKKOSBLAS3_CTRSM_CUBLAS(LAYOUTA, LAYOUTB)                                                                   \
  template <bool ETI_SPEC_AVAIL>                                                                                     \
  struct TRSM<                                                                                                       \
      Kokkos::Cuda,                                                                                                  \
      Kokkos::View<const Kokkos::complex<float>**, LAYOUTA, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<Kokkos::complex<float>**, LAYOUTB, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true, \
      ETI_SPEC_AVAIL> {                                                                                              \
    using SCALAR    = Kokkos::complex<float>;                                                                        \
    using AViewType = Kokkos::View<const SCALAR**, LAYOUTA, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >; \
    using BViewType = Kokkos::View<SCALAR**, LAYOUTB, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;       \
                                                                                                                     \
    static void trsm(const Kokkos::Cuda& space, const char side[], const char uplo[], const char trans[],            \
                     const char diag[], typename BViewType::const_value_type& alpha, const AViewType& A,             \
                     const BViewType& B) {                                                                           \
      Kokkos::Profiling::pushRegion("KokkosBlas::trsm[TPL_CUBLAS,complex<float>]");                                  \
      const int M = static_cast<int>(B.extent(0));                                                                   \
      const int N = static_cast<int>(B.extent(1));                                                                   \
                                                                                                                     \
      bool A_is_ll = std::is_same<Kokkos::LayoutLeft, LAYOUTA>::value;                                               \
      bool B_is_ll = std::is_same<Kokkos::LayoutLeft, LAYOUTB>::value;                                               \
                                                                                                                     \
      const int AST = A_is_ll ? A.stride(1) : A.stride(0), LDA = (AST == 0) ? 1 : AST;                               \
      const int BST = B_is_ll ? B.stride(1) : B.stride(0), LDB = (BST == 0) ? 1 : BST;                               \
                                                                                                                     \
      cublasSideMode_t side_;                                                                                        \
      cublasFillMode_t uplo_;                                                                                        \
      cublasOperation_t trans_;                                                                                      \
      cublasDiagType_t diag_;                                                                                        \
                                                                                                                     \
      if (A_is_ll) {                                                                                                 \
        if ((side[0] == 'L') || (side[0] == 'l'))                                                                    \
          side_ = CUBLAS_SIDE_LEFT;                                                                                  \
        else                                                                                                         \
          side_ = CUBLAS_SIDE_RIGHT;                                                                                 \
        if ((uplo[0] == 'L') || (uplo[0] == 'l'))                                                                    \
          uplo_ = CUBLAS_FILL_MODE_LOWER;                                                                            \
        else                                                                                                         \
          uplo_ = CUBLAS_FILL_MODE_UPPER;                                                                            \
      } else {                                                                                                       \
        if ((side[0] == 'L') || (side[0] == 'l'))                                                                    \
          side_ = CUBLAS_SIDE_RIGHT;                                                                                 \
        else                                                                                                         \
          side_ = CUBLAS_SIDE_LEFT;                                                                                  \
        if ((uplo[0] == 'L') || (uplo[0] == 'l'))                                                                    \
          uplo_ = CUBLAS_FILL_MODE_UPPER;                                                                            \
        else                                                                                                         \
          uplo_ = CUBLAS_FILL_MODE_LOWER;                                                                            \
      }                                                                                                              \
                                                                                                                     \
      if ((trans[0] == 'N') || (trans[0] == 'n'))                                                                    \
        trans_ = CUBLAS_OP_N;                                                                                        \
      else if ((trans[0] == 'T') || (trans[0] == 't'))                                                               \
        trans_ = CUBLAS_OP_T;                                                                                        \
      else                                                                                                           \
        trans_ = CUBLAS_OP_C;                                                                                        \
      if ((diag[0] == 'U') || (diag[0] == 'u'))                                                                      \
        diag_ = CUBLAS_DIAG_UNIT;                                                                                    \
      else                                                                                                           \
        diag_ = CUBLAS_DIAG_NON_UNIT;                                                                                \
                                                                                                                     \
      KokkosBlas::Impl::CudaBlasSingleton& s = KokkosBlas::Impl::CudaBlasSingleton::singleton();                     \
      KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, space.cuda_stream()));                              \
      if (A_is_ll) {                                                                                                 \
        KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasCtrsm(                                                                \
            s.handle, side_, uplo_, trans_, diag_, M, N, reinterpret_cast<const cuComplex*>(&alpha),                 \
            reinterpret_cast<const cuComplex*>(A.data()), LDA, reinterpret_cast<cuComplex*>(B.data()), LDB));        \
      } else {                                                                                                       \
        KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasCtrsm(                                                                \
            s.handle, side_, uplo_, trans_, diag_, N, M, reinterpret_cast<const cuComplex*>(&alpha),                 \
            reinterpret_cast<const cuComplex*>(A.data()), LDA, reinterpret_cast<cuComplex*>(B.data()), LDB));        \
      }                                                                                                              \
      KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, NULL));                                             \
                                                                                                                     \
      Kokkos::Profiling::popRegion();                                                                                \
    }                                                                                                                \
  };

KOKKOSBLAS3_DTRSM_CUBLAS(Kokkos::LayoutLeft, Kokkos::LayoutLeft)
KOKKOSBLAS3_DTRSM_CUBLAS(Kokkos::LayoutRight, Kokkos::LayoutRight)

KOKKOSBLAS3_STRSM_CUBLAS(Kokkos::LayoutLeft, Kokkos::LayoutLeft)
KOKKOSBLAS3_STRSM_CUBLAS(Kokkos::LayoutRight, Kokkos::LayoutRight)

KOKKOSBLAS3_ZTRSM_CUBLAS(Kokkos::LayoutLeft, Kokkos::LayoutLeft)
KOKKOSBLAS3_ZTRSM_CUBLAS(Kokkos::LayoutRight, Kokkos::LayoutRight)

KOKKOSBLAS3_CTRSM_CUBLAS(Kokkos::LayoutLeft, Kokkos::LayoutLeft)
KOKKOSBLAS3_CTRSM_CUBLAS(Kokkos::LayoutRight, Kokkos::LayoutRight)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_CUBLAS

// rocBLAS
#ifdef KOKKOSKERNELS_ENABLE_TPL_ROCBLAS
#include <KokkosBlas_tpl_spec.hpp>

namespace KokkosBlas {
namespace Impl {

// Only LayoutLeft is supported
#define KOKKOSBLAS3_TRSM_ROCBLAS(SCALAR_TYPE, ROCBLAS_SCALAR_TYPE, ROCBLAS_FN)                                             \
  template <bool ETI_SPEC_AVAIL>                                                                                          \
  struct TRSM<                                                                                                            \
      Kokkos::HIP,                                                                                                        \
      Kokkos::View<const SCALAR_TYPE**, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,       \
      Kokkos::View<SCALAR_TYPE**, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true,       \
      ETI_SPEC_AVAIL> {                                                                                                   \
    using SCALAR = SCALAR_TYPE;                                                                                           \
    using AViewType =                                                                                                     \
        Kokkos::View<const SCALAR**, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;          \
    using BViewType = Kokkos::View<SCALAR**, Kokkos::LayoutLeft, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >; \
                                                                                                                          \
    static void trsm(const Kokkos::HIP& space, const char side[], const char uplo[], const char trans[],                 \
                     const char diag[], typename BViewType::const_value_type& alpha, const AViewType& A,                 \
                     const BViewType& B) {                                                                               \
      Kokkos::Profiling::pushRegion("KokkosBlas::trsm[TPL_ROCBLAS," #SCALAR_TYPE "]");                                    \
      const int M = static_cast<int>(B.extent(0));                                                                        \
      const int N = static_cast<int>(B.extent(1));                                                                        \
                                                                                                                          \
      const int AST = A.stride(1), LDA = (AST == 0) ? 1 : AST;                                                            \
      const int BST = B.stride(1), LDB = (BST == 0) ? 1 : BST;                                                            \
                                                                                                                          \
      const rocblas_side side_       = side_mode_kk_to_rocblas(side);                                                     \
      const rocblas_fill uplo_       = uplo_mode_kk_to_rocblas(uplo);                                                     \
      const rocblas_operation trans_ = trans_mode_kk_to_rocblas(trans);                                                   \
      const rocblas_diagonal diag_   = diag_mode_kk_to_rocblas(diag);                                                     \
                                                                                                                          \
      KokkosBlas::Impl::RocBlasSingleton& s = KokkosBlas::Impl::RocBlasSingleton::singleton();                            \
      KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_set_stream(s.handle, space.hip_stream()));                                \
      KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(ROCBLAS_FN(s.handle, side_, uplo_, trans_, diag_, M, N,                           \
                                                   reinterpret_cast<const ROCBLAS_SCALAR_TYPE*>(&alpha),                  \
                                                   reinterpret_cast<const ROCBLAS_SCALAR_TYPE*>(A.data()), LDA,           \
                                                   reinterpret_cast<ROCBLAS_SCALAR_TYPE*>(B.data()), LDB));               \
      KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_set_stream(s.handle, NULL));                                              \
      Kokkos::Profiling::popRegion();                                                                                     \
    }                                                                                                                     \
  };

KOKKOSBLAS3_TRSM_ROCBLAS(double, double, rocblas_dtrsm)
KOKKOSBLAS3_TRSM_ROCBLAS(float, float, rocblas_strsm)
KOKKOSBLAS3_TRSM_ROCBLAS(Kokkos::complex<double>, rocblas_double_complex, rocblas_ztrsm)
KOKKOSBLAS3_TRSM_ROCBLAS(Kokkos::complex<float>, rocblas_float_complex, rocblas_ctrsm)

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
#define KOKKOSBLAS3_TRSM_ONEMKL(SCALAR)                                                                                \
  template <bool ETI_SPEC_AVAIL>                                                                                       \
  struct TRSM<Kokkos::SYCL,                                                                                            \
              Kokkos::View<const SCALAR**, Kokkos::LayoutLeft, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
              Kokkos::View<SCALAR**, Kokkos::LayoutLeft, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true, \
              ETI_SPEC_AVAIL> {                                                                                        \
    using AViewType =                                                                                                  \
        Kokkos::View<const SCALAR**, Kokkos::LayoutLeft, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;      \
    using BViewType =                                                                                                  \
        Kokkos::View<SCALAR**, Kokkos::LayoutLeft, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;            \
    using onemkl_scalar = typename kokkos_to_std_type_map<SCALAR, KokkosKernels::ArithTraits<SCALAR>::is_complex>::type; \
                                                                                                                       \
    static void trsm(const Kokkos::SYCL& space, const char side[], const char uplo[], const char trans[],             \
                     const char diag[], typename BViewType::const_value_type& alpha, const AViewType& A,              \
                     const BViewType& B) {                                                                            \
      Kokkos::Profiling::pushRegion("KokkosBlas::trsm[TPL_ONEMKL," #SCALAR "]");                                       \
      const std::int64_t M = B.extent(0);                                                                              \
      const std::int64_t N = B.extent(1);                                                                              \
                                                                                                                       \
      const std::int64_t AST = A.stride(1), LDA = (AST == 0) ? 1 : AST;                                                \
      const std::int64_t BST = B.stride(1), LDB = (BST == 0) ? 1 : BST;                                                \
                                                                                                                       \
      oneapi::mkl::blas::column_major::trsm(space.sycl_queue(), side_mode_kk_to_onemkl(side),                         \
                                            uplo_mode_kk_to_onemkl(uplo), mode_kk_to_onemkl(trans[0]),                 \
                                            diag_mode_kk_to_onemkl(diag), M, N, kokkos_to_onemkl_scalar(alpha),        \
                                            reinterpret_cast<const onemkl_scalar*>(A.data()), LDA,                     \
                                            reinterpret_cast<onemkl_scalar*>(B.data()), LDB);                          \
      Kokkos::Profiling::popRegion();                                                                                  \
    }                                                                                                                  \
  };

KOKKOSBLAS3_TRSM_ONEMKL(double)
KOKKOSBLAS3_TRSM_ONEMKL(float)
KOKKOSBLAS3_TRSM_ONEMKL(Kokkos::complex<double>)
KOKKOSBLAS3_TRSM_ONEMKL(Kokkos::complex<float>)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_MKL && KOKKOS_ENABLE_SYCL

#endif
