// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBLAS_TPL_SPEC_HPP_
#define KOKKOSBLAS_TPL_SPEC_HPP_

#include "KokkosKernels_Singleton.hpp"

#ifdef KOKKOSKERNELS_ENABLE_TPL_CUBLAS
#include "cuda_runtime.h"
#include "cublas_v2.h"

namespace KokkosBlas {
namespace Impl {

struct CudaBlasSingleton {
  cublasHandle_t handle;

  CudaBlasSingleton();
  ~CudaBlasSingleton();

  static bool is_initialized();
  static CudaBlasSingleton& singleton();

 private:
  static KokkosKernels::Impl::Singleton<CudaBlasSingleton>& get_instance();
};

inline void cublas_internal_error_throw(cublasStatus_t cublasState, const char* name, const char* file,
                                        const int line) {
  std::ostringstream out;
  // out << name << " error( " << cublasGetStatusName(cublasState)
  //     << "): " << cublasGetStatusString(cublasState);
  out << name << " error( ";
  switch (cublasState) {
    case CUBLAS_STATUS_NOT_INITIALIZED:
      out << "CUBLAS_STATUS_NOT_INITIALIZED): the library was not initialized.";
      break;
    case CUBLAS_STATUS_ALLOC_FAILED: out << "CUBLAS_STATUS_ALLOC_FAILED): the resource allocation failed."; break;
    case CUBLAS_STATUS_INVALID_VALUE:
      out << "CUBLAS_STATUS_INVALID_VALUE): an invalid numerical value was "
             "used as an argument.";
      break;
    case CUBLAS_STATUS_ARCH_MISMATCH:
      out << "CUBLAS_STATUS_ARCH_MISMATCH): an absent device architectural "
             "feature is required.";
      break;
    case CUBLAS_STATUS_MAPPING_ERROR:
      out << "CUBLAS_STATUS_MAPPING_ERROR): an access to GPU memory space "
             "failed.";
      break;
    case CUBLAS_STATUS_EXECUTION_FAILED:
      out << "CUBLAS_STATUS_EXECUTION_FAILED): the GPU program failed to "
             "execute.";
      break;
    case CUBLAS_STATUS_INTERNAL_ERROR: out << "CUBLAS_STATUS_INTERNAL_ERROR): an internal operation failed."; break;
    case CUBLAS_STATUS_NOT_SUPPORTED:
      out << "CUBLAS_STATUS_NOT_SUPPORTED): the feature required is not "
             "supported.";
      break;
    default: out << "unrecognized error code): this is bad!"; break;
  }
  if (file) {
    out << " " << file << ":" << line;
  }
  throw std::runtime_error(out.str());
}

inline void cublas_internal_safe_call(cublasStatus_t cublasState, const char* name, const char* file = nullptr,
                                      const int line = 0) {
  if (CUBLAS_STATUS_SUCCESS != cublasState) {
    cublas_internal_error_throw(cublasState, name, file, line);
  }
}

// The macro below defines the interface for the safe cublas calls.
// The functions themselves are protected by impl namespace and this
// is not meant to be used by external application or libraries.
#define KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(call) \
  KokkosBlas::Impl::cublas_internal_safe_call(call, #call, __FILE__, __LINE__)

/// \brief This function converts KK transpose mode to cuBLAS transpose mode
inline cublasOperation_t trans_mode_kk_to_cublas(const char kkMode[]) {
  cublasOperation_t trans;
  if ((kkMode[0] == 'N') || (kkMode[0] == 'n'))
    trans = CUBLAS_OP_N;
  else if ((kkMode[0] == 'T') || (kkMode[0] == 't'))
    trans = CUBLAS_OP_T;
  else
    trans = CUBLAS_OP_C;
  return trans;
}

/// \brief This function converts KK side mode to cuBLAS side mode
inline cublasSideMode_t side_mode_kk_to_cublas(const char kkMode[]) {
  cublasSideMode_t side;
  if ((kkMode[0] == 'L') || (kkMode[0] == 'l'))
    side = CUBLAS_SIDE_LEFT;
  else
    side = CUBLAS_SIDE_RIGHT;
  return side;
}

/// \brief This function converts KK uplo mode to cuBLAS fill mode
inline cublasFillMode_t uplo_mode_kk_to_cublas(const char kkUplo[]) {
  return ((kkUplo[0] == 'L') || (kkUplo[0] == 'l')) ? CUBLAS_FILL_MODE_LOWER : CUBLAS_FILL_MODE_UPPER;
}

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_CUBLAS

#ifdef KOKKOSKERNELS_ENABLE_TPL_ROCBLAS
#include <rocblas/rocblas.h>

namespace KokkosBlas {
namespace Impl {

struct RocBlasSingleton {
  rocblas_handle handle;

  RocBlasSingleton();
  ~RocBlasSingleton();

  static bool is_initialized();

  static RocBlasSingleton& singleton();

 private:
  static KokkosKernels::Impl::Singleton<RocBlasSingleton>& get_instance();
};

inline void rocblas_internal_error_throw(rocblas_status rocblasState, const char* name, const char* file,
                                         const int line) {
  std::ostringstream out;
  out << name << " error( ";
  switch (rocblasState) {
    case rocblas_status_invalid_handle:
      out << "rocblas_status_invalid_handle): handle not initialized, invalid "
             "or null.";
      break;
    case rocblas_status_not_implemented: out << "rocblas_status_not_implemented): function is not implemented."; break;
    case rocblas_status_invalid_pointer: out << "rocblas_status_invalid_pointer): invalid pointer argument."; break;
    case rocblas_status_invalid_size: out << "rocblas_status_invalid_size): invalid size argument."; break;
    case rocblas_status_memory_error:
      out << "rocblas_status_memory_error): failed internal memory allocation, "
             "copy or dealloc.";
      break;
    case rocblas_status_internal_error: out << "rocblas_status_internal_error): other internal library failure."; break;
    case rocblas_status_perf_degraded:
      out << "rocblas_status_perf_degraded): performance degraded due to low "
             "device memory.";
      break;
    case rocblas_status_size_query_mismatch: out << "unmatched start/stop size query): ."; break;
    case rocblas_status_size_increased:
      out << "rocblas_status_size_increased): queried device memory size "
             "increased.";
      break;
    case rocblas_status_size_unchanged:
      out << "rocblas_status_size_unchanged): queried device memory size "
             "unchanged.";
      break;
    case rocblas_status_invalid_value: out << "rocblas_status_invalid_value): passed argument not valid."; break;
    case rocblas_status_continue:
      out << "rocblas_status_continue): nothing preventing function to "
             "proceed.";
      break;
    case rocblas_status_check_numerics_fail:
      out << "rocblas_status_check_numerics_fail): will be set if the "
             "vector/matrix has a NaN or an Infinity.";
      break;
    default: out << "unrecognized error code): this is bad!"; break;
  }
  if (file) {
    out << " " << file << ":" << line;
  }
  throw std::runtime_error(out.str());
}

inline void rocblas_internal_safe_call(rocblas_status rocblasState, const char* name, const char* file = nullptr,
                                       const int line = 0) {
  if (rocblas_status_success != rocblasState) {
    rocblas_internal_error_throw(rocblasState, name, file, line);
  }
}

// The macro below defines the interface for the safe rocblas calls.
// The functions themselves are protected by impl namespace and this
// is not meant to be used by external application or libraries.
#define KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(call) \
  KokkosBlas::Impl::rocblas_internal_safe_call(call, #call, __FILE__, __LINE__)

/// \brief This function converts KK transpose mode to rocBLAS transpose mode
inline rocblas_operation trans_mode_kk_to_rocblas(const char kkMode[]) {
  rocblas_operation trans;
  if ((kkMode[0] == 'N') || (kkMode[0] == 'n'))
    trans = rocblas_operation_none;
  else if ((kkMode[0] == 'T') || (kkMode[0] == 't'))
    trans = rocblas_operation_transpose;
  else
    trans = rocblas_operation_conjugate_transpose;
  return trans;
}

/// \brief This function converts KK side mode to rocBLAS side mode
inline rocblas_side side_mode_kk_to_rocblas(const char kkSide[]) {
  rocblas_side side;
  if (kkSide[0] == 'L' || kkSide[0] == 'l') {
    side = rocblas_side_left;
  } else if (kkSide[0] == 'R' || kkSide[0] == 'r') {
    side = rocblas_side_right;
  } else {
    side = rocblas_side_both;
  }
  return side;
}

/// \brief This function converts KK uplo mode to rocBLAS fill mode
inline rocblas_fill uplo_mode_kk_to_rocblas(const char kkUplo[]) {
  return ((kkUplo[0] == 'L') || (kkUplo[0] == 'l')) ? rocblas_fill_lower : rocblas_fill_upper;
}

/// \brief This function converts KK diag mode to rocBLAS diagonal mode
inline rocblas_diagonal diag_mode_kk_to_rocblas(const char kkDiag[]) {
  return ((kkDiag[0] == 'U') || (kkDiag[0] == 'u')) ? rocblas_diagonal_unit : rocblas_diagonal_non_unit;
}

}  // namespace Impl
}  // namespace KokkosBlas

#endif  // KOKKOSKERNELS_ENABLE_TPL_ROCBLAS

#if defined(KOKKOSKERNELS_ENABLE_TPL_MKL) && defined(KOKKOS_ENABLE_SYCL)
#include "KokkosKernels_ArithTraits.hpp"
#include <oneapi/mkl/blas.hpp>

namespace KokkosBlas {
namespace Impl {

/// \brief This function converts KK transpose mode to oneMKL transpose mode
inline oneapi::mkl::transpose mode_kk_to_onemkl(char mode_kk) {
  switch (toupper(mode_kk)) {
    case 'N': return oneapi::mkl::transpose::nontrans;
    case 'T': return oneapi::mkl::transpose::trans;
    case 'C': return oneapi::mkl::transpose::conjtrans;
    default:;
  }
  throw std::invalid_argument("Invalid mode for oneMKL (should be one of N, T, C)");
}

template <typename T, bool is_complex = false>
struct kokkos_to_std_type_map {
  using type = T;
};

// e.g., map Kokkos::complex<float> to std::complex<float>
template <typename T>
struct kokkos_to_std_type_map<T, true> {
  using type = std::complex<typename KokkosKernels::ArithTraits<T>::mag_type>;
};

/// \brief Converts a Kokkos scalar value (possibly Kokkos::complex) to the
/// scalar type oneMKL expects (std::complex for complex types)
template <typename T>
inline typename kokkos_to_std_type_map<T, KokkosKernels::ArithTraits<T>::is_complex>::type kokkos_to_onemkl_scalar(
    const T& val) {
  using std_type = typename kokkos_to_std_type_map<T, KokkosKernels::ArithTraits<T>::is_complex>::type;
  if constexpr (KokkosKernels::ArithTraits<T>::is_complex) {
    return std_type(val.real(), val.imag());
  } else {
    return val;
  }
}

/// \brief This function converts KK uplo mode to oneMKL uplo mode
inline oneapi::mkl::uplo uplo_mode_kk_to_onemkl(const char kkUplo[]) {
  return ((kkUplo[0] == 'L') || (kkUplo[0] == 'l')) ? oneapi::mkl::uplo::lower : oneapi::mkl::uplo::upper;
}

/// \brief This function converts KK side mode to oneMKL side mode
inline oneapi::mkl::side side_mode_kk_to_onemkl(const char kkSide[]) {
  return ((kkSide[0] == 'L') || (kkSide[0] == 'l')) ? oneapi::mkl::side::left : oneapi::mkl::side::right;
}

/// \brief This function converts KK diag mode to oneMKL diag mode
inline oneapi::mkl::diag diag_mode_kk_to_onemkl(const char kkDiag[]) {
  return ((kkDiag[0] == 'U') || (kkDiag[0] == 'u')) ? oneapi::mkl::diag::unit : oneapi::mkl::diag::nonunit;
}

}  // namespace Impl
}  // namespace KokkosBlas

#endif  // KOKKOSKERNELS_ENABLE_TPL_MKL && KOKKOS_ENABLE_SYCL

#endif  // KOKKOSBLAS_TPL_SPEC_HPP_
