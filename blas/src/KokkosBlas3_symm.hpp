// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBLAS3_SYMM_HPP_
#define KOKKOSBLAS3_SYMM_HPP_

/// \file KokkosBlas3_symm.hpp

#include "KokkosBlas3_symm_spec.hpp"
#include "KokkosKernels_helpers.hpp"
#include "KokkosKernels_Error.hpp"
#include <sstream>
#include <type_traits>

namespace KokkosBlas {

/// \brief Symmetric matrix-matrix multiply:
///
///        C = beta*C + alpha*A*B   if side == "L" or "l"
///        C = beta*C + alpha*B*A   if side == "R" or "r"
///
/// where A is symmetric and only its uplo triangle is referenced.
///
/// \tparam execution_space a Kokkos execution space to run the kernels on.
/// \tparam AViewType Input symmetric matrix, as a 2-D Kokkos::View
/// \tparam BViewType Input matrix, as a 2-D Kokkos::View
/// \tparam CViewType Input/Output matrix, as a nonconst 2-D Kokkos::View
///
/// \param space [in] an execution space instance that may contain a stream
///   or a queue to execute the kernel on, this only works with TPLs at the
///   moment.
/// \param side  [in] "L" or "l" indicates matrix A is on the left of B
///                   "R" or "r" indicates matrix A is on the right of B
/// \param uplo  [in] "U" or "u" indicates the upper triangle of A is
///                   referenced, the other part is not referenced
///                   "L" or "l" indicates the lower triangle of A is
///                   referenced, the other part is not referenced
/// \param alpha [in] Input coefficient of A*B or B*A
/// \param A [in]     Input symmetric matrix, as a 2-D Kokkos::View
///                   If side == "L" or "l", matrix A is M-by-M,
///                   otherwise, matrix A is N-by-N
/// \param B [in]     Input M-by-N matrix, as a 2-D Kokkos::View
/// \param beta [in]  Input coefficient of C
/// \param C [in,out] Input/Output M-by-N matrix, as a nonconst 2-D Kokkos::View
template <class execution_space, class AViewType, class BViewType, class CViewType>
void symm(const execution_space& space, const char side[], const char uplo[],
          typename CViewType::const_value_type& alpha, const AViewType& A, const BViewType& B,
          typename CViewType::const_value_type& beta, const CViewType& C) {
  static_assert(Kokkos::is_execution_space_v<execution_space>,
                "KokkosBlas::symm: execution_space must be a valid Kokkos execution space.");
  static_assert(Kokkos::is_view_v<AViewType>, "KokkosBlas::symm: AViewType must be a Kokkos::View.");
  static_assert(Kokkos::is_view_v<BViewType>, "KokkosBlas::symm: BViewType must be a Kokkos::View.");
  static_assert(Kokkos::is_view_v<CViewType>, "KokkosBlas::symm: CViewType must be a Kokkos::View.");
  static_assert(static_cast<int>(AViewType::rank) == 2, "KokkosBlas::symm: AViewType must have rank 2.");
  static_assert(static_cast<int>(BViewType::rank) == 2, "KokkosBlas::symm: BViewType must have rank 2.");
  static_assert(static_cast<int>(CViewType::rank) == 2, "KokkosBlas::symm: CViewType must have rank 2.");
  static_assert(Kokkos::SpaceAccessibility<execution_space, typename AViewType::memory_space>::accessible,
                "KokkosBlas::symm: AViewType must be accessible from execution_space");
  static_assert(Kokkos::SpaceAccessibility<execution_space, typename BViewType::memory_space>::accessible,
                "KokkosBlas::symm: BViewType must be accessible from execution_space");
  static_assert(Kokkos::SpaceAccessibility<execution_space, typename CViewType::memory_space>::accessible,
                "KokkosBlas::symm: CViewType must be accessible from execution_space");

  // Check validity of indicator arguments
  bool valid_side = (side[0] == 'L') || (side[0] == 'l') || (side[0] == 'R') || (side[0] == 'r');
  bool valid_uplo = (uplo[0] == 'U') || (uplo[0] == 'u') || (uplo[0] == 'L') || (uplo[0] == 'l');
  if (!valid_side) {
    std::ostringstream os;
    os << "KokkosBlas::symm: side = '" << side[0] << "'. "
       << "Valid values include 'L' or 'l' (A is on the left of B), "
          "'R' or 'r' (A is on the right of B).";
    KokkosKernels::Impl::throw_runtime_exception(os.str());
  }
  if (!valid_uplo) {
    std::ostringstream os;
    os << "KokkosBlas::symm: uplo = '" << uplo[0] << "'. "
       << "Valid values include 'U' or 'u' (the upper triangle of A is referenced), "
          "'L' or 'l' (the lower triangle of A is referenced).";
    KokkosKernels::Impl::throw_runtime_exception(os.str());
  }

  // Check compatibility of dimensions at run time.
  const bool is_left = (side[0] == 'L' || side[0] == 'l');

  int64_t A0  = A.extent(0);
  int64_t A1  = A.extent(1);
  int64_t B_0 = B.extent(0);  // B0 may be a macro on some platforms (termios.h)
  int64_t B1  = B.extent(1);
  int64_t C0  = C.extent(0);
  int64_t C1  = C.extent(1);

  if ((A0 != A1) || (B_0 != C0) || (B1 != C1) || (A1 != (is_left ? C0 : C1))) {
    std::ostringstream os;
    os << "KokkosBlas::symm: Dimensions of A, B, and C do not match: "
       << "side: " << side[0] << " A: " << A.extent(0) << " x " << A.extent(1) << " B: " << B.extent(0) << " x "
       << B.extent(1) << " C: " << C.extent(0) << " x " << C.extent(1);
    KokkosKernels::Impl::throw_runtime_exception(os.str());
  }

  // Return if C is degenerate (then A is degenerate too, or not referenced)
  if ((C0 == 0) || (C1 == 0)) return;

  // Minimize the number of Impl::SYMM instantiations, by
  // standardizing on particular View specializations for its template
  // parameters.
  using AVT = Kokkos::View<typename AViewType::const_value_type**, typename AViewType::array_layout, execution_space,
                           Kokkos::MemoryTraits<Kokkos::Unmanaged> >;
  using BVT = Kokkos::View<typename BViewType::const_value_type**, typename BViewType::array_layout, execution_space,
                           Kokkos::MemoryTraits<Kokkos::Unmanaged> >;
  using CVT = Kokkos::View<typename CViewType::non_const_value_type**, typename CViewType::array_layout,
                           execution_space, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;

  AVT A_internal = KokkosKernels::Impl::unificationCast<AVT>(A);
  BVT B_internal = KokkosKernels::Impl::unificationCast<BVT>(B);
  CVT C_internal = KokkosKernels::Impl::unificationCast<CVT>(C);
  KokkosBlas::Impl::SYMM<execution_space, AVT, BVT, CVT>::symm(space, side, uplo, alpha, A_internal, B_internal, beta,
                                                               C_internal);
}

/// \brief Symmetric matrix-matrix multiply:
///
///        C = beta*C + alpha*A*B   if side == "L" or "l"
///        C = beta*C + alpha*B*A   if side == "R" or "r"
///
/// where A is symmetric and only its uplo triangle is referenced.
///
/// \tparam AViewType Input symmetric matrix, as a 2-D Kokkos::View
/// \tparam BViewType Input matrix, as a 2-D Kokkos::View
/// \tparam CViewType Input/Output matrix, as a nonconst 2-D Kokkos::View
///
/// \param side  [in] "L" or "l" indicates matrix A is on the left of B
///                   "R" or "r" indicates matrix A is on the right of B
/// \param uplo  [in] "U" or "u" indicates the upper triangle of A is referenced
///                   "L" or "l" indicates the lower triangle of A is referenced
/// \param alpha [in] Input coefficient of A*B or B*A
/// \param A [in]     Input symmetric matrix, as a 2-D Kokkos::View
/// \param B [in]     Input M-by-N matrix, as a 2-D Kokkos::View
/// \param beta [in]  Input coefficient of C
/// \param C [in,out] Input/Output M-by-N matrix, as a nonconst 2-D Kokkos::View
template <class AViewType, class BViewType, class CViewType>
void symm(const char side[], const char uplo[], typename CViewType::const_value_type& alpha, const AViewType& A,
          const BViewType& B, typename CViewType::const_value_type& beta, const CViewType& C) {
  symm(typename CViewType::execution_space{}, side, uplo, alpha, A, B, beta, C);
}

}  // namespace KokkosBlas

#endif  // KOKKOSBLAS3_SYMM_HPP_
