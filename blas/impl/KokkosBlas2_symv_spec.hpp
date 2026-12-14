// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBLAS2_SYMV_SPEC_HPP_
#define KOKKOSBLAS2_SYMV_SPEC_HPP_

#include "KokkosKernels_config.h"
#include "Kokkos_Core.hpp"

#if !defined(KOKKOSKERNELS_ETI_ONLY) || KOKKOSKERNELS_IMPL_COMPILE_LIBRARY
#include <KokkosBlas2_symv_impl.hpp>
#endif

namespace KokkosBlas {
namespace Impl {
// Specialization struct which defines whether a specialization exists
template <class ExecutionSpace, class AVT, class XVT, class YVT>
struct symv_eti_spec_avail {
  enum : bool { value = false };
};
}  // namespace Impl
}  // namespace KokkosBlas

//
// Macro for declaration of full specialization availability
// KokkosBlas::Impl::SYMV.  This is NOT for users!!!  All
// the declarations of full specializations go in this header file.
// We may spread out definitions (see _INST macro below) across one or
// more .cpp files.
//
#define KOKKOSBLAS2_SYMV_ETI_SPEC_AVAIL(SCALAR, LAYOUT, EXEC_SPACE)                                           \
  template <>                                                                                                 \
  struct symv_eti_spec_avail<                                                                                 \
      EXEC_SPACE, Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<const SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,              \
      Kokkos::View<SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> > > {                 \
    enum : bool { value = true };                                                                             \
  };

// Include the actual specialization declarations
#include <KokkosBlas2_symv_tpl_spec_avail.hpp>
#include <generated_specializations_hpp/KokkosBlas2_symv_eti_spec_avail.hpp>

namespace KokkosBlas {
namespace Impl {

//
// symv
//

// Unification layer
template <class ExecutionSpace, class AViewType, class XViewType, class YViewType,
          bool tpl_spec_avail = symv_tpl_spec_avail<ExecutionSpace, AViewType, XViewType, YViewType>::value,
          bool eti_spec_avail = symv_eti_spec_avail<ExecutionSpace, AViewType, XViewType, YViewType>::value>
struct SYMV {
  static void symv(const ExecutionSpace& space, const char uplo[], typename YViewType::const_value_type& alpha,
                   const AViewType& A, const XViewType& x, typename YViewType::const_value_type& beta,
                   const YViewType& y);
};

// Implementation of KokkosBlas::symv.
#if !defined(KOKKOSKERNELS_ETI_ONLY) || KOKKOSKERNELS_IMPL_COMPILE_LIBRARY
template <class ExecutionSpace, class AViewType, class XViewType, class YViewType>
struct SYMV<ExecutionSpace, AViewType, XViewType, YViewType, false, KOKKOSKERNELS_IMPL_COMPILE_LIBRARY> {
  static void symv(const ExecutionSpace& /*space*/, const char uplo[], typename YViewType::const_value_type& alpha,
                   const AViewType& A, const XViewType& x, typename YViewType::const_value_type& beta,
                   const YViewType& y) {
    static_assert(Kokkos::is_view<AViewType>::value, "AViewType must be a Kokkos::View.");
    static_assert(Kokkos::is_view<XViewType>::value, "XViewType must be a Kokkos::View.");
    static_assert(Kokkos::is_view<YViewType>::value, "YViewType must be a Kokkos::View.");
    static_assert(static_cast<int>(AViewType::rank) == 2, "AViewType must have rank 2.");
    static_assert(static_cast<int>(XViewType::rank) == 1, "XViewType must have rank 1.");
    static_assert(static_cast<int>(YViewType::rank) == 1, "YViewType must have rank 1.");

    Kokkos::abort(
        "KokkosBlas::symv: generic fallback implementation called; only TPL-backed specializations are permitted.");

    Kokkos::Profiling::pushRegion(KOKKOSKERNELS_IMPL_COMPILE_LIBRARY ? "KokkosBlas::symv[ETI]"
                                                                     : "KokkosBlas::symv[noETI]");

    typename AViewType::host_mirror_type h_A = Kokkos::create_mirror_view(A);
    typename XViewType::host_mirror_type h_x = Kokkos::create_mirror_view(x);
    typename YViewType::host_mirror_type h_y = Kokkos::create_mirror_view(y);

    Kokkos::deep_copy(h_A, A);
    Kokkos::deep_copy(h_x, x);
    Kokkos::deep_copy(h_y, y);

    SerialSymv_Invoke<typename AViewType::host_mirror_type, typename XViewType::host_mirror_type,
                      typename YViewType::host_mirror_type>(uplo, alpha, h_A, h_x, beta, h_y);

    Kokkos::deep_copy(y, h_y);

    Kokkos::Profiling::popRegion();
  }
};
#endif  //! defined(KOKKOSKERNELS_ETI_ONLY) ||
        //! KOKKOSKERNELS_IMPL_COMPILE_LIBRARY

}  // namespace Impl
}  // namespace KokkosBlas

//
// Macro for declaration of full specialization of
// KokkosBlas::Impl::SYMV.  This is NOT for users!!!
// All the declarations of full specializations go in this header
// file.  We may spread out definitions (see _DEF macro below) across
// one or more .cpp files.
//

#define KOKKOSBLAS2_SYMV_ETI_SPEC_DECL(SCALAR, LAYOUT, EXEC_SPACE)                                            \
  extern template struct SYMV<                                                                                \
      EXEC_SPACE, Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<const SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,              \
      Kokkos::View<SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, false, true>;

#include <generated_specializations_hpp/KokkosBlas2_symv_eti_spec_decl.hpp>

#define KOKKOSBLAS2_SYMV_ETI_SPEC_INST(SCALAR, LAYOUT, EXEC_SPACE)                                            \
  template struct SYMV<                                                                                       \
      EXEC_SPACE, Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<const SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,              \
      Kokkos::View<SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, false, true>;

#include <KokkosBlas2_symv_tpl_spec_decl.hpp>

#endif  // KOKKOSBLAS2_SYMV_SPEC_HPP_
