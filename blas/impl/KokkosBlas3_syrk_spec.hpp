// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBLAS3_SYRK_SPEC_HPP_
#define KOKKOSBLAS3_SYRK_SPEC_HPP_

#include "KokkosKernels_config.h"
#include "Kokkos_Core.hpp"

#if !defined(KOKKOSKERNELS_ETI_ONLY) || KOKKOSKERNELS_IMPL_COMPILE_LIBRARY
#include <KokkosBlas3_syrk_impl.hpp>
#endif

namespace KokkosBlas {
namespace Impl {
// Specialization struct which defines whether a specialization exists
template <class execution_space, class AVT, class CVT>
struct syrk_eti_spec_avail {
  enum : bool { value = false };
};
}  // namespace Impl
}  // namespace KokkosBlas

//
// Macro for declaration of full specialization availability
// KokkosBlas::Impl::SYRK.  This is NOT for users!!!  All
// the declarations of full specializations go in this header file.
// We may spread out definitions (see _INST macro below) across one or
// more .cpp files.
//
#define KOKKOSBLAS3_SYRK_ETI_SPEC_AVAIL_LAYOUT(SCALAR, LAYOUT, EXEC_SPACE)                                    \
  template <>                                                                                                 \
  struct syrk_eti_spec_avail<                                                                                 \
      EXEC_SPACE, Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> > > {                \
    enum : bool { value = true };                                                                             \
  };

#define KOKKOSBLAS3_SYRK_ETI_SPEC_AVAIL(SCALAR, LAYOUT, EXEC_SPACE) \
  KOKKOSBLAS3_SYRK_ETI_SPEC_AVAIL_LAYOUT(SCALAR, LAYOUT, EXEC_SPACE)

// Include the actual specialization declarations
#include <KokkosBlas3_syrk_tpl_spec_avail.hpp>
#include <generated_specializations_hpp/KokkosBlas3_syrk_eti_spec_avail.hpp>

namespace KokkosBlas {
namespace Impl {

//
// syrk
//

// Unification layer
template <class execution_space, class AViewType, class CViewType,
          bool tpl_spec_avail = syrk_tpl_spec_avail<execution_space, AViewType, CViewType>::value,
          bool eti_spec_avail = syrk_eti_spec_avail<execution_space, AViewType, CViewType>::value>
struct SYRK {
  static void syrk(const execution_space& space, const char uplo[], const char trans[],
                   typename CViewType::const_value_type& alpha, const AViewType& A,
                   typename CViewType::const_value_type& beta, const CViewType& C);
};

// Implementation of KokkosBlas::syrk.
#if !defined(KOKKOSKERNELS_ETI_ONLY) || KOKKOSKERNELS_IMPL_COMPILE_LIBRARY
template <class execution_space, class AViewType, class CViewType>
struct SYRK<execution_space, AViewType, CViewType, false, KOKKOSKERNELS_IMPL_COMPILE_LIBRARY> {
  static void syrk(const execution_space& /*space*/, const char uplo[], const char trans[],
                   typename CViewType::const_value_type& alpha, const AViewType& A,
                   typename CViewType::const_value_type& beta, const CViewType& C) {
    static_assert(Kokkos::is_view<AViewType>::value, "AViewType must be a Kokkos::View.");
    static_assert(Kokkos::is_view<CViewType>::value, "CViewType must be a Kokkos::View.");
    static_assert(static_cast<int>(AViewType::rank) == 2, "AViewType must have rank 2.");
    static_assert(static_cast<int>(CViewType::rank) == 2, "CViewType must have rank 2.");

    Kokkos::abort(
        "KokkosBlas::syrk: generic fallback implementation called; only TPL-backed specializations are permitted.");

    Kokkos::Profiling::pushRegion(KOKKOSKERNELS_IMPL_COMPILE_LIBRARY ? "KokkosBlas::syrk[ETI]"
                                                                     : "KokkosBlas::syrk[noETI]");

    typename AViewType::host_mirror_type h_A = Kokkos::create_mirror_view(A);
    typename CViewType::host_mirror_type h_C = Kokkos::create_mirror_view(C);

    Kokkos::deep_copy(h_A, A);
    Kokkos::deep_copy(h_C, C);

    SerialSyrk_Invoke<typename AViewType::host_mirror_type, typename CViewType::host_mirror_type>(uplo, trans, alpha,
                                                                                                  h_A, beta, h_C);

    Kokkos::deep_copy(C, h_C);

    Kokkos::Profiling::popRegion();
  }
};
#endif  //! defined(KOKKOSKERNELS_ETI_ONLY) ||
        //! KOKKOSKERNELS_IMPL_COMPILE_LIBRARY

}  // namespace Impl
}  // namespace KokkosBlas

//
// Macro for declaration of full specialization of
// KokkosBlas::Impl::SYRK.  This is NOT for users!!!
// All the declarations of full specializations go in this header
// file. We may spread out definitions (see _DEF macro below) across
// one or more .cpp files.
//

#define KOKKOSBLAS3_SYRK_ETI_SPEC_DECL_LAYOUTS(SCALAR, LAYOUT, EXEC_SPACE)                                    \
  extern template struct SYRK<                                                                                \
      EXEC_SPACE, Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, false, true>;

#define KOKKOSBLAS3_SYRK_ETI_SPEC_INST_LAYOUTS(SCALAR, LAYOUT, EXEC_SPACE)                                    \
  template struct SYRK<                                                                                       \
      EXEC_SPACE, Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, false, true>;

#define KOKKOSBLAS3_SYRK_ETI_SPEC_DECL(SCALAR, LAYOUT, EXEC_SPACE) \
  KOKKOSBLAS3_SYRK_ETI_SPEC_DECL_LAYOUTS(SCALAR, LAYOUT, EXEC_SPACE)

#include <generated_specializations_hpp/KokkosBlas3_syrk_eti_spec_decl.hpp>

#define KOKKOSBLAS3_SYRK_ETI_SPEC_INST(SCALAR, LAYOUT, EXEC_SPACE) \
  KOKKOSBLAS3_SYRK_ETI_SPEC_INST_LAYOUTS(SCALAR, LAYOUT, EXEC_SPACE)

#include <KokkosBlas3_syrk_tpl_spec_decl.hpp>

#endif  // KOKKOSBLAS3_SYRK_SPEC_HPP_
