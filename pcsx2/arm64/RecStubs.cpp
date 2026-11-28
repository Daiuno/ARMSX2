// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0

#include "common/Console.h"
#include "MTVU.h"
#include "SaveState.h"
#include "VUThreaded.h"
#include "vtlb.h"

#include <array>
#include <cstring>

#include "common/Assertions.h"

void vtlb_DynBackpatchLoadStore(uptr code_address, u32 code_size, u32 guest_pc, u32 guest_addr, u32 gpr_bitmask, u32 fpr_bitmask, u8 address_register, u8 data_register, u8 size_in_bits, bool is_signed, bool is_load, bool is_fpr)
{
  pxFailRel("Not implemented.");
}

bool SaveStateBase::vuJITFreeze()
{
	if(IsSaving())
		vu1Thread.WaitVU();

	// Same layout as microVU: VU0 then VU1 last pipeline state (microRegInfo, 96 bytes each).
	std::array<u8,96> vu0_state{};
	std::array<u8,96> vu1_state{};
	void* lp_state = VUThreaded::GetLPState();
	if (IsSaving() && lp_state)
		std::memcpy(vu1_state.data(), lp_state, vu1_state.size());
	Freeze(vu0_state);
	Freeze(vu1_state);
	if (IsLoading() && lp_state)
		std::memcpy(lp_state, vu1_state.data(), vu1_state.size());
	return IsOkay();
}
