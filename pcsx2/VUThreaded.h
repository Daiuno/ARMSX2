// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "common/Pcsx2Types.h"

/// VU1 micro-mode engine for JIT-less hosts: microVU's analysis and block structure,
/// executed as pre-decoded, tail-chained handler streams instead of generated machine code.
namespace VUThreaded
{
	/// True when InterpVU1 should hand micro programs to this engine.
	bool IsActive();

	/// Drops every cached block and the saved pipeline state.
	void Reset();

	/// Micro memory is about to change; cached blocks are revalidated on their next use.
	void Clear(u32 addr, u32 size);

	/// Runs VU1 from TPC for up to `cycles` VU cycles (same contract as recMicroVU1::Execute).
	void Execute(u32 cycles);

	/// Micro instruction pairs executed since the previous call.
	u64 ConsumeSteps();

	/// 96-byte pipeline state carried between executions (saved in savestates like microVU's lpState).
	void* GetLPState();
} // namespace VUThreaded
