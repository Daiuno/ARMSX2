// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

#include "common/Pcsx2Types.h"

/// Block-caching EE interpreter for sessions without the recompiler (EmuConfig.Cpu.Recompiler.EnableFastInterp).
/// Guest code is predecoded into blocks that are revalidated against memory on every entry, so it needs no
/// write tracking. Flat opcode costs are precomputed per block; events are only tested once nextEventCycle is reached.
namespace R5900FastInterp
{
	/// True when the fast path may run: enabled, the EE recompiler is off, and no option needs the plain
	/// interpreter (EE cache emulation, Goemon TLB hack, debug builds).
	bool IsUsable();

	/// Executes cached blocks until it reaches code it cannot handle; the caller then steps one
	/// instruction with the plain interpreter.
	void Run();

	/// Accelerate BIOS execution outside pages containing boot hooks.
	void RunBoot(u32 eeload_main, u32 eeload_exec, u32 elf_entry);

	/// Drops every cached block. Deferred to the next safe point because it can be requested from
	/// inside an event test while a block is executing.
	void Reset();

	/// Releases the block cache memory.
	void Shutdown();
} // namespace R5900FastInterp
