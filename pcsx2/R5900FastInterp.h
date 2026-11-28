// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

/// Block-caching EE interpreter used when no recompiler is available (EmuConfig.Cpu.Recompiler.EnableEEOpt).
/// Guest code is predecoded into blocks that are revalidated against memory on every entry, so it needs no
/// write tracking. Timing follows the recompiler model: cycles are committed per block and events are only
/// tested once nextEventCycle is reached.
namespace R5900FastInterp
{
	/// Executes cached blocks until it reaches code it cannot handle; the caller then steps one
	/// instruction with the plain interpreter.
	void Run();

	/// Drops every cached block. Deferred to the next safe point because it can be requested from
	/// inside an event test while a block is executing.
	void Reset();

	/// Releases the block cache memory.
	void Shutdown();

	/// A store landed in guest memory. Blocks on that page are checked on their next entry.
	void NotifyGuestStore(u32 addr, u32 size);

	/// A DMA or other bulk writer changed guest RAM. Every block is checked once.
	void NotifyGuestBulk();

	/// A virtual page was remapped. The direct-page pointer cache must not keep it.
	void DropFastPage();

	/// Block-cache counters since the previous call. Sampled once a second from the CPU thread.
	struct Stats
	{
		u64 blocks; // Blocks executed by the fast path.
		u64 linked; // Entered through the previous block's direct link.
		u64 hits; // Found in the hash table.
		u64 builds; // Newly decoded blocks.
		u64 smc; // Dropped because guest memory no longer matched.
		u64 fallbacks; // Returned to the plain interpreter for one instruction.
	};
	Stats ConsumeStats();
} // namespace R5900FastInterp
