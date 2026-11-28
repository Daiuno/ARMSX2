// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "Common.h"

#include "VUmicro.h"
#include "VUThreaded.h"
#include "GS.h"
#include "Gif_Unit.h"
#include "MTVU.h"

#include <atomic>
#include <cfenv>

static std::atomic<u64> s_vu1_steps{0};

u64 VU1InterpConsumeSteps()
{
	return s_vu1_steps.exchange(0, std::memory_order_relaxed) + VUThreaded::ConsumeSteps();
}

extern void _vuFlushAll(VURegs* VU);
extern void _vuXGKICKFlush(VURegs* VU);

void _vu1ExecUpper(VURegs* VU, u32* ptr)
{
	VU->code = ptr[1];
	IdebugUPPER(VU1);
	VU1_UPPER_OPCODE[VU->code & 0x3f]();
}

void _vu1ExecLower(VURegs* VU, u32* ptr)
{
	VU->code = ptr[0];
	IdebugLOWER(VU1);
	VU1_LOWER_OPCODE[VU->code >> 25]();
}

int vu1branch = 0;

namespace
{
	/// Register usage of one micro instruction pair; it depends only on the instruction words.
	struct VU1DecodedPair
	{
		u64 raw;
		bool valid;
		_VURegsNum uregs;
		_VURegsNum lregs;
	};

	VU1DecodedPair s_vu1_decoded[VU1_PROGSIZE / 8];

	// MTVU: the VU thread cannot use VPU_STAT, so it tracks the running program and how it ended.
	bool s_mtvu_running = false;
	bool s_mtvu_dtbit = false;
} // namespace

/// Fills uregs/lregs like the upstream analysis calls, reusing the cached result while the pair is unchanged.
static __fi void _vu1AnalyzePair(VURegs* VU, const u32* ptr, _VURegsNum& uregs, _VURegsNum& lregs)
{
	VU1DecodedPair& d = s_vu1_decoded[(VU->VI[REG_TPC].UL >> 3) & (std::size(s_vu1_decoded) - 1)];
	u64 raw;
	std::memcpy(&raw, ptr, sizeof(raw));
	if (!d.valid || d.raw != raw) [[unlikely]]
	{
		std::memset(&d.uregs, 0, sizeof(d.uregs));
		std::memset(&d.lregs, 0, sizeof(d.lregs));
		VU->code = ptr[1];
		VU1regs_UPPER_OPCODE[VU->code & 0x3f](&d.uregs);
		if (!(ptr[1] & 0x80000000))
		{
			VU->code = ptr[0];
			VU1regs_LOWER_OPCODE[VU->code >> 25](&d.lregs);
		}
		d.raw = raw;
		d.valid = true;
	}
	uregs = d.uregs;
	lregs = d.lregs;
}

static void _vu1Exec(VURegs* VU)
{
	_VURegsNum lregs;
	_VURegsNum uregs;
	u32* ptr;

	ptr = (u32*)&VU->Micro[VU->VI[REG_TPC].UL];

	const bool cached = EmuConfig.Cpu.Recompiler.EnableEEOpt;
	if (cached)
		_vu1AnalyzePair(VU, ptr, uregs, lregs);

	VU->VI[REG_TPC].UL += 8;

	if (ptr[1] & 0x40000000) // E flag
	{
		VU->ebit = 2;
	}
	if (ptr[1] & 0x10000000) // D flag
	{
		if (THREAD_VU1)
		{
			// Matches microVU under MTVU: end the program and report it to the EE as a T-bit.
			if (vu1Thread.vuFBRST & 0x400)
			{
				s_mtvu_dtbit = true;
				VU->ebit = 1;
			}
		}
		else if (VU0.VI[REG_FBRST].UL & 0x400)
		{
			VU0.VI[REG_VPU_STAT].UL |= 0x200;
			hwIntcIrq(INTC_VU1);
			VU->ebit = 1;
		}
	}
	if (ptr[1] & 0x08000000) // T flag
	{
		if (THREAD_VU1)
		{
			if (vu1Thread.vuFBRST & 0x800)
			{
				s_mtvu_dtbit = true;
				VU->ebit = 1;
			}
		}
		else if (VU0.VI[REG_FBRST].UL & 0x800)
		{
			VU0.VI[REG_VPU_STAT].UL |= 0x400;
			hwIntcIrq(INTC_VU1);
			VU->ebit = 1;
		}
	}

	//VUM_LOG("VU->cycle = %d (flags st=%x;mac=%x;clip=%x,q=%f)", VU->cycle, VU->statusflag, VU->macflag, VU->clipflag, VU->q.F);

	VU->code = ptr[1];
	if (!cached)
		VU1regs_UPPER_OPCODE[VU->code & 0x3f](&uregs);

	u64 cyclesBeforeOp = VU1.cycle-1;

	_vuTestUpperStalls(VU, &uregs);

	/* check upper flags */
	if (ptr[1] & 0x80000000) // I Flag (Lower op is a float)
	{
		_vuTestPipes(VU);

		if (VU->VIBackupCycles > 0)
			VU->VIBackupCycles -= std::min((u8)(VU1.cycle - cyclesBeforeOp), VU->VIBackupCycles);

		_vu1ExecUpper(VU, ptr);

		VU->VI[REG_I].UL = ptr[0];
		//Lower not used, set to 0 to fill in the FMAC stall gap
		//Could probably get away with just running upper stalls, but lets not tempt fate.
		if (!cached)
			memset(&lregs, 0, sizeof(lregs));
	}
	else
	{
		VECTOR _VF;
		VECTOR _VFc;
		REG_VI _VI;
		REG_VI _VIc;
		int vfreg = 0;
		int vireg = 0;
		int discard = 0;

		VU->code = ptr[0];
		if (!cached)
		{
			lregs.cycles = 0;
			VU1regs_LOWER_OPCODE[VU->code >> 25](&lregs);
		}

		_vuTestLowerStalls(VU, &lregs);
		_vuTestPipes(VU);

		if (VU->VIBackupCycles > 0)
			VU->VIBackupCycles-= std::min((u8)(VU1.cycle- cyclesBeforeOp), VU->VIBackupCycles);

		if (uregs.VFwrite)
		{
			if (lregs.VFwrite == uregs.VFwrite)
			{
				//Console.Warning("*PCSX2*: Warning, VF write to the same reg in both lower/upper cycle pc=%x", VU->VI[REG_TPC].UL);
				discard = 1;
			}
			if (lregs.VFread0 == uregs.VFwrite ||
				lregs.VFread1 == uregs.VFwrite)
			{
				//Console.WriteLn("saving reg %d at pc=%x", uregs.VFwrite, VU->VI[REG_TPC].UL);
				_VF = VU->VF[uregs.VFwrite];
				vfreg = uregs.VFwrite;
			}
		}
		if (uregs.VIwrite & (1 << REG_CLIP_FLAG))
		{
			if (lregs.VIwrite & (1 << REG_CLIP_FLAG))
			{
				//Console.Warning("*PCSX2*: Warning, VI write to the same reg in both lower/upper cyclepc=%x", VU->VI[REG_TPC].UL);
				discard = 1;
			}
			if (lregs.VIread & (1 << REG_CLIP_FLAG))
			{
				//Console.Warning("*PCSX2*: Warning, VI read same cycle as write pc=%x", VU->VI[REG_TPC].UL);
				_VI = VU->VI[REG_CLIP_FLAG];
				vireg = REG_CLIP_FLAG;
			}
		}

		_vu1ExecUpper(VU, ptr);

		if (discard == 0)
		{
			if (vfreg)
			{
				_VFc = VU->VF[vfreg];
				VU->VF[vfreg] = _VF;
			}
			if (vireg)
			{
				_VIc = VU->VI[vireg];
				VU->VI[vireg] = _VI;
			}

			_vu1ExecLower(VU, ptr);

			if (vfreg)
			{
				VU->VF[vfreg] = _VFc;
			}
			if (vireg)
			{
				VU->VI[vireg] = _VIc;
			}
		}
	}
	// Clear an FMAC read for use
	if (uregs.pipe == VUPIPE_FMAC || lregs.pipe == VUPIPE_FMAC)
		_vuClearFMAC(VU);

	_vuAddUpperStalls(VU, &uregs);
	_vuAddLowerStalls(VU, &lregs);

	if (VU->branch > 0)
	{
		if (VU->branch-- == 1)
		{
			VU->VI[REG_TPC].UL = VU->branchpc;

			if (VU->takedelaybranch)
			{
				//DevCon.Warning("VU1 - Branch/Jump in Delay Slot");
				VU->branch = 1;
				VU->branchpc = VU->delaybranchpc;
				VU->takedelaybranch = false;
			}
		}
	}

	if (VU->ebit > 0)
	{
		if (VU->ebit-- == 1)
		{
			VU->VIBackupCycles = 0;
			_vuFlushAll(VU);

			if (THREAD_VU1)
			{
				// EE-side state (VPU_STAT, VEW, INTC) is owned by the EE thread; report through MTVU like microVU.
				if (VU1.xgkickenable)
					_vuXGKICKTransfer(0, true);
				vu1Thread.mtvuInterrupts.fetch_or(s_mtvu_dtbit ? VU_Thread::InterruptFlagVUTBit : VU_Thread::InterruptFlagVUEBit,
					std::memory_order_release);
				s_mtvu_dtbit = false;
				s_mtvu_running = false;
			}
			else
			{
				VU0.VI[REG_VPU_STAT].UL &= ~0x100;
				vif1Regs.stat.VEW = false;

				if(VU1.xgkickenable)
					_vuXGKICKTransfer(0, true);
				// In instant VU mode, VU1 goes WAY ahead of the CPU, making the XGKick fall way behind
				// We also have some code to update it in VIF Unpacks too, since in some games (Aggressive Inline) overwrite the XGKick data
				// VU currently flushes XGKICK on end, so this isn't needed, yet
				if (INSTANT_VU1)
					VU1.xgkicklastcycle = cpuRegs.cycle;
			}
		}
	}

	// Progress the write position of the FMAC pipeline by one place
	if (uregs.pipe == VUPIPE_FMAC || lregs.pipe == VUPIPE_FMAC)
		VU->fmacwritepos = (VU->fmacwritepos + 1) & 3;
}

void vu1Exec(VURegs* VU)
{
	VU->cycle++;
	_vu1Exec(VU);

	if (VU->VI[0].UL != 0)
		DbgCon.Error("VI[0] != 0!!!!\n");
	if (VU->VF[0].f.x != 0.0f)
		DbgCon.Error("VF[0].x != 0.0!!!!\n");
	if (VU->VF[0].f.y != 0.0f)
		DbgCon.Error("VF[0].y != 0.0!!!!\n");
	if (VU->VF[0].f.z != 0.0f)
		DbgCon.Error("VF[0].z != 0.0!!!!\n");
	if (VU->VF[0].f.w != 1.0f)
		DbgCon.Error("VF[0].w != 1.0!!!!\n");
}

InterpVU1 CpuIntVU1;

InterpVU1::InterpVU1()
{
	m_Idx = 1;
	IsInterpreter = true;
}

void InterpVU1::Reset()
{
	DevCon.Warning("VU1 Int Reset");
	VU1.fmacwritepos = 0;
	VU1.fmacreadpos = 0;
	VU1.fmaccount = 0;
	VU1.ialuwritepos = 0;
	VU1.ialureadpos = 0;
	VU1.ialucount = 0;
	VUThreaded::Reset();
}

void InterpVU1::Clear(u32 addr, u32 size)
{
	VUThreaded::Clear(addr, size);
}

void InterpVU1::SetStartPC(u32 startPC)
{
	VU1.start_pc = startPC;
}

void InterpVU1::Step()
{
	s_vu1_steps.fetch_add(1, std::memory_order_relaxed);
	VU1.VI[REG_TPC].UL &= VU1_PROGMASK;
	vu1Exec(&VU1);
}

void InterpVU1::Execute(u32 cycles)
{
	if (VUThreaded::IsActive())
	{
		VUThreaded::Execute(cycles);
		return;
	}

	const FPControlRegisterBackup fpcr_backup(EmuConfig.Cpu.VU1FPCR);

	VU1.VI[REG_TPC].UL <<= 3;
	u64 startcycles = VU1.cycle;

	if (THREAD_VU1)
	{
		// On the VU thread the program runs to its E/D/T end; VPU_STAT may not even be set by the EE.
		s_mtvu_running = true;
		s_mtvu_dtbit = false;
		while (s_mtvu_running && (VU1.cycle - startcycles) < cycles)
			Step();
		if (!s_mtvu_running && VU1.branch == 1)
		{
			VU1.VI[REG_TPC].UL = VU1.branchpc;
			VU1.branch = 0;
		}
		VU1.VI[REG_TPC].UL >>= 3;
		return;
	}

	while ((VU1.cycle - startcycles) < cycles)
	{
		if (!(VU0.VI[REG_VPU_STAT].UL & 0x100))
		{
			if (VU1.branch == 1)
			{
				VU1.VI[REG_TPC].UL = VU1.branchpc;
				VU1.branch = 0;
			}
			break;
		}
		Step();
	}
	VU1.VI[REG_TPC].UL >>= 3;
	VU1.nextBlockCycles = (VU1.cycle - cpuRegs.cycle) + 1;
}
