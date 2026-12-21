// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "Common.h"
#include "VUThreaded.h"

#if defined(ARCH_ARM64)

#include "Dmac.h"
#include "Gif_Unit.h"
#include "MTVU.h"
#include "VUmicro.h"

#include <arm_neon.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <vector>

// VU results must be rounded per operation exactly like microVU's SSE code; never fuse mul+add.
#pragma clang fp contract(off)

namespace
{
	//------------------------------------------------------------------
	// microVU IR (same layout and meaning as x86/microVU_IR.h)
	//------------------------------------------------------------------

	struct regCycleInfo
	{
		u8 x : 4;
		u8 y : 4;
		u8 z : 4;
		u8 w : 4;
	};

	union alignas(16) microRegInfo
	{
		struct
		{
			union
			{
				struct
				{
					u8 needExactMatch; // If set, block needs an exact match of pipeline state
					u8 flagInfo;       // xC * 2 | xM * 2 | xS * 2 | 0 * 1 | fullFlag Valid * 1
					u8 q;
					u8 p;
					u8 xgkick;
					u8 viBackUp;  // VI reg number that was written to on branch-delay slot
					u8 blockType; // 0 = Normal; 1,2 = Compile one instruction (E-bit/Branch Ending)
					u8 r;
				};
				u64 quick64[1];
				u32 quick32[2];
			};

			u32 xgkickcycles;
			u8 unused;
			u8 vi15v;
			u16 vi15;

			struct
			{
				u8 VI[16];
				regCycleInfo VF[32];
			};
		};

		u128 full128[96 / sizeof(u128)];
		u64 full64[96 / sizeof(u64)];
		u32 full32[96 / sizeof(u32)];
	};
	static_assert(sizeof(microRegInfo) == 96, "microRegInfo was not 96 bytes");

	struct microTempRegInfo
	{
		regCycleInfo VF[2]; // VF[0] = Upper Instruction, VF[1] = Lower Instruction
		u8 VFreg[2];
		u8 VI;
		u8 VIreg;
		u8 q;
		u8 p;
		u8 r;
		u8 xgkick;
	};

	struct microVFreg
	{
		u8 reg;
		u8 x;
		u8 y;
		u8 z;
		u8 w;
	};

	struct microVIreg
	{
		u8 reg;
		u8 used;
	};

	struct microConstInfo
	{
		u8 isValid;
		u32 regValue;
	};

	struct microUpperOp
	{
		bool eBit;
		bool iBit;
		bool mBit;
		bool tBit;
		bool dBit;
		microVFreg VF_write;
		microVFreg VF_read[2];
	};

	struct microLowerOp
	{
		microVFreg VF_write;
		microVFreg VF_read[2];
		microVIreg VI_write;
		microVIreg VI_read[2];
		microConstInfo constJump;
		u32 branch; // 0 = Not a Branch, 1 = B. 2 = BAL, 3~8 = Conditional Branches, 9 = JR, 10 = JALR
		u32 kickcycles;
		bool badBranch;  // Branch who has another branch in its Delay Slot
		bool evilBranch; // Branch in a Branch Delay Slot (Instruction after badBranch)
		bool isNOP;
		bool isFSSET;
		bool noWriteVF; // Don't write back the result of a lower op to VF reg if upper op writes to same reg (or if VF = 0)
		bool backupVI;  // Backup VI reg to memory if modified before branch
		bool memReadIs;
		bool memReadIt;
		bool readFlags;
		bool isMemWrite;
		bool isKick;
	};

	struct microFlagInst
	{
		bool doFlag;
		bool doNonSticky;
		u8 write;
		u8 lastWrite;
		u8 read;
	};

	struct microFlagCycles
	{
		int xStatus[4];
		int xMac[4];
		int xClip[4];
		int cycles;
	};

	struct microOp
	{
		u8 stall;
		bool isBadOp;
		bool isEOB;
		bool isBdelay;
		bool swapOps;
		bool backupVF;
		bool doXGKICK;
		u32 XGKICKPC;
		bool doDivFlag;
		int readQ;
		int writeQ;
		int readP;
		int writeP;
		microFlagInst sFlag;
		microFlagInst mFlag;
		microFlagInst cFlag;
		microUpperOp uOp;
		microLowerOp lOp;
	};

	//------------------------------------------------------------------
	// Threaded ops and runtime context
	//------------------------------------------------------------------

	struct Op;
	struct Ctx;
	using OpFn = void (*)(const Op*, u8*, Ctx*);

	/// One pre-decoded handler call; operands are packed into the 8-byte payload.
	struct alignas(16) Op
	{
		OpFn fn;
		union
		{
			struct
			{
				u8 a, b, c, d, e, f, g, h;
			};
			struct
			{
				u16 w0, w1, w2, w3;
			};
			struct
			{
				u32 lo, hi;
			};
			void* p;
			u64 u;
		};
	};
	static_assert(sizeof(Op) == 16);

	enum : u32
	{
		BR_BRANCH = 0,
		BR_BAD,
		BR_EVIL,
		BR_EVILEVIL,
		BR_JUMPARG,
		BR_VIBACKUP,
		BR_VIXGKICK,
		BR_DIVFLAG,
	};

	/// microVU's host-register state (xmmPQ, status GPRs, flag arrays, branch temporaries).
	struct alignas(64) Ctx
	{
		alignas(16) float res[4];    // Result of upper ops that target VF0 (only flags read it)
		alignas(16) float tempVF[4]; // backupVF swap slot
		alignas(16) float pq[4];     // Q0, Q1, P0, P1 instances
		alignas(16) u32 sflag[4];
		alignas(16) u32 mflag[4];
		alignas(16) u32 cflag[4];
		u32 br[8];
		s32 cycles;
		u32 totalCycles;
		u32 gen;
		bool mtvu;
		u64 steps;
		u8* mem;
		VIFregisters* vifRegs;
		const u32* fbrst;
	};

	struct Block;

	struct JumpEntry
	{
		u32 pc;
		Block* block;
	};
	constexpr u32 kJumpCacheSize = 16;

	/// Lazily resolved static successor of a block (microVU's direct block jump).
	struct alignas(16) Link
	{
		microRegInfo state;
		Block* target;
		u32 pc;
	};

	struct alignas(16) Block
	{
		microRegInfo pState;    // Pipeline state on entry
		microRegInfo pStateEnd; // Pipeline state at a JR/JALR exit
		const Op* ops;
		JumpEntry* jc;
		const u64* snap;     // Micro words of the compiled pairs
		const u16* extraIdx; // Pairs outside the block that the flag analysis looked at
		const u64* extraVal;
		Block* nextFull;
		Block* nextQuick;
		u32 pc;
		u32 gen; // Generation in which the snapshot was last proven equal to micro memory
		u16 nPairs;
		u16 nExtra;
		bool dead;
		bool inFull;
	};

	struct Manager
	{
		Block* full;      // Blocks needing an exact pipeline match (most recently used first)
		Block* quickHead; // Every block, in creation order (microVU's quickLookup)
		Block* quickTail;
	};

	struct IRState
	{
		microRegInfo pState;
	};

	struct TIR
	{
		IRState block;
		Block* pBlock;
		microTempRegInfo regsTemp;
		microOp info[0x1000 / 2];
		microConstInfo constReg[16];
		u8 branch;
		u32 cycles;
		u32 count;
		u32 curPC;
		u32 startPC;
		u32 sFlagHack;
	};

	struct TProg
	{
		TIR IRinfo;
		microRegInfo lpState; // Pipeline state from where the program left off
	};

	/// Stand-in for microVU1: same fields the analysis and compile code reads.
	struct TVU
	{
		u32 index = 1;
		u32 cop2 = 0;
		u32 microMemSize = 0x4000;
		u32 progSize = 0x1000;
		u32 progMemMask = 0xfff;
		u32 code = 0;
		u32 p = 0;
		u32 q = 0;
		TProg prog;
		VURegs& regs() const { return VU1; }
	};

	/// Bump allocator for blocks, ops and links; freed only as a whole.
	struct Arena
	{
		std::vector<u8*> chunks;
		u8* cur = nullptr;
		size_t left = 0;
		size_t total = 0;

		void* alloc(size_t n, size_t align = 16)
		{
			size_t pad = (align - (reinterpret_cast<uptr>(cur) & (align - 1))) & (align - 1);
			if (!cur || pad + n > left)
			{
				const size_t size = std::max<size_t>(n + align, size_t(1) << 20);
				u8* chunk = static_cast<u8*>(std::malloc(size));
				pxAssertRel(chunk, "VUThreaded: out of memory");
				chunks.push_back(chunk);
				cur = chunk;
				left = size;
				total += size;
				pad = (align - (reinterpret_cast<uptr>(cur) & (align - 1))) & (align - 1);
			}
			u8* ptr = cur + pad;
			cur = ptr + n;
			left -= pad + n;
			return ptr;
		}

		void reset()
		{
			for (u8* chunk : chunks)
				std::free(chunk);
			chunks.clear();
			cur = nullptr;
			left = 0;
			total = 0;
		}
	};

	constexpr size_t kArenaLimit = size_t(96) << 20;

	alignas(64) TVU mVU;
	alignas(64) Ctx s_ctx;
	Manager s_mgr[0x4000 / 8];
	Arena s_arena;
	u32 s_gen = 1;
	bool s_cleared = true;
	std::atomic<u64> s_steps{0};
	std::vector<Op> s_ops;
	std::vector<u16> s_flagPassPairs;

	Block* resolveLink(Link* link);
	Block* resolveJump(Block* src, u32 target);

	//------------------------------------------------------------------
	// microVU helper macros (from x86/microVU_Misc.h)
	//------------------------------------------------------------------

	constexpr u32 _Ibit_ = 1u << 31;
	constexpr u32 _Ebit_ = 1u << 30;
	constexpr u32 _Dbit_ = 1u << 28;
	constexpr u32 _Tbit_ = 1u << 27;

	constexpr u32 divI = 0x1040000;
	constexpr u32 divD = 0x2080000;

	constexpr bool doBranchInDelaySlot = true;
	constexpr bool doConstProp = false;

#define _Ft_ ((mVU.code >> 16) & 0x1F)
#define _Fs_ ((mVU.code >> 11) & 0x1F)
#define _Fd_ ((mVU.code >> 6) & 0x1F)

#define _It_ ((mVU.code >> 16) & 0xF)
#define _Is_ ((mVU.code >> 11) & 0xF)
#define _Id_ ((mVU.code >> 6) & 0xF)

#define _X ((mVU.code >> 24) & 0x1)
#define _Y ((mVU.code >> 23) & 0x1)
#define _Z ((mVU.code >> 22) & 0x1)
#define _W ((mVU.code >> 21) & 0x1)

#define _X_Y_Z_W (((mVU.code >> 21) & 0xF))
#define _XYZW_SS (_X + _Y + _Z + _W == 1)
#define _XYZW_PS (_X_Y_Z_W == 0xf)

#define _bc_ (mVU.code & 0x3)
#define _bc_x ((mVU.code & 0x3) == 0)
#define _bc_y ((mVU.code & 0x3) == 1)
#define _bc_z ((mVU.code & 0x3) == 2)

#define _Fsf_ ((mVU.code >> 21) & 0x03)
#define _Ftf_ ((mVU.code >> 23) & 0x03)

#define _Imm5_ ((s16)(((mVU.code & 0x400) ? 0xfff0 : 0) | ((mVU.code >> 6) & 0xf)))
#define _Imm11_ ((s32)((mVU.code & 0x400) ? (0xfffffc00 | (mVU.code & 0x3ff)) : (mVU.code & 0x3ff)))
#define _Imm12_ ((u32)((((mVU.code >> 21) & 0x1) << 11) | (mVU.code & 0x7ff)))
#define _Imm15_ ((u32)(((mVU.code >> 10) & 0x7800) | (mVU.code & 0x7ff)))
#define _Imm24_ ((u32)(mVU.code & 0xffffff))

#define isVU0 (mVU.index == 0)
#define offsetSS ((_X) ? (0) : ((_Y) ? (4) : ((_Z) ? 8 : 12)))
#define offsetReg ((_X) ? (0) : ((_Y) ? (1) : ((_Z) ? 2 : 3)))

#define mVUbranch mVU.prog.IRinfo.branch
#define mVUcycles mVU.prog.IRinfo.cycles
#define mVUcount mVU.prog.IRinfo.count
#define mVUpBlock mVU.prog.IRinfo.pBlock
#define mVUregs mVU.prog.IRinfo.block.pState
#define mVUregsTemp mVU.prog.IRinfo.regsTemp
#define iPC mVU.prog.IRinfo.curPC
#define mVUsFlagHack mVU.prog.IRinfo.sFlagHack
#define mVUconstReg mVU.prog.IRinfo.constReg
#define mVUstartPC mVU.prog.IRinfo.startPC
#define mVUinfo mVU.prog.IRinfo.info[iPC / 2]
#define mVUstall mVUinfo.stall
#define mVUup mVUinfo.uOp
#define mVUlow mVUinfo.lOp
#define sFLAG mVUinfo.sFlag
#define mFLAG mVUinfo.mFlag
#define cFLAG mVUinfo.cFlag
#define isEvilBlock (mVUpBlock->pState.blockType == 2)
#define isBadOrEvil (mVUlow.badBranch || mVUlow.evilBranch)
#define xPC ((iPC / 2) * 8)
#define curI ((u32*)mVU.regs().Micro)[iPC]
#define setCode() \
	{ \
		mVU.code = curI; \
	}
#define bSaveAddr (((xPC + 16) & (mVU.microMemSize - 8)) / 8)
#define clampE CHECK_VU_EXTRA_OVERFLOW(1)

#define incPC(x) \
	{ \
		iPC = ((iPC + (x)) & mVU.progMemMask); \
		mVU.code = curI; \
	}
#define incPC2(x) \
	{ \
		iPC = ((iPC + (x)) & mVU.progMemMask); \
	}

#define __Status (mVUregs.needExactMatch & 1)
#define __Mac (mVUregs.needExactMatch & 2)
#define __Clip (mVUregs.needExactMatch & 4)

#define CHECK_VU_FLAGHACK (EmuConfig.Speedhacks.vuFlagHack)

#define pass1 if (recPass == 0)
#define pass2 if (recPass == 1)
#define pass4 if (recPass == 3)

#define opCase1 if (opCase == 1)
#define opCase2 if (opCase == 2)
#define opCase3 if (opCase == 3)
#define opCase4 if (opCase == 4)

#define mVUop(opName) void opName(int recPass)

	void mVUopU(int recPass);
	void mVUopL(int recPass);

	__fi u32 branchAddr()
	{
		return ((((iPC + 2) + (_Imm11_ * 2)) & mVU.progMemMask) * 4);
	}

	//------------------------------------------------------------------
	// Pass 1 analysis (x86/microVU_Analyze.inl)
	//------------------------------------------------------------------

	void analyzeReg1(int xReg, microVFreg& vfRead)
	{
		if (xReg)
		{
			if (_X) { mVUstall = std::max(mVUstall, mVUregs.VF[xReg].x); vfRead.reg = xReg; vfRead.x = 1; }
			if (_Y) { mVUstall = std::max(mVUstall, mVUregs.VF[xReg].y); vfRead.reg = xReg; vfRead.y = 1; }
			if (_Z) { mVUstall = std::max(mVUstall, mVUregs.VF[xReg].z); vfRead.reg = xReg; vfRead.z = 1; }
			if (_W) { mVUstall = std::max(mVUstall, mVUregs.VF[xReg].w); vfRead.reg = xReg; vfRead.w = 1; }
		}
	}

	void analyzeReg2(int xReg, microVFreg& vfWrite, bool isLowOp)
	{
		if (xReg)
		{
			if (_X) { mVUregsTemp.VFreg[isLowOp] = xReg; mVUregsTemp.VF[isLowOp].x = 4; vfWrite.reg = xReg; vfWrite.x = 4; }
			if (_Y) { mVUregsTemp.VFreg[isLowOp] = xReg; mVUregsTemp.VF[isLowOp].y = 4; vfWrite.reg = xReg; vfWrite.y = 4; }
			if (_Z) { mVUregsTemp.VFreg[isLowOp] = xReg; mVUregsTemp.VF[isLowOp].z = 4; vfWrite.reg = xReg; vfWrite.z = 4; }
			if (_W) { mVUregsTemp.VFreg[isLowOp] = xReg; mVUregsTemp.VF[isLowOp].w = 4; vfWrite.reg = xReg; vfWrite.w = 4; }
		}
	}

	void analyzeReg3(int xReg, microVFreg& vfRead)
	{
		if (xReg)
		{
			if (_bc_x)
			{
				mVUstall = std::max(mVUstall, mVUregs.VF[xReg].x);
				vfRead.reg = xReg;
				vfRead.x = 1;
			}
			else if (_bc_y)
			{
				mVUstall = std::max(mVUstall, mVUregs.VF[xReg].y);
				vfRead.reg = xReg;
				vfRead.y = 1;
			}
			else if (_bc_z)
			{
				mVUstall = std::max(mVUstall, mVUregs.VF[xReg].z);
				vfRead.reg = xReg;
				vfRead.z = 1;
			}
			else
			{
				mVUstall = std::max(mVUstall, mVUregs.VF[xReg].w);
				vfRead.reg = xReg;
				vfRead.w = 1;
			}
		}
	}

	void analyzeReg4(int xReg, microVFreg& vfRead)
	{
		if (xReg)
		{
			mVUstall = std::max(mVUstall, mVUregs.VF[xReg].w);
			vfRead.reg = xReg;
			vfRead.w = 1;
		}
	}

	void analyzeReg5(int xReg, int fxf, microVFreg& vfRead)
	{
		if (xReg)
		{
			switch (fxf)
			{
				case 0: mVUstall = std::max(mVUstall, mVUregs.VF[xReg].x); vfRead.reg = xReg; vfRead.x = 1; break;
				case 1: mVUstall = std::max(mVUstall, mVUregs.VF[xReg].y); vfRead.reg = xReg; vfRead.y = 1; break;
				case 2: mVUstall = std::max(mVUstall, mVUregs.VF[xReg].z); vfRead.reg = xReg; vfRead.z = 1; break;
				case 3: mVUstall = std::max(mVUstall, mVUregs.VF[xReg].w); vfRead.reg = xReg; vfRead.w = 1; break;
			}
		}
	}

	// Flips xyzw stalls to yzwx (MR32 Opcode)
	void analyzeReg6(int xReg, microVFreg& vfRead)
	{
		if (xReg)
		{
			if (_X) { mVUstall = std::max(mVUstall, mVUregs.VF[xReg].y); vfRead.reg = xReg; vfRead.y = 1; }
			if (_Y) { mVUstall = std::max(mVUstall, mVUregs.VF[xReg].z); vfRead.reg = xReg; vfRead.z = 1; }
			if (_Z) { mVUstall = std::max(mVUstall, mVUregs.VF[xReg].w); vfRead.reg = xReg; vfRead.w = 1; }
			if (_W) { mVUstall = std::max(mVUstall, mVUregs.VF[xReg].x); vfRead.reg = xReg; vfRead.x = 1; }
		}
	}

	void analyzeVIreg1(int xReg, microVIreg& viRead)
	{
		if (xReg)
		{
			mVUstall = std::max(mVUstall, mVUregs.VI[xReg]);
			viRead.reg = xReg;
			viRead.used = 1;
		}
	}

	void analyzeVIreg2(int xReg, microVIreg& viWrite, int aCycles)
	{
		if (xReg)
		{
			mVUconstReg[xReg].isValid = 0;
			mVUregsTemp.VIreg = xReg;
			mVUregsTemp.VI = aCycles;
			viWrite.reg = xReg;
			viWrite.used = aCycles;
		}
	}

	void analyzeQreg(u8 x)
	{
		mVUregsTemp.q = x;
		mVUstall = std::max(mVUstall, mVUregs.q);
	}

	void analyzePreg(u8 x)
	{
		mVUregsTemp.p = x;
		mVUstall = std::max(mVUstall, (u8)((mVUregs.p) ? (mVUregs.p - 1) : 0));
	}

	void analyzeRreg() { mVUregsTemp.r = 1; }
	void analyzeXGkick1() { mVUstall = std::max(mVUstall, mVUregs.xgkick); }
	void analyzeXGkick2(u8 x) { mVUregsTemp.xgkick = x; }

	void setConstReg(int x, u32 v)
	{
		if (x)
		{
			mVUconstReg[x].isValid = 1;
			mVUconstReg[x].regValue = v;
		}
	}

	void mVUanalyzeFMAC1(int Fd, int Fs, int Ft)
	{
		sFLAG.doFlag = 1;
		analyzeReg1(Fs, mVUup.VF_read[0]);
		analyzeReg1(Ft, mVUup.VF_read[1]);
		analyzeReg2(Fd, mVUup.VF_write, 0);
	}

	void mVUanalyzeFMAC2(int Fs, int Ft)
	{
		analyzeReg1(Fs, mVUup.VF_read[0]);
		analyzeReg2(Ft, mVUup.VF_write, 0);
	}

	void mVUanalyzeFMAC3(int Fd, int Fs, int Ft)
	{
		sFLAG.doFlag = 1;
		analyzeReg1(Fs, mVUup.VF_read[0]);
		analyzeReg3(Ft, mVUup.VF_read[1]);
		analyzeReg2(Fd, mVUup.VF_write, 0);
	}

	void mVUanalyzeFMAC4(int Fs, int Ft)
	{
		cFLAG.doFlag = 1;
		analyzeReg1(Fs, mVUup.VF_read[0]);
		analyzeReg4(Ft, mVUup.VF_read[1]);
	}

	void mVUanalyzeIALU1(int Id, int Is, int It)
	{
		if (!Id)
			mVUlow.isNOP = 1;
		analyzeVIreg1(Is, mVUlow.VI_read[0]);
		analyzeVIreg1(It, mVUlow.VI_read[1]);
		analyzeVIreg2(Id, mVUlow.VI_write, 1);
	}

	void mVUanalyzeIALU2(int Is, int It)
	{
		if (!It)
			mVUlow.isNOP = 1;
		analyzeVIreg1(Is, mVUlow.VI_read[0]);
		analyzeVIreg2(It, mVUlow.VI_write, 1);
	}

	void mVUanalyzeIADDI(int Is, int It, s16 imm)
	{
		mVUanalyzeIALU2(Is, It);
		if (!Is && !EmuConfig.Gamefixes.IbitHack)
			setConstReg(It, imm);
	}

	void mVUanalyzeMR32(int Fs, int Ft)
	{
		if (!Ft)
			mVUlow.isNOP = 1;
		analyzeReg6(Fs, mVUlow.VF_read[0]);
		analyzeReg2(Ft, mVUlow.VF_write, 1);
	}

	void mVUanalyzeFDIV(int Fs, int Fsf, int Ft, int Ftf, u8 xCycles)
	{
		analyzeReg5(Fs, Fsf, mVUlow.VF_read[0]);
		analyzeReg5(Ft, Ftf, mVUlow.VF_read[1]);
		analyzeQreg(xCycles);
	}

	void mVUanalyzeEFU1(int Fs, int Fsf, u8 xCycles)
	{
		analyzeReg5(Fs, Fsf, mVUlow.VF_read[0]);
		analyzePreg(xCycles);
	}

	void mVUanalyzeEFU2(int Fs, u8 xCycles)
	{
		analyzeReg1(Fs, mVUlow.VF_read[0]);
		analyzePreg(xCycles);
	}

	void mVUanalyzeMFP(int Ft)
	{
		if (!Ft)
			mVUlow.isNOP = 1;
		analyzeReg2(Ft, mVUlow.VF_write, 1);
	}

	void mVUanalyzeMOVE(int Fs, int Ft)
	{
		if (!Ft || (Ft == Fs))
			mVUlow.isNOP = 1;
		analyzeReg1(Fs, mVUlow.VF_read[0]);
		analyzeReg2(Ft, mVUlow.VF_write, 1);
	}

	void mVUanalyzeLQ(int Ft, int Is, bool writeIs)
	{
		analyzeVIreg1(Is, mVUlow.VI_read[0]);
		analyzeReg2(Ft, mVUlow.VF_write, 1);
		if (!Ft)
		{
			if (writeIs && Is)
				mVUlow.noWriteVF = 1;
			else
				mVUlow.isNOP = 1;
		}
		if (writeIs)
			analyzeVIreg2(Is, mVUlow.VI_write, 1);
	}

	void mVUanalyzeSQ(int Fs, int It, bool writeIt)
	{
		mVUlow.isMemWrite = true;
		analyzeReg1(Fs, mVUlow.VF_read[0]);
		analyzeVIreg1(It, mVUlow.VI_read[0]);
		if (writeIt)
			analyzeVIreg2(It, mVUlow.VI_write, 1);
	}

	void mVUanalyzeR1(int Fs, int Fsf)
	{
		analyzeReg5(Fs, Fsf, mVUlow.VF_read[0]);
		analyzeRreg();
	}

	void mVUanalyzeR2(int Ft, bool canBeNOP)
	{
		if (!Ft)
		{
			if (canBeNOP)
				mVUlow.isNOP = 1;
			else
				mVUlow.noWriteVF = 1;
		}
		analyzeReg2(Ft, mVUlow.VF_write, 1);
		analyzeRreg();
	}

	void flagSet(bool setMacFlag)
	{
		int curPC = iPC;
		int calcOPS = 0;

		// Make sure the last 4 calculations before a flag read update the flags (Bloody Roar 3, VP2)
		for (int i = mVUcount, j = 0; i > 0; i--, j++)
		{
			j += mVUstall;
			incPC(-2);

			if (calcOPS >= 4 && mVUup.VF_write.reg)
				break;

			if (sFLAG.doFlag && (j >= 3))
			{
				if (setMacFlag)
					mFLAG.doFlag = 1;
				sFLAG.doNonSticky = 1;
				calcOPS++;
			}
		}

		iPC = curPC;
		setCode();
	}

	void mVUanalyzeSflag(int It)
	{
		mVUlow.readFlags = true;
		analyzeVIreg2(It, mVUlow.VI_write, 1);
		if (!It)
		{
			mVUlow.isNOP = 1;
		}
		else
		{
			mVUinfo.swapOps = 1;
			flagSet(0);
		}
	}

	void mVUanalyzeFSSET()
	{
		mVUlow.isFSSET = 1;
		mVUlow.readFlags = true;
	}

	void mVUanalyzeMflag(int Is, int It)
	{
		mVUlow.readFlags = true;
		analyzeVIreg1(Is, mVUlow.VI_read[0]);
		analyzeVIreg2(It, mVUlow.VI_write, 1);
		if (!It)
		{
			mVUlow.isNOP = 1;
		}
		else
		{
			mVUinfo.swapOps = 1;
			flagSet(1);
		}
	}

	void mVUanalyzeCflag(int It)
	{
		mVUinfo.swapOps = 1;
		mVUlow.readFlags = true;
		analyzeVIreg2(It, mVUlow.VI_write, 1);
	}

	void mVUanalyzeXGkick(int Fs, int xCycles)
	{
		mVUlow.isKick = true;
		mVUregs.xgkickcycles = 0;
		mVUlow.kickcycles = 0;
		analyzeVIreg1(Fs, mVUlow.VI_read[0]);
		if (!CHECK_XGKICKHACK)
		{
			analyzeXGkick1(); // Stall will cause mVUincCycles() to trigger pending xgkick
			analyzeXGkick2(xCycles);
		}
	}

	// A VI reg written right before a branch is read by the branch with its value from 4 instructions ago.
	void analyzeBranchVI(int xReg, bool& infoVar)
	{
		if (!xReg)
			return;
		if (mVUstall) // A stall on the branch means the VI reg was not modified directly before it
			return;
		int i, j = 0;
		int cyc = 0;
		int iEnd = 4;
		int bPC = iPC;
		incPC2(-2);
		for (i = 0; i < iEnd && cyc < iEnd; i++)
		{
			if (i == (int)mVUcount)
			{
				if (mVUpBlock->pState.viBackUp == xReg)
				{
					infoVar = true;
					j = i;
					i++;
				}
				break;
			}
			if ((mVUlow.VI_write.reg == xReg) && mVUlow.VI_write.used)
			{
				if (mVUlow.readFlags)
					break;
				j = i;
			}
			else if (i == 0)
			{
				break;
			}
			cyc += mVUstall + 1;
			incPC2(-2);
		}

		if (i)
		{
			if (!infoVar)
			{
				iPC = bPC;
				incPC2(-2 * (j + 1));
				mVUlow.backupVI = true;
				infoVar = true;
			}
			iPC = bPC;
		}
		else
		{
			iPC = bPC;
		}
	}

	// Branch in Branch Delay-Slots
	int mVUbranchCheck()
	{
		if (!mVUcount && !isEvilBlock)
			return 0;

		// We jumped here from an evil branch, so this is another branch in a delay slot
		if (isEvilBlock)
		{
			mVUlow.evilBranch = true;
			mVUregs.blockType = 2;
			mVUregs.needExactMatch |= 7;
			mVUregs.flagInfo = 0;
			return 1;
		}

		incPC(-2);

		if (mVUlow.branch)
		{
			if (doBranchInDelaySlot)
			{
				mVUlow.badBranch = true;
				incPC(2);
				mVUlow.evilBranch = true;

				mVUregs.blockType = 2; // Second branch doesn't need linking, so can let it run its evil block course (MGS2)
				mVUregs.needExactMatch |= 7;
				mVUregs.flagInfo = 0;
				return 1;
			}
			else
			{
				incPC(2);
				mVUlow.isNOP = true;
				return 0;
			}
		}
		incPC(2);
		return 0;
	}

	void mVUanalyzeCondBranch1(int Is)
	{
		analyzeVIreg1(Is, mVUlow.VI_read[0]);
		if (!mVUbranchCheck())
			analyzeBranchVI(Is, mVUlow.memReadIs);
	}

	void mVUanalyzeCondBranch2(int Is, int It)
	{
		analyzeVIreg1(Is, mVUlow.VI_read[0]);
		analyzeVIreg1(It, mVUlow.VI_read[1]);
		if (!mVUbranchCheck())
		{
			analyzeBranchVI(Is, mVUlow.memReadIs);
			analyzeBranchVI(It, mVUlow.memReadIt);
		}
	}

	void mVUanalyzeNormBranch(int It, bool isBAL)
	{
		mVUbranchCheck();
		if (isBAL)
		{
			analyzeVIreg2(It, mVUlow.VI_write, 1);
			if (!mVUlow.evilBranch)
				setConstReg(It, bSaveAddr);
		}
	}

	void mVUanalyzeJump(int Is, int It, bool isJALR)
	{
		mVUlow.branch = (isJALR) ? 10 : 9;
		mVUbranchCheck();
		if (mVUconstReg[Is].isValid && doConstProp)
		{
			mVUlow.constJump.isValid = 1;
			mVUlow.constJump.regValue = mVUconstReg[Is].regValue;
		}
		analyzeVIreg1(Is, mVUlow.VI_read[0]);
		if (isJALR)
		{
			analyzeVIreg2(It, mVUlow.VI_write, 1);
			if (!mVUlow.evilBranch)
				setConstReg(It, bSaveAddr);
		}
	}

	//------------------------------------------------------------------
	// Flag instances (x86/microVU_Flags.inl)
	//------------------------------------------------------------------

	// Optimizes out unneeded status flag updates; safe when there is an FSSET opcode
	void mVUstatusFlagOp()
	{
		int curPC = iPC;
		int i = mVUcount;
		bool runLoop = true;

		if (sFLAG.doFlag)
		{
			sFLAG.doNonSticky = true;
		}
		else
		{
			for (; i > 0; i--)
			{
				incPC2(-2);
				if (sFLAG.doNonSticky)
				{
					runLoop = false;
					break;
				}
				else if (sFLAG.doFlag)
				{
					sFLAG.doNonSticky = true;
					break;
				}
			}
		}
		if (runLoop)
		{
			for (; i > 0; i--)
			{
				incPC2(-2);

				if (sFLAG.doNonSticky)
					break;

				sFLAG.doFlag = false;
			}
		}
		iPC = curPC;
	}

	int findFlagInst(int* fFlag, int cycles)
	{
		int j = 0, jValue = -1;
		for (int i = 0; i < 4; i++)
		{
			if ((fFlag[i] <= cycles) && (fFlag[i] > jValue))
			{
				j = i;
				jValue = fFlag[i];
			}
		}
		return j;
	}

	// Setup Last 4 instances of Status/Mac/Clip flags (needed for accurate block linking)
	int sortFlag(int* fFlag, int* bFlag, int cycles)
	{
		int lFlag = -5;
		int x = 0;
		for (int i = 0; i < 4; i++)
		{
			bFlag[i] = findFlagInst(fFlag, cycles);
			if (lFlag != bFlag[i])
				x++;
			lFlag = bFlag[i];
			cycles++;
		}
		return x;
	}

#define sFlagCond (sFLAG.doFlag || mVUlow.isFSSET || mVUinfo.doDivFlag)
#define sHackCond (mVUsFlagHack && !sFLAG.doNonSticky)

	void mVUsetFlags(microFlagCycles& mFC)
	{
		int endPC = iPC;
		u32 aCount = 0; // Instructions needed to get valid mac flag instances for block linking

		// Ensure last ~4+ instructions update mac/status flags (if next block's first 4 instructions will read them)
		for (int i = mVUcount; i > 0; i--, aCount++)
		{
			if (sFLAG.doFlag)
			{
				if (__Mac)
					mFLAG.doFlag = true;

				if (__Status)
					sFLAG.doNonSticky = true;

				if (aCount >= 3)
					break;
			}
			incPC2(-2);
		}

		int xS = 0, xM = 0, xC = 0;

		for (int i = 0; i < 4; i++)
		{
			mFC.xStatus[i] = i;
			mFC.xMac[i] = i;
			mFC.xClip[i] = i;
		}

		if (!(mVUpBlock->pState.needExactMatch & 1))
		{
			xS = (mVUpBlock->pState.flagInfo >> 2) & 3;
			mFC.xStatus[0] = -1;
			mFC.xStatus[1] = -1;
			mFC.xStatus[2] = -1;
			mFC.xStatus[3] = -1;
			mFC.xStatus[(xS - 1) & 3] = 0;
		}

		if (!(mVUpBlock->pState.needExactMatch & 2))
		{
			mFC.xMac[0] = -1;
			mFC.xMac[1] = -1;
			mFC.xMac[2] = -1;
			mFC.xMac[3] = -1;
		}

		if (!(mVUpBlock->pState.needExactMatch & 4))
		{
			xC = (mVUpBlock->pState.flagInfo >> 6) & 3;
			mFC.xClip[0] = -1;
			mFC.xClip[1] = -1;
			mFC.xClip[2] = -1;
			mFC.xClip[3] = -1;
			mFC.xClip[(xC - 1) & 3] = 0;
		}

		mFC.cycles = 0;
		u32 xCount = mVUcount;
		iPC = mVUstartPC;
		for (mVUcount = 0; mVUcount < xCount; mVUcount++)
		{
			if (mVUlow.isFSSET)
			{
				if (__Status) // Don't optimize out on the last ~4+ instructions
				{
					if ((xCount - mVUcount) > aCount)
						mVUstatusFlagOp();
				}
				else
					mVUstatusFlagOp();
			}
			mFC.cycles += mVUstall;

			sFLAG.read = findFlagInst(mFC.xStatus, mFC.cycles);
			mFLAG.read = findFlagInst(mFC.xMac, mFC.cycles);
			cFLAG.read = findFlagInst(mFC.xClip, mFC.cycles);

			sFLAG.write = xS;
			mFLAG.write = xM;
			cFLAG.write = xC;

			sFLAG.lastWrite = (xS - 1) & 3;
			mFLAG.lastWrite = (xM - 1) & 3;
			cFLAG.lastWrite = (xC - 1) & 3;

			if (sHackCond)
				sFLAG.doFlag = false;

			if (sFlagCond)
			{
				mFC.xStatus[xS] = mFC.cycles + 4;
				xS = (xS + 1) & 3;
			}

			if (mFLAG.doFlag)
			{
				mFC.xMac[xM] = mFC.cycles + 4;
				xM = (xM + 1) & 3;
			}

			if (cFLAG.doFlag)
			{
				mFC.xClip[xC] = mFC.cycles + 4;
				xC = (xC + 1) & 3;
			}

			mFC.cycles++;
			incPC2(2);
		}

		mVUregs.flagInfo |= ((__Status) ? 0 : (xS << 2));
		mVUregs.flagInfo |= (xM << 4);
		mVUregs.flagInfo |= ((__Clip) ? 0 : (xC << 6));
		iPC = endPC;
	}

#undef sFlagCond
#undef sHackCond

	// Scan through instructions and check if flags are read (FSxxx, FMxxx, FCxxx opcodes)
	void _mVUflagPass(u32 startPC, u32 sCount, u32 found, std::vector<u32>& v)
	{
		for (u32 i = 0; i < v.size(); i++)
		{
			if (v[i] == startPC)
				return; // Prevent infinite recursion
		}
		v.push_back(startPC);

		int oldPC = iPC;
		int oldBranch = mVUbranch;
		int aBranchAddr = 0;
		iPC = startPC / 4;
		mVUbranch = 0;
		for (int branch = 0; sCount < 4; sCount += found)
		{
			mVUregs.needExactMatch &= 7;
			incPC(1);
			// The block's result depends on this pair too, so it becomes part of its snapshot.
			s_flagPassPairs.push_back(static_cast<u16>(iPC / 2));
			mVUopU(3);
			found |= (mVUregs.needExactMatch & 8) >> 3;
			mVUregs.needExactMatch &= 7;
			if (curI & _Ebit_)
				branch = 1;
			if (curI & _Tbit_)
				branch = 6;
			if (!(curI & _Ibit_))
			{
				incPC(-1);
				mVUopL(3);
				incPC(1);
			}

			if (branch >= 2)
			{
				if ((branch == 3) || (branch == 4)) // Branches
				{
					_mVUflagPass(aBranchAddr, sCount + found, found, v);
					if (branch == 3) // Non-conditional Branch
						break;
					branch = 0;
				}
				else if (branch == 5) // JR/JARL
				{
					if (sCount + found < 4)
						mVUregs.needExactMatch |= 7;
					break;
				}
				else // E-Bit End
					break;
			}
			else if (branch == 1)
			{
				branch = 2;
			}
			if (mVUbranch)
			{
				branch = ((mVUbranch > 8) ? (5) : ((mVUbranch < 3) ? 3 : 4));
				incPC(-1);
				aBranchAddr = branchAddr();
				incPC(1);
				mVUbranch = 0;
			}
			incPC(1);
			if ((mVUregs.needExactMatch & 7) == 7)
				break;
		}
		iPC = oldPC;
		mVUbranch = oldBranch;
		mVUregs.needExactMatch &= 7;
		setCode();
	}

	void mVUflagPass(u32 startPC, u32 sCount = 0, u32 found = 0)
	{
		std::vector<u32> v;
		_mVUflagPass(startPC, sCount, found, v);
	}

	// Checks if the first ~4 instructions of a block will read flags
	void mVUsetFlagInfo()
	{
		if (mVUbranch <= 2) // B/BAL
		{
			incPC(-1);
			mVUflagPass(branchAddr());
			incPC(1);

			mVUregs.needExactMatch &= 0x7;
		}
		else if (mVUbranch <= 8) // Conditional Branch
		{
			incPC(-1); // Branch Taken
			mVUflagPass(branchAddr());
			int backupFlagInfo = mVUregs.needExactMatch;
			mVUregs.needExactMatch = 0;

			incPC(4); // Branch Not Taken
			mVUflagPass(xPC);
			incPC(-3);

			mVUregs.needExactMatch |= backupFlagInfo;
			mVUregs.needExactMatch &= 0x7;
		}
		else // JR/JALR
		{
			if (!doConstProp || !mVUlow.constJump.isValid)
				mVUregs.needExactMatch |= 0x7;
			else
				mVUflagPass((mVUlow.constJump.regValue * 8) & (mVU.microMemSize - 8));
			mVUregs.needExactMatch &= 0x7;
		}
	}

	//------------------------------------------------------------------
	// Cycles / pipeline state (x86/microVU_Compile.inl)
	//------------------------------------------------------------------

	__fi u8 optimizeReg(u8 rState) { return (rState == 1) ? 0 : rState; }
	__fi u8 calcCycles(u8 reg, u8 x) { return ((reg > x) ? (reg - x) : 0); }
	__fi u8 tCycles(u8 dest, u8 src) { return std::max(dest, src); }
	__fi void incP() { mVU.p ^= 1; }
	__fi void incQ() { mVU.q ^= 1; }

	// '1' cycles remaining equals '0' at the start of the next block, so it is dropped for nicer linking
	void mVUoptimizePipeState()
	{
		for (int i = 0; i < 32; i++)
		{
			mVUregs.VF[i].x = optimizeReg(mVUregs.VF[i].x);
			mVUregs.VF[i].y = optimizeReg(mVUregs.VF[i].y);
			mVUregs.VF[i].z = optimizeReg(mVUregs.VF[i].z);
			mVUregs.VF[i].w = optimizeReg(mVUregs.VF[i].w);
		}
		for (int i = 0; i < 16; i++)
		{
			mVUregs.VI[i] = optimizeReg(mVUregs.VI[i]);
		}
		if (mVUregs.q) { mVUregs.q = optimizeReg(mVUregs.q); if (!mVUregs.q) { incQ(); } }
		if (mVUregs.p) { mVUregs.p = optimizeReg(mVUregs.p); if (!mVUregs.p) { incP(); } }
		mVUregs.r = 0; // There are no stalls on the R-reg, so its safe to discard info
	}

	void mVUincCycles(int x)
	{
		mVUcycles += x;
		// VF[0] is a constant value (0.0 0.0 0.0 1.0)
		for (int z = 31; z > 0; z--)
		{
			mVUregs.VF[z].x = calcCycles(mVUregs.VF[z].x, x);
			mVUregs.VF[z].y = calcCycles(mVUregs.VF[z].y, x);
			mVUregs.VF[z].z = calcCycles(mVUregs.VF[z].z, x);
			mVUregs.VF[z].w = calcCycles(mVUregs.VF[z].w, x);
		}
		// VI[0] is a constant value (0)
		for (int z = 15; z > 0; z--)
		{
			mVUregs.VI[z] = calcCycles(mVUregs.VI[z], x);
		}
		if (mVUregs.q)
		{
			if (mVUregs.q > 4)
			{
				mVUregs.q = calcCycles(mVUregs.q, x);
				if (mVUregs.q <= 4)
					mVUinfo.doDivFlag = 1;
			}
			else
			{
				mVUregs.q = calcCycles(mVUregs.q, x);
			}
			if (!mVUregs.q)
				incQ();
		}
		if (mVUregs.p)
		{
			mVUregs.p = calcCycles(mVUregs.p, x);
			if (!mVUregs.p || mVUregsTemp.p)
				incP();
		}
		if (mVUregs.xgkick)
		{
			mVUregs.xgkick = calcCycles(mVUregs.xgkick, x);
			if (!mVUregs.xgkick)
			{
				mVUinfo.doXGKICK = 1;
				mVUinfo.XGKICKPC = xPC;
			}
		}
		mVUregs.r = calcCycles(mVUregs.r, x);
	}

	void cmpVFregs(microVFreg& VFreg1, microVFreg& VFreg2, bool& xVar)
	{
		if (VFreg1.reg == VFreg2.reg)
		{
			if ((VFreg1.x && VFreg2.x) || (VFreg1.y && VFreg2.y) || (VFreg1.z && VFreg2.z) || (VFreg1.w && VFreg2.w))
				xVar = 1;
		}
	}

	void mVUsetCycles()
	{
		mVUincCycles(mVUstall);
		// If upper Op && lower Op write to same VF reg:
		if ((mVUregsTemp.VFreg[0] == mVUregsTemp.VFreg[1]) && mVUregsTemp.VFreg[0])
		{
			if (mVUregsTemp.r || mVUregsTemp.VI)
				mVUlow.noWriteVF = true;
			else
				mVUlow.isNOP = true; // If lower Op doesn't modify anything else, then make it a NOP
		}
		// If lower op reads a VF reg that upper Op writes to:
		if ((mVUlow.VF_read[0].reg || mVUlow.VF_read[1].reg) && mVUup.VF_write.reg)
		{
			cmpVFregs(mVUup.VF_write, mVUlow.VF_read[0], mVUinfo.swapOps);
			cmpVFregs(mVUup.VF_write, mVUlow.VF_read[1], mVUinfo.swapOps);
		}
		// If above case is true, and upper op reads a VF reg that lower Op Writes to:
		if (mVUinfo.swapOps && ((mVUup.VF_read[0].reg || mVUup.VF_read[1].reg) && mVUlow.VF_write.reg))
		{
			cmpVFregs(mVUlow.VF_write, mVUup.VF_read[0], mVUinfo.backupVF);
			cmpVFregs(mVUlow.VF_write, mVUup.VF_read[1], mVUinfo.backupVF);
		}

		mVUregs.VF[mVUregsTemp.VFreg[0]].x = tCycles(mVUregs.VF[mVUregsTemp.VFreg[0]].x, mVUregsTemp.VF[0].x);
		mVUregs.VF[mVUregsTemp.VFreg[0]].y = tCycles(mVUregs.VF[mVUregsTemp.VFreg[0]].y, mVUregsTemp.VF[0].y);
		mVUregs.VF[mVUregsTemp.VFreg[0]].z = tCycles(mVUregs.VF[mVUregsTemp.VFreg[0]].z, mVUregsTemp.VF[0].z);
		mVUregs.VF[mVUregsTemp.VFreg[0]].w = tCycles(mVUregs.VF[mVUregsTemp.VFreg[0]].w, mVUregsTemp.VF[0].w);

		mVUregs.VF[mVUregsTemp.VFreg[1]].x = tCycles(mVUregs.VF[mVUregsTemp.VFreg[1]].x, mVUregsTemp.VF[1].x);
		mVUregs.VF[mVUregsTemp.VFreg[1]].y = tCycles(mVUregs.VF[mVUregsTemp.VFreg[1]].y, mVUregsTemp.VF[1].y);
		mVUregs.VF[mVUregsTemp.VFreg[1]].z = tCycles(mVUregs.VF[mVUregsTemp.VFreg[1]].z, mVUregsTemp.VF[1].z);
		mVUregs.VF[mVUregsTemp.VFreg[1]].w = tCycles(mVUregs.VF[mVUregsTemp.VFreg[1]].w, mVUregsTemp.VF[1].w);

		mVUregs.VI[mVUregsTemp.VIreg] = tCycles(mVUregs.VI[mVUregsTemp.VIreg], mVUregsTemp.VI);
		mVUregs.q = tCycles(mVUregs.q, mVUregsTemp.q);
		mVUregs.p = tCycles(mVUregs.p, mVUregsTemp.p);
		mVUregs.r = tCycles(mVUregs.r, mVUregsTemp.r);
		mVUregs.xgkick = tCycles(mVUregs.xgkick, mVUregsTemp.xgkick);
	}

#include "VUThreadedOps.inl"

	//------------------------------------------------------------------
	// Handler selection
	//------------------------------------------------------------------

	template <bool FLAGS, int K, int SRC, int ST>
	OpFn pickFmacCl(int cl)
	{
		switch (cl)
		{
			case CL_NONE: return &H_Single<doFmac<K, SRC, ST, CL_NONE, FLAGS>>;
			case CL_FS: return &H_Single<doFmac<K, SRC, ST, CL_FS, FLAGS>>;
			case CL_FSFT: return &H_Single<doFmac<K, SRC, ST, CL_FSFT, FLAGS>>;
			default: return &H_Single<doFmac<K, SRC, ST, CL_GEN, FLAGS>>;
		}
	}

	template <bool FLAGS, int K, int SRC>
	OpFn pickFmacSt(int st, int cl)
	{
		switch (st)
		{
			case ST_FULL: return pickFmacCl<FLAGS, K, SRC, ST_FULL>(cl);
			case ST_MASK: return pickFmacCl<FLAGS, K, SRC, ST_MASK>(cl);
			default: return pickFmacCl<FLAGS, K, SRC, ST_RES>(cl);
		}
	}

	template <bool FLAGS, int K>
	OpFn pickFmacSrc(int src, int st, int cl)
	{
		switch (src)
		{
			case S_REG: return pickFmacSt<FLAGS, K, S_REG>(st, cl);
			case S_BC: return pickFmacSt<FLAGS, K, S_BC>(st, cl);
			case S_I: return pickFmacSt<FLAGS, K, S_I>(st, cl);
			default: return pickFmacSt<FLAGS, K, S_Q>(st, cl);
		}
	}

	template <bool FLAGS>
	OpFn pickFmac(int k, int src, int st, int cl)
	{
		switch (k)
		{
			case K_ADD: return pickFmacSrc<FLAGS, K_ADD>(src, st, cl);
			case K_SUB: return pickFmacSrc<FLAGS, K_SUB>(src, st, cl);
			case K_MUL: return pickFmacSrc<FLAGS, K_MUL>(src, st, cl);
			case K_MAX: return pickFmacSrc<FLAGS, K_MAX>(src, st, cl);
			case K_MIN: return pickFmacSrc<FLAGS, K_MIN>(src, st, cl);
			case K_MADD: return pickFmacSrc<FLAGS, K_MADD>(src, st, cl);
			case K_MADDA: return pickFmacSrc<FLAGS, K_MADDA>(src, st, cl);
			default: return pickFmacSrc<FLAGS, K_MSUB>(src, st, cl);
		}
	}

	template <template <int> class Pick>
	OpFn pickByStore(int st)
	{
		switch (st)
		{
			case ST_FULL: return Pick<ST_FULL>::fn;
			case ST_MASK: return Pick<ST_MASK>::fn;
			default: return Pick<ST_RES>::fn;
		}
	}

	template <int ST>
	struct PickZero
	{
		static constexpr OpFn fn = &H_Zero<ST>;
	};
	template <int ST>
	struct PickTriAce
	{
		static constexpr OpFn fn = &H_TriAce<ST>;
	};
	template <int ST>
	struct PickOpMula
	{
		static constexpr OpFn fn = &H_OpMul<false, ST>;
	};
	template <int ST>
	struct PickOpMsub
	{
		static constexpr OpFn fn = &H_OpMul<true, ST>;
	};

	OpFn pickBrCond(int type)
	{
		switch (type)
		{
			case 3: return &H_BrCond<3>;
			case 4: return &H_BrCond<4>;
			case 5: return &H_BrCond<5>;
			case 6: return &H_BrCond<6>;
			case 7: return &H_BrCond<7>;
			default: return &H_BrCond<8>;
		}
	}

	OpFn pickCondLink(int type)
	{
		switch (type)
		{
			case 3: return &H_CondLink<3>;
			case 4: return &H_CondLink<4>;
			case 5: return &H_CondLink<5>;
			case 6: return &H_CondLink<6>;
			case 7: return &H_CondLink<7>;
			default: return &H_CondLink<8>;
		}
	}

	OpFn pickCondTPCExit(int type)
	{
		switch (type)
		{
			case 3: return &H_CondTPCExit<3>;
			case 4: return &H_CondTPCExit<4>;
			case 5: return &H_CondTPCExit<5>;
			case 6: return &H_CondTPCExit<6>;
			case 7: return &H_CondTPCExit<7>;
			default: return &H_CondTPCExit<8>;
		}
	}

#define PICK_FULL(H) ((_X_Y_Z_W == 0xf) ? static_cast<OpFn>(&H<true>) : static_cast<OpFn>(&H<false>))

	//------------------------------------------------------------------
	// Op emission
	//------------------------------------------------------------------

	Op& emit(OpFn fn)
	{
		s_ops.emplace_back();
		Op& o = s_ops.back();
		o.fn = fn;
		o.u = 0;
		return o;
	}

	size_t emitIndex(OpFn fn)
	{
		emit(fn);
		return s_ops.size() - 1;
	}

	// Relative skip from a T-bit test to the first op after its exit sequence
	void patchSkip(size_t idx)
	{
		s_ops[idx].w0 = static_cast<u16>(s_ops.size() - idx);
	}

	bool flagsWanted() { return sFLAG.doFlag || mFLAG.doFlag; }

	u8 flagIndices()
	{
		return static_cast<u8>(sFLAG.write | (sFLAG.lastWrite << 2) | (mFLAG.write << 4));
	}

	u8 flagMode()
	{
		return (sFLAG.doNonSticky ? 1 : 0) | (CHECK_VUOVERFLOWHACK ? 2 : 0);
	}

	void emitFlags(u32 dest)
	{
		if (!flagsWanted())
			return;
		OpFn fn = sFLAG.doFlag ? (mFLAG.doFlag ? &H_Flags<true, true> : &H_Flags<true, false>) : &H_Flags<false, true>;
		Op& o = emit(fn);
		o.a = static_cast<u8>(dest == 0 ? 0xff : dest);
		o.b = _X_Y_Z_W;
		o.c = flagIndices();
		o.d = flagMode();
	}

	int storeKind(u32 dest) { return (dest == 0) ? ST_RES : ((_X_Y_Z_W == 0xf) ? ST_FULL : ST_MASK); }

	// A VF0 destination only matters for the flags computed from it.
	bool resultNeeded(u32 dest, bool flags) { return dest != 0 || (flags && flagsWanted()); }

	u8 extraClampBits(bool fsZero, bool ftZero)
	{
		if (!clampE)
			return 0;
		return CG_E | (CHECK_VU_SIGN_OVERFLOW(1) ? CG_ESIGN : 0) | (ftZero ? CG_E_NOFT : 0) | (fsZero ? CG_E_NOFS : 0);
	}

	enum clampModes
	{
		cFt = 0x01, // Clamp Ft / I-reg / Q-reg
		cFs = 0x02, // Clamp Fs
		cACC = 0x04,
	};

	/// FMAC body for opCase 1-4 (REG/BC/I/Q), following mVUclamp2/clampOp register rules.
	void emitFmac(int kind, int opCase, u32 dest, int clampType, bool flags)
	{
		if (!resultNeeded(dest, flags))
			return;

		const int src = opCase - 1;
		// checkVFClamp(): registers loaded from VF0 and the I register are never clamped.
		const bool ftClampable = (src == S_REG) ? (_Ft_ != 0) : (src == S_I) ? EmuConfig.Gamefixes.IbitHack : true;
		const int cm = clampE ? 0 : (CHECK_VU_SIGN_OVERFLOW(1) ? 2 : (CHECK_VU_OVERFLOW(1) ? 1 : 0));
		const int fsC = ((clampType & cFs) && _Fs_ != 0) ? cm : 0;
		const int ftC = ((clampType & cFt) && ftClampable) ? cm : 0;

		int cl;
		u8 h = 0;
		if (clampE && kind != K_MAX && kind != K_MIN)
		{
			cl = CL_GEN;
			h = extraClampBits(_Fs_ == 0, !ftClampable);
		}
		else if (fsC == 0 && ftC == 0)
			cl = CL_NONE;
		else if (fsC == 1 && ftC == 0)
			cl = CL_FS;
		else if (fsC == 1 && ftC == 1)
			cl = CL_FSFT;
		else
		{
			cl = CL_GEN;
			h = (fsC == 1 ? CG_FS_MM : (fsC == 2 ? CG_FS_SG : 0)) | (ftC == 1 ? CG_FT_MM : (ftC == 2 ? CG_FT_SG : 0));
		}

		const bool combined = flags && sFLAG.doFlag && mFLAG.doFlag;
		const int store = storeKind(dest);
		Op& o = emit(combined ? pickFmac<true>(kind, src, store, cl) : pickFmac<false>(kind, src, store, cl));
		o.a = static_cast<u8>(dest);
		o.b = _Fs_;
		o.c = static_cast<u8>((src == S_Q) ? mVUinfo.readQ : _Ft_);
		o.d = _X_Y_Z_W;
		o.e = _bc_;
		o.h = h;
		if (combined)
		{
			// Pack both writes into the FMAC's unused bytes to avoid a second
			// dispatch and a register-file load right after the store.
			o.f = flagIndices();
			o.g = flagMode();
		}
		else if (flags)
			emitFlags(dest);
	}

	void emitSetBr(u32 slot, u32 value)
	{
		Op& o = emit(&H_SetBr);
		o.a = static_cast<u8>(slot);
		o.hi = value;
	}

	void mVUdivSet()
	{
		if (mVUinfo.doDivFlag)
		{
			Op& o = emit(&H_Single<doDivSet>);
			o.a = sFLAG.write;
			o.b = sFLAG.lastWrite;
			o.c = sFLAG.doFlag ? 1 : 0;
		}
	}

	void emitXgkickDelay() { emit(&H_XgkickDelay); }

	//------------------------------------------------------------------
	// Upper instructions (x86/microVU_Upper.inl)
	//------------------------------------------------------------------

	void setupPass1(int opCase, bool isACC, bool noFlagUpdate)
	{
		opCase1 { mVUanalyzeFMAC1(((isACC) ? 0 : _Fd_), _Fs_, _Ft_); }
		opCase2 { mVUanalyzeFMAC3(((isACC) ? 0 : _Fd_), _Fs_, _Ft_); }
		opCase3 { mVUanalyzeFMAC1(((isACC) ? 0 : _Fd_), _Fs_, 0); }
		opCase4 { mVUanalyzeFMAC1(((isACC) ? 0 : _Fd_), _Fs_, 0); }

		if (noFlagUpdate) // Max/Min Ops
			sFLAG.doFlag = false;
	}

	// Safer to force 0 as the result for X minus X than to do actual subtraction
	bool doSafeSub(int opCase, int opType, bool isACC)
	{
		opCase1
		{
			if ((opType == 1) && (_Ft_ == _Fs_) && (opCase == 1)) // Don't do this with BC's!
			{
				const u32 dest = isACC ? 64 : _Fd_;
				if (resultNeeded(dest, true))
				{
					Op& o = emit(pickByStore<PickZero>(storeKind(dest)));
					o.a = static_cast<u8>(dest);
					o.d = _X_Y_Z_W;
				}
				emitFlags(dest);
				return true;
			}
		}
		return false;
	}

	constexpr int kFmacaKind[6] = {K_ADD, K_SUB, K_MUL, K_MAX, K_MIN, K_ADD};

	// Normal FMAC Opcodes
	void mVU_FMACa(int recPass, int opCase, int opType, bool isACC, int clampType)
	{
		pass1 { setupPass1(opCase, isACC, ((opType == 3) || (opType == 4))); }
		pass2
		{
			if (doSafeSub(opCase, opType, isACC))
				return;

			const u32 dest = isACC ? 64 : _Fd_;
			const bool flags = isACC || opType < 3 || opType == 5;
			if (opType == 5 && _XYZW_SS && CHECK_VUADDSUBHACK)
			{
				if (resultNeeded(dest, flags))
				{
					Op& o = emit(pickByStore<PickTriAce>(dest == 0 ? ST_RES : ST_MASK));
					o.a = static_cast<u8>(dest);
					o.b = _Fs_;
					o.d = _X_Y_Z_W;
					o.e = offsetReg;
				}
				emitFlags(dest);
			}
			else
			{
				emitFmac(kFmacaKind[opType], opCase, dest, clampType, flags);
			}
		}
		pass4
		{
			if ((opType != 3) && (opType != 4))
				mVUregs.needExactMatch |= 8;
		}
	}

	// MADDA/MSUBA Opcodes
	void mVU_FMACb(int recPass, int opCase, int opType, int clampType)
	{
		pass1 { setupPass1(opCase, true, false); }
		pass2
		{
			emitFmac(opType == 0 ? K_MADDA : K_MSUB, opCase, 64, clampType, true);
		}
		pass4 { mVUregs.needExactMatch |= 8; }
	}

	// MADD Opcodes
	void mVU_FMACc(int recPass, int opCase, int clampType)
	{
		pass1 { setupPass1(opCase, false, false); }
		pass2
		{
			emitFmac(K_MADD, opCase, _Fd_, clampType, true);
		}
		pass4 { mVUregs.needExactMatch |= 8; }
	}

	// MSUB Opcodes
	void mVU_FMACd(int recPass, int opCase, int clampType)
	{
		pass1 { setupPass1(opCase, false, false); }
		pass2
		{
			emitFmac(K_MSUB, opCase, _Fd_, clampType, true);
		}
		pass4 { mVUregs.needExactMatch |= 8; }
	}

	mVUop(mVU_ABS)
	{
		pass1 { mVUanalyzeFMAC2(_Fs_, _Ft_); }
		pass2
		{
			if (!_Ft_)
				return;
			Op& o = emit(PICK_FULL(H_Abs));
			o.a = _Ft_;
			o.b = _Fs_;
			o.d = _X_Y_Z_W;
		}
	}

	void emitOpMul(bool msub, u32 dest)
	{
		if (!resultNeeded(dest, true))
			return;
		Op& o = emit(msub ? pickByStore<PickOpMsub>(storeKind(dest)) : pickByStore<PickOpMula>(storeKind(dest)));
		o.a = static_cast<u8>(dest);
		o.b = _Fs_;
		o.c = _Ft_;
		o.d = _X_Y_Z_W;
		o.h = extraClampBits(_Fs_ == 0, _Ft_ == 0);
	}

	mVUop(mVU_OPMULA)
	{
		pass1 { mVUanalyzeFMAC1(0, _Fs_, _Ft_); }
		pass2
		{
			emitOpMul(false, 64);
			emitFlags(64);
		}
		pass4 { mVUregs.needExactMatch |= 8; }
	}

	mVUop(mVU_OPMSUB)
	{
		pass1 { mVUanalyzeFMAC1(_Fd_, _Fs_, _Ft_); }
		pass2
		{
			emitOpMul(true, _Fd_);
			emitFlags(_Fd_);
		}
		pass4 { mVUregs.needExactMatch |= 8; }
	}

	template <int SC>
	void mVU_FTOIx(int recPass)
	{
		pass1 { mVUanalyzeFMAC2(_Fs_, _Ft_); }
		pass2
		{
			if (!_Ft_)
				return;
			Op& o = emit((_X_Y_Z_W == 0xf) ? static_cast<OpFn>(&H_Single<doFtoi<SC, true>>) : static_cast<OpFn>(&H_Single<doFtoi<SC, false>>));
			o.a = _Ft_;
			o.b = _Fs_;
			o.d = _X_Y_Z_W;
		}
	}

	template <int SC>
	void mVU_ITOFx(int recPass)
	{
		pass1 { mVUanalyzeFMAC2(_Fs_, _Ft_); }
		pass2
		{
			if (!_Ft_)
				return;
			Op& o = emit((_X_Y_Z_W == 0xf) ? static_cast<OpFn>(&H_Single<doItof<SC, true>>) : static_cast<OpFn>(&H_Single<doItof<SC, false>>));
			o.a = _Ft_;
			o.b = _Fs_;
			o.d = _X_Y_Z_W;
		}
	}

	mVUop(mVU_CLIP)
	{
		pass1 { mVUanalyzeFMAC4(_Fs_, _Ft_); }
		pass2
		{
			Op& o = emit(&H_Clip);
			o.a = _Fs_;
			o.b = _Ft_;
			o.c = cFLAG.write;
			o.d = cFLAG.lastWrite;
		}
	}

	mVUop(mVU_ADD)    { mVU_FMACa(recPass, 1, 0, false, 0); }
	mVUop(mVU_ADDi)   { mVU_FMACa(recPass, 3, 5, false, 0); }
	mVUop(mVU_ADDq)   { mVU_FMACa(recPass, 4, 0, false, 0); }
	mVUop(mVU_ADDx)   { mVU_FMACa(recPass, 2, 0, false, 0); }
	mVUop(mVU_ADDy)   { mVU_FMACa(recPass, 2, 0, false, 0); }
	mVUop(mVU_ADDz)   { mVU_FMACa(recPass, 2, 0, false, 0); }
	mVUop(mVU_ADDw)   { mVU_FMACa(recPass, 2, 0, false, 0); }
	mVUop(mVU_ADDA)   { mVU_FMACa(recPass, 1, 0, true, 0); }
	mVUop(mVU_ADDAi)  { mVU_FMACa(recPass, 3, 0, true, 0); }
	mVUop(mVU_ADDAq)  { mVU_FMACa(recPass, 4, 0, true, 0); }
	mVUop(mVU_ADDAx)  { mVU_FMACa(recPass, 2, 0, true, 0); }
	mVUop(mVU_ADDAy)  { mVU_FMACa(recPass, 2, 0, true, 0); }
	mVUop(mVU_ADDAz)  { mVU_FMACa(recPass, 2, 0, true, 0); }
	mVUop(mVU_ADDAw)  { mVU_FMACa(recPass, 2, 0, true, 0); }
	mVUop(mVU_SUB)    { mVU_FMACa(recPass, 1, 1, false, (_XYZW_PS) ? (cFs | cFt) : 0); }
	mVUop(mVU_SUBi)   { mVU_FMACa(recPass, 3, 1, false, (_XYZW_PS) ? (cFs | cFt) : 0); }
	mVUop(mVU_SUBq)   { mVU_FMACa(recPass, 4, 1, false, (_XYZW_PS) ? (cFs | cFt) : 0); }
	mVUop(mVU_SUBx)   { mVU_FMACa(recPass, 2, 1, false, (_XYZW_PS) ? (cFs | cFt) : 0); }
	mVUop(mVU_SUBy)   { mVU_FMACa(recPass, 2, 1, false, (_XYZW_PS) ? (cFs | cFt) : 0); }
	mVUop(mVU_SUBz)   { mVU_FMACa(recPass, 2, 1, false, (_XYZW_PS) ? (cFs | cFt) : 0); }
	mVUop(mVU_SUBw)   { mVU_FMACa(recPass, 2, 1, false, (_XYZW_PS) ? (cFs | cFt) : 0); }
	mVUop(mVU_SUBA)   { mVU_FMACa(recPass, 1, 1, true, 0); }
	mVUop(mVU_SUBAi)  { mVU_FMACa(recPass, 3, 1, true, 0); }
	mVUop(mVU_SUBAq)  { mVU_FMACa(recPass, 4, 1, true, 0); }
	mVUop(mVU_SUBAx)  { mVU_FMACa(recPass, 2, 1, true, 0); }
	mVUop(mVU_SUBAy)  { mVU_FMACa(recPass, 2, 1, true, 0); }
	mVUop(mVU_SUBAz)  { mVU_FMACa(recPass, 2, 1, true, 0); }
	mVUop(mVU_SUBAw)  { mVU_FMACa(recPass, 2, 1, true, 0); }
	mVUop(mVU_MUL)    { mVU_FMACa(recPass, 1, 2, false, (_XYZW_PS) ? (cFs | cFt) : cFs); }
	mVUop(mVU_MULi)   { mVU_FMACa(recPass, 3, 2, false, (_XYZW_PS) ? (cFs | cFt) : cFs); }
	mVUop(mVU_MULq)   { mVU_FMACa(recPass, 4, 2, false, (_XYZW_PS) ? (cFs | cFt) : cFs); }
	mVUop(mVU_MULx)   { mVU_FMACa(recPass, 2, 2, false, (_XYZW_PS) ? (cFs | cFt) : cFs); }
	mVUop(mVU_MULy)   { mVU_FMACa(recPass, 2, 2, false, (_XYZW_PS) ? (cFs | cFt) : cFs); }
	mVUop(mVU_MULz)   { mVU_FMACa(recPass, 2, 2, false, (_XYZW_PS) ? (cFs | cFt) : cFs); }
	mVUop(mVU_MULw)   { mVU_FMACa(recPass, 2, 2, false, (_XYZW_PS) ? (cFs | cFt) : cFs); }
	mVUop(mVU_MULA)   { mVU_FMACa(recPass, 1, 2, true, 0); }
	mVUop(mVU_MULAi)  { mVU_FMACa(recPass, 3, 2, true, 0); }
	mVUop(mVU_MULAq)  { mVU_FMACa(recPass, 4, 2, true, 0); }
	mVUop(mVU_MULAx)  { mVU_FMACa(recPass, 2, 2, true, cFs); }
	mVUop(mVU_MULAy)  { mVU_FMACa(recPass, 2, 2, true, cFs); }
	mVUop(mVU_MULAz)  { mVU_FMACa(recPass, 2, 2, true, cFs); }
	mVUop(mVU_MULAw)  { mVU_FMACa(recPass, 2, 2, true, (_XYZW_PS) ? (cFs | cFt) : cFs); }
	mVUop(mVU_MADD)   { mVU_FMACc(recPass, 1, 0); }
	mVUop(mVU_MADDi)  { mVU_FMACc(recPass, 3, 0); }
	mVUop(mVU_MADDq)  { mVU_FMACc(recPass, 4, 0); }
	mVUop(mVU_MADDx)  { mVU_FMACc(recPass, 2, cFs); }
	mVUop(mVU_MADDy)  { mVU_FMACc(recPass, 2, cFs); }
	mVUop(mVU_MADDz)  { mVU_FMACc(recPass, 2, cFs); }
	mVUop(mVU_MADDw)  { mVU_FMACc(recPass, 2, cFs); }
	mVUop(mVU_MADDA)  { mVU_FMACb(recPass, 1, 0, 0); }
	mVUop(mVU_MADDAi) { mVU_FMACb(recPass, 3, 0, 0); }
	mVUop(mVU_MADDAq) { mVU_FMACb(recPass, 4, 0, 0); }
	mVUop(mVU_MADDAx) { mVU_FMACb(recPass, 2, 0, cFs); }
	mVUop(mVU_MADDAy) { mVU_FMACb(recPass, 2, 0, cFs); }
	mVUop(mVU_MADDAz) { mVU_FMACb(recPass, 2, 0, cFs); }
	mVUop(mVU_MADDAw) { mVU_FMACb(recPass, 2, 0, cFs); }
	mVUop(mVU_MSUB)   { mVU_FMACd(recPass, 1, 0); }
	mVUop(mVU_MSUBi)  { mVU_FMACd(recPass, 3, 0); }
	mVUop(mVU_MSUBq)  { mVU_FMACd(recPass, 4, 0); }
	mVUop(mVU_MSUBx)  { mVU_FMACd(recPass, 2, 0); }
	mVUop(mVU_MSUBy)  { mVU_FMACd(recPass, 2, 0); }
	mVUop(mVU_MSUBz)  { mVU_FMACd(recPass, 2, 0); }
	mVUop(mVU_MSUBw)  { mVU_FMACd(recPass, 2, 0); }
	mVUop(mVU_MSUBA)  { mVU_FMACb(recPass, 1, 1, 0); }
	mVUop(mVU_MSUBAi) { mVU_FMACb(recPass, 3, 1, 0); }
	mVUop(mVU_MSUBAq) { mVU_FMACb(recPass, 4, 1, 0); }
	mVUop(mVU_MSUBAx) { mVU_FMACb(recPass, 2, 1, 0); }
	mVUop(mVU_MSUBAy) { mVU_FMACb(recPass, 2, 1, 0); }
	mVUop(mVU_MSUBAz) { mVU_FMACb(recPass, 2, 1, 0); }
	mVUop(mVU_MSUBAw) { mVU_FMACb(recPass, 2, 1, 0); }
	mVUop(mVU_MAX)    { mVU_FMACa(recPass, 1, 3, false, 0); }
	mVUop(mVU_MAXi)   { mVU_FMACa(recPass, 3, 3, false, 0); }
	mVUop(mVU_MAXx)   { mVU_FMACa(recPass, 2, 3, false, 0); }
	mVUop(mVU_MAXy)   { mVU_FMACa(recPass, 2, 3, false, 0); }
	mVUop(mVU_MAXz)   { mVU_FMACa(recPass, 2, 3, false, 0); }
	mVUop(mVU_MAXw)   { mVU_FMACa(recPass, 2, 3, false, 0); }
	mVUop(mVU_MINI)   { mVU_FMACa(recPass, 1, 4, false, 0); }
	mVUop(mVU_MINIi)  { mVU_FMACa(recPass, 3, 4, false, 0); }
	mVUop(mVU_MINIx)  { mVU_FMACa(recPass, 2, 4, false, 0); }
	mVUop(mVU_MINIy)  { mVU_FMACa(recPass, 2, 4, false, 0); }
	mVUop(mVU_MINIz)  { mVU_FMACa(recPass, 2, 4, false, 0); }
	mVUop(mVU_MINIw)  { mVU_FMACa(recPass, 2, 4, false, 0); }
	mVUop(mVU_FTOI0)  { mVU_FTOIx<0>(recPass); }
	mVUop(mVU_FTOI4)  { mVU_FTOIx<1>(recPass); }
	mVUop(mVU_FTOI12) { mVU_FTOIx<2>(recPass); }
	mVUop(mVU_FTOI15) { mVU_FTOIx<3>(recPass); }
	mVUop(mVU_ITOF0)  { mVU_ITOFx<0>(recPass); }
	mVUop(mVU_ITOF4)  { mVU_ITOFx<1>(recPass); }
	mVUop(mVU_ITOF12) { mVU_ITOFx<2>(recPass); }
	mVUop(mVU_ITOF15) { mVU_ITOFx<3>(recPass); }
	mVUop(mVU_NOP)    {}

	//------------------------------------------------------------------
	// Lower instructions (x86/microVU_Lower.inl)
	//------------------------------------------------------------------

	u8 divBits(bool hasFs)
	{
		const bool resClamp = ((!clampE && CHECK_VU_OVERFLOW(1)) || clampE) && (!hasFs || _Fs_ != 0);
		return (resClamp ? 1 : 0) | (clampE ? 2 : 0) | (CHECK_VU_SIGN_OVERFLOW(1) ? 4 : 0) | (_Fs_ == 0 ? 8 : 0) | (_Ft_ == 0 ? 16 : 0);
	}

	mVUop(mVU_DIV)
	{
		pass1 { mVUanalyzeFDIV(_Fs_, _Fsf_, _Ft_, _Ftf_, 7); }
		pass2
		{
			Op& o = emit(&H_Div);
			o.a = _Fs_;
			o.b = _Fsf_;
			o.c = _Ft_;
			o.d = _Ftf_;
			o.e = static_cast<u8>(mVUinfo.writeQ);
			o.f = divBits(true);
		}
	}

	mVUop(mVU_SQRT)
	{
		pass1 { mVUanalyzeFDIV(0, 0, _Ft_, _Ftf_, 7); }
		pass2
		{
			Op& o = emit(&H_Sqrt);
			o.c = _Ft_;
			o.d = _Ftf_;
			o.e = static_cast<u8>(mVUinfo.writeQ);
			o.f = CHECK_VU_OVERFLOW(1) ? 1 : 0;
		}
	}

	mVUop(mVU_RSQRT)
	{
		pass1 { mVUanalyzeFDIV(_Fs_, _Fsf_, _Ft_, _Ftf_, 13); }
		pass2
		{
			Op& o = emit(&H_Rsqrt);
			o.a = _Fs_;
			o.b = _Fsf_;
			o.c = _Ft_;
			o.d = _Ftf_;
			o.e = static_cast<u8>(mVUinfo.writeQ);
			o.f = divBits(true);
		}
	}

	template <int KIND>
	void emitEfu(bool lane)
	{
		Op& o = emit(&H_Efu<KIND>);
		o.a = _Fs_;
		o.b = lane ? _Fsf_ : 0;
		o.c = static_cast<u8>(2 + mVUinfo.writeP);
		o.d = (clampE ? 1 : 0) | (CHECK_VU_SIGN_OVERFLOW(1) ? 2 : 0);
	}

#define mVUefu1(name, kind, cycles) \
	mVUop(name) \
	{ \
		pass1 \
		{ \
			if (isVU0) \
			{ \
				mVUlow.isNOP = true; \
				return; \
			} \
			mVUanalyzeEFU1(_Fs_, _Fsf_, cycles); \
		} \
		pass2 { emitEfu<kind>(true); } \
	}

#define mVUefu2(name, kind, cycles) \
	mVUop(name) \
	{ \
		pass1 \
		{ \
			if (isVU0) \
			{ \
				mVUlow.isNOP = true; \
				return; \
			} \
			mVUanalyzeEFU2(_Fs_, cycles); \
		} \
		pass2 { emitEfu<kind>(false); } \
	}

	mVUefu1(mVU_EATAN, EF_ATAN, 54)
	mVUefu2(mVU_EATANxy, EF_ATANXY, 54)
	mVUefu2(mVU_EATANxz, EF_ATANXZ, 54)
	mVUefu1(mVU_EEXP, EF_EXP, 44)
	mVUefu2(mVU_ELENG, EF_LENG, 18)
	mVUefu1(mVU_ERCPR, EF_RCPR, 12)
	mVUefu2(mVU_ERLENG, EF_RLENG, 24)
	mVUefu2(mVU_ERSADD, EF_RSADD, 18)
	mVUefu1(mVU_ERSQRT, EF_RSQRT, 18)
	mVUefu2(mVU_ESADD, EF_SADD, 11)
	mVUefu1(mVU_ESIN, EF_SIN, 29)
	mVUefu1(mVU_ESQRT, EF_SQRT, 12)
	mVUefu2(mVU_ESUM, EF_SUM, 12)

#undef mVUefu1
#undef mVUefu2

	void emitFcCompare(OpFn fn)
	{
		Op& o = emit(fn);
		o.a = cFLAG.read;
		o.hi = _Imm24_;
	}

	mVUop(mVU_FCAND)
	{
		pass1 { mVUanalyzeCflag(1); }
		pass2 { emitFcCompare(&H_FcAnd); }
		pass4 { mVUregs.needExactMatch |= 4; }
	}

	mVUop(mVU_FCEQ)
	{
		pass1 { mVUanalyzeCflag(1); }
		pass2 { emitFcCompare(&H_FcEq); }
		pass4 { mVUregs.needExactMatch |= 4; }
	}

	mVUop(mVU_FCGET)
	{
		pass1 { mVUanalyzeCflag(_It_); }
		pass2
		{
			if (!_It_)
				return;
			Op& o = emit(&H_FcGet);
			o.a = cFLAG.read;
			o.b = _It_;
		}
		pass4 { mVUregs.needExactMatch |= 4; }
	}

	mVUop(mVU_FCOR)
	{
		pass1 { mVUanalyzeCflag(1); }
		pass2 { emitFcCompare(&H_FcOr); }
		pass4 { mVUregs.needExactMatch |= 4; }
	}

	mVUop(mVU_FCSET)
	{
		pass1 { cFLAG.doFlag = true; }
		pass2
		{
			Op& o = emit(&H_FcSet);
			o.a = cFLAG.write;
			o.hi = _Imm24_;
		}
	}

	void emitFm(OpFn fn)
	{
		Op& o = emit(fn);
		o.a = mFLAG.read;
		o.b = _Is_;
		o.c = _It_;
	}

	mVUop(mVU_FMAND)
	{
		pass1 { mVUanalyzeMflag(_Is_, _It_); }
		pass2 { emitFm(&H_FmAnd); }
		pass4 { mVUregs.needExactMatch |= 2; }
	}

	mVUop(mVU_FMEQ)
	{
		pass1 { mVUanalyzeMflag(_Is_, _It_); }
		pass2 { emitFm(&H_FmEq); }
		pass4 { mVUregs.needExactMatch |= 2; }
	}

	mVUop(mVU_FMOR)
	{
		pass1 { mVUanalyzeMflag(_Is_, _It_); }
		pass2 { emitFm(&H_FmOr); }
		pass4 { mVUregs.needExactMatch |= 2; }
	}

	void emitFsLogic(OpFn fn)
	{
		Op& o = emit(fn);
		o.a = sFLAG.read;
		o.b = _It_;
		o.w1 = static_cast<u16>(_Imm12_);
	}

	mVUop(mVU_FSAND)
	{
		pass1 { mVUanalyzeSflag(_It_); }
		pass2 { emitFsLogic(&H_FsAnd); }
		pass4 { mVUregs.needExactMatch |= 1; }
	}

	mVUop(mVU_FSOR)
	{
		pass1 { mVUanalyzeSflag(_It_); }
		pass2 { emitFsLogic(&H_FsOr); }
		pass4 { mVUregs.needExactMatch |= 1; }
	}

	mVUop(mVU_FSEQ)
	{
		pass1 { mVUanalyzeSflag(_It_); }
		pass2
		{
			u32 imm = 0;
			if (_Imm12_ & 0x0001) imm |= 0x0000f00; // Z
			if (_Imm12_ & 0x0002) imm |= 0x000f000; // S
			if (_Imm12_ & 0x0004) imm |= 0x0010000; // U
			if (_Imm12_ & 0x0008) imm |= 0x0020000; // O
			if (_Imm12_ & 0x0010) imm |= 0x0040000; // I
			if (_Imm12_ & 0x0020) imm |= 0x0080000; // D
			if (_Imm12_ & 0x0040) imm |= 0x000000f; // ZS
			if (_Imm12_ & 0x0080) imm |= 0x00000f0; // SS
			if (_Imm12_ & 0x0100) imm |= 0x0400000; // US
			if (_Imm12_ & 0x0200) imm |= 0x0800000; // OS
			if (_Imm12_ & 0x0400) imm |= 0x1000000; // IS
			if (_Imm12_ & 0x0800) imm |= 0x2000000; // DS
			Op& o = emit(&H_FsEq);
			o.a = sFLAG.read;
			o.b = _It_;
			o.hi = imm;
		}
		pass4 { mVUregs.needExactMatch |= 1; }
	}

	mVUop(mVU_FSSET)
	{
		pass1 { mVUanalyzeFSSET(); }
		pass2
		{
			u32 imm = 0;
			if (_Imm12_ & 0x0040) imm |= 0x000000f; // ZS
			if (_Imm12_ & 0x0080) imm |= 0x00000f0; // SS
			if (_Imm12_ & 0x0100) imm |= 0x0400000; // US
			if (_Imm12_ & 0x0200) imm |= 0x0800000; // OS
			if (_Imm12_ & 0x0400) imm |= 0x1000000; // IS
			if (_Imm12_ & 0x0800) imm |= 0x2000000; // DS
			Op& o = emit(&H_FsSet);
			o.a = sFLAG.write;
			o.b = sFLAG.lastWrite;
			o.c = !(sFLAG.doFlag || mVUinfo.doDivFlag) ? 1 : 0;
			o.hi = imm;
		}
	}

	void emitIalu(OpFn fn)
	{
		Op& o = emit(fn);
		o.a = _Id_;
		o.b = _Is_;
		o.c = _It_;
	}

	void emitIaddi(u32 imm)
	{
		Op& o = emit(&H_Single<doIAddI>);
		o.a = _It_;
		o.b = _Is_;
		o.w2 = static_cast<u16>(imm);
	}

	mVUop(mVU_IADD)
	{
		pass1 { mVUanalyzeIALU1(_Id_, _Is_, _It_); }
		pass2 { emitIalu(&H_Single<doIAdd>); }
	}

	mVUop(mVU_IADDI)
	{
		pass1 { mVUanalyzeIADDI(_Is_, _It_, _Imm5_); }
		pass2 { emitIaddi(static_cast<u32>(_Imm5_)); }
	}

	mVUop(mVU_IADDIU)
	{
		pass1 { mVUanalyzeIADDI(_Is_, _It_, _Imm15_); }
		pass2 { emitIaddi(_Imm15_); }
	}

	mVUop(mVU_IAND)
	{
		pass1 { mVUanalyzeIALU1(_Id_, _Is_, _It_); }
		pass2 { emitIalu(&H_IAnd); }
	}

	mVUop(mVU_IOR)
	{
		pass1 { mVUanalyzeIALU1(_Id_, _Is_, _It_); }
		pass2 { emitIalu(&H_IOr); }
	}

	mVUop(mVU_ISUB)
	{
		pass1 { mVUanalyzeIALU1(_Id_, _Is_, _It_); }
		pass2 { emitIalu(&H_ISub); }
	}

	mVUop(mVU_ISUBIU)
	{
		pass1 { mVUanalyzeIALU2(_Is_, _It_); }
		pass2 { emitIaddi(0u - _Imm15_); }
	}

	void emitVFMove(OpFn fn, u32 src)
	{
		Op& o = emit(fn);
		o.a = _Ft_;
		o.b = static_cast<u8>(src);
		o.d = _X_Y_Z_W;
	}

	mVUop(mVU_MFIR)
	{
		pass1
		{
			if (!_Ft_)
				mVUlow.isNOP = true;
			analyzeVIreg1(_Is_, mVUlow.VI_read[0]);
			analyzeReg2(_Ft_, mVUlow.VF_write, 1);
		}
		pass2 { emitVFMove(PICK_FULL(H_MFIR), _Is_); }
	}

	mVUop(mVU_MFP)
	{
		pass1
		{
			if (isVU0)
			{
				mVUlow.isNOP = true;
				return;
			}
			mVUanalyzeMFP(_Ft_);
		}
		pass2 { emitVFMove(PICK_FULL(H_MFP), static_cast<u32>(mVUinfo.readP)); }
	}

	mVUop(mVU_MOVE)
	{
		pass1 { mVUanalyzeMOVE(_Fs_, _Ft_); }
		pass2 { emitVFMove(PICK_FULL(H_Move), _Fs_); }
	}

	mVUop(mVU_MR32)
	{
		pass1 { mVUanalyzeMR32(_Fs_, _Ft_); }
		pass2 { emitVFMove(PICK_FULL(H_MR32), _Fs_); }
	}

	mVUop(mVU_MTIR)
	{
		pass1
		{
			if (!_It_)
				mVUlow.isNOP = true;
			analyzeReg5(_Fs_, _Fsf_, mVUlow.VF_read[0]);
			analyzeVIreg2(_It_, mVUlow.VI_write, 1);
		}
		pass2
		{
			Op& o = emit(&H_MTIR);
			o.a = _It_;
			o.b = _Fs_;
			o.c = _Fsf_;
		}
	}

	mVUop(mVU_ILW)
	{
		pass1
		{
			if (!_It_)
				mVUlow.isNOP = true;
			analyzeVIreg1(_Is_, mVUlow.VI_read[0]);
			analyzeVIreg2(_It_, mVUlow.VI_write, 4);
		}
		pass2
		{
			Op& o = emit(&H_ILW);
			o.a = _It_;
			o.b = _Is_;
			o.d = offsetSS;
			o.w2 = static_cast<u16>(_Imm11_);
		}
	}

	mVUop(mVU_ILWR)
	{
		pass1
		{
			if (!_It_)
				mVUlow.isNOP = true;
			analyzeVIreg1(_Is_, mVUlow.VI_read[0]);
			analyzeVIreg2(_It_, mVUlow.VI_write, 4);
		}
		pass2
		{
			Op& o = emit(&H_ILWR);
			o.a = _It_;
			o.b = _Is_;
			o.d = offsetSS;
		}
	}

	mVUop(mVU_ISW)
	{
		pass1
		{
			mVUlow.isMemWrite = true;
			analyzeVIreg1(_Is_, mVUlow.VI_read[0]);
			analyzeVIreg1(_It_, mVUlow.VI_read[1]);
		}
		pass2
		{
			Op& o = emit(&H_ISW);
			o.a = _It_;
			o.b = _Is_;
			o.d = _X_Y_Z_W;
			o.w2 = static_cast<u16>(_Imm11_);
		}
	}

	mVUop(mVU_ISWR)
	{
		pass1
		{
			mVUlow.isMemWrite = true;
			analyzeVIreg1(_Is_, mVUlow.VI_read[0]);
			analyzeVIreg1(_It_, mVUlow.VI_read[1]);
		}
		pass2
		{
			Op& o = emit(&H_ISWR);
			o.a = _It_;
			o.b = _Is_;
			o.d = _X_Y_Z_W;
		}
	}

	void emitLoadStore(OpFn fn, u32 vf, u32 vi)
	{
		Op& o = emit(fn);
		o.a = static_cast<u8>(vf);
		o.b = static_cast<u8>(vi);
		o.c = mVUlow.noWriteVF ? 1 : 0;
		o.d = _X_Y_Z_W;
		o.w2 = static_cast<u16>(_Imm11_);
	}

	mVUop(mVU_LQ)
	{
		pass1 { mVUanalyzeLQ(_Ft_, _Is_, false); }
		pass2 { emitLoadStore((_X_Y_Z_W == 0xf) ? &H_Single<doLQ<true>> : &H_Single<doLQ<false>>, _Ft_, _Is_); }
	}

	mVUop(mVU_LQD)
	{
		pass1 { mVUanalyzeLQ(_Ft_, _Is_, true); }
		pass2 { emitLoadStore(PICK_FULL(H_LQD), _Ft_, _Is_); }
	}

	mVUop(mVU_LQI)
	{
		pass1 { mVUanalyzeLQ(_Ft_, _Is_, true); }
		pass2 { emitLoadStore(PICK_FULL(H_LQI), _Ft_, _Is_); }
	}

	mVUop(mVU_SQ)
	{
		pass1 { mVUanalyzeSQ(_Fs_, _It_, false); }
		pass2 { emitLoadStore((_X_Y_Z_W == 0xf) ? &H_Single<doSQ<true>> : &H_Single<doSQ<false>>, _Fs_, _It_); }
	}

	mVUop(mVU_SQD)
	{
		pass1 { mVUanalyzeSQ(_Fs_, _It_, true); }
		pass2 { emitLoadStore(PICK_FULL(H_SQD), _Fs_, _It_); }
	}

	mVUop(mVU_SQI)
	{
		pass1 { mVUanalyzeSQ(_Fs_, _It_, true); }
		pass2 { emitLoadStore(PICK_FULL(H_SQI), _Fs_, _It_); }
	}

	mVUop(mVU_RINIT)
	{
		pass1 { mVUanalyzeR1(_Fs_, _Fsf_); }
		pass2
		{
			Op& o = emit(&H_RInit);
			o.b = _Fs_;
			o.c = _Fsf_;
		}
	}

	mVUop(mVU_RGET)
	{
		pass1 { mVUanalyzeR2(_Ft_, true); }
		pass2
		{
			if (mVUlow.noWriteVF)
				return;
			Op& o = emit(PICK_FULL(H_RGet));
			o.a = _Ft_;
			o.d = _X_Y_Z_W;
		}
	}

	mVUop(mVU_RNEXT)
	{
		pass1 { mVUanalyzeR2(_Ft_, false); }
		pass2
		{
			Op& o = emit(PICK_FULL(H_RNext));
			o.a = _Ft_;
			o.c = mVUlow.noWriteVF ? 1 : 0;
			o.d = _X_Y_Z_W;
		}
	}

	mVUop(mVU_RXOR)
	{
		pass1 { mVUanalyzeR1(_Fs_, _Fsf_); }
		pass2
		{
			Op& o = emit(&H_RXor);
			o.b = _Fs_;
			o.c = _Fsf_;
		}
	}

	mVUop(mVU_WAITP)
	{
		pass1
		{
			if (isVU0)
			{
				mVUlow.isNOP = true;
				return;
			}
			mVUstall = std::max(mVUstall, (u8)((mVUregs.p) ? (mVUregs.p - 1) : 0));
		}
	}

	mVUop(mVU_WAITQ)
	{
		pass1 { mVUstall = std::max(mVUstall, mVUregs.q); }
	}

	mVUop(mVU_XTOP)
	{
		pass1
		{
			if (isVU0)
			{
				mVUlow.isNOP = true;
				return;
			}
			if (!_It_)
				mVUlow.isNOP = true;
			analyzeVIreg2(_It_, mVUlow.VI_write, 1);
		}
		pass2
		{
			Op& o = emit(&H_XTop);
			o.a = _It_;
		}
	}

	mVUop(mVU_XITOP)
	{
		pass1
		{
			if (!_It_)
				mVUlow.isNOP = true;
			analyzeVIreg2(_It_, mVUlow.VI_write, 1);
		}
		pass2
		{
			Op& o = emit(&H_XITop);
			o.a = _It_;
		}
	}

	mVUop(mVU_XGKICK)
	{
		pass1
		{
			if (isVU0)
			{
				mVUlow.isNOP = true;
				return;
			}
			mVUanalyzeXGkick(_Is_, 1);
		}
		pass2
		{
			if (mVUinfo.doXGKICK) // Kick the previous packet before latching the new address
			{
				emitXgkickDelay();
				mVUinfo.doXGKICK = false;
			}
			Op& o = emit(&H_SetXgkick);
			o.a = _Is_;
		}
	}

	void setBranchA(int recPass, int x, int _x_)
	{
		bool isBranchDelaySlot = false;

		incPC(-2);
		if (mVUlow.branch)
			isBranchDelaySlot = true;
		incPC(2);

		pass1
		{
			if (_Imm11_ == 1 && !_x_ && !isBranchDelaySlot) // Branch to the instruction after the delay slot
			{
				mVUlow.isNOP = true;
				return;
			}
			mVUbranch = x;
			mVUlow.branch = x;
		}
		pass2
		{
			if (_Imm11_ == 1 && !_x_ && !isBranchDelaySlot)
				return;
			mVUbranch = x;
		}
		pass4
		{
			if (_Imm11_ == 1 && !_x_ && !isBranchDelaySlot)
				return;
			mVUbranch = x;
		}
	}

	void emitEvilTargets()
	{
		if (mVUlow.badBranch)
			emitSetBr(BR_BAD, branchAddr());
		if (mVUlow.evilBranch)
			emitSetBr(isEvilBlock ? BR_EVILEVIL : BR_EVIL, branchAddr());
	}

	void emitLink(u32 it)
	{
		if (!it)
			return;
		if (!mVUlow.evilBranch)
		{
			Op& o = emit(&H_SetVI);
			o.a = static_cast<u8>(it);
			o.w1 = static_cast<u16>(bSaveAddr);
		}
		else
		{
			Op& o = emit(&H_LinkEvil);
			o.a = static_cast<u8>(it);
			o.b = isEvilBlock ? BR_EVIL : BR_BAD;
		}
	}

	mVUop(mVU_B)
	{
		setBranchA(recPass, 1, 0);
		pass1 { mVUanalyzeNormBranch(0, false); }
		pass2 { emitEvilTargets(); }
	}

	mVUop(mVU_BAL)
	{
		setBranchA(recPass, 2, _It_);
		pass1 { mVUanalyzeNormBranch(_It_, true); }
		pass2
		{
			emitLink(_It_);
			emitEvilTargets();
		}
	}

	void emitCondBranch(int type, bool twoRegs)
	{
		Op& o = emit(pickBrCond(type));
		o.a = _Is_;
		o.b = _It_;
		o.c = (mVUlow.memReadIs ? 1 : 0) | (mVUlow.memReadIt ? 2 : 0) | (twoRegs ? 4 : 0);
		o.d = !isBadOrEvil ? 0 : (mVUlow.badBranch ? 1 : (isEvilBlock ? 2 : 3));
		incPC(4); // Branch Not Taken Addr
		o.w2 = static_cast<u16>(xPC);
		incPC(-4);
		o.w3 = static_cast<u16>(branchAddr());
	}

	mVUop(mVU_IBEQ)
	{
		setBranchA(recPass, 3, 0);
		pass1 { mVUanalyzeCondBranch2(_Is_, _It_); }
		pass2 { emitCondBranch(3, true); }
	}

	mVUop(mVU_IBGEZ)
	{
		setBranchA(recPass, 4, 0);
		pass1 { mVUanalyzeCondBranch1(_Is_); }
		pass2 { emitCondBranch(4, false); }
	}

	mVUop(mVU_IBGTZ)
	{
		setBranchA(recPass, 5, 0);
		pass1 { mVUanalyzeCondBranch1(_Is_); }
		pass2 { emitCondBranch(5, false); }
	}

	mVUop(mVU_IBLEZ)
	{
		setBranchA(recPass, 6, 0);
		pass1 { mVUanalyzeCondBranch1(_Is_); }
		pass2 { emitCondBranch(6, false); }
	}

	mVUop(mVU_IBLTZ)
	{
		setBranchA(recPass, 7, 0);
		pass1 { mVUanalyzeCondBranch1(_Is_); }
		pass2 { emitCondBranch(7, false); }
	}

	mVUop(mVU_IBNE)
	{
		setBranchA(recPass, 8, 0);
		pass1 { mVUanalyzeCondBranch2(_Is_, _It_); }
		pass2 { emitCondBranch(8, true); }
	}

	void normJumpPass2()
	{
		Op& o = emit(&H_Jr);
		o.a = _Is_;
		o.b = (mVUlow.evilBranch ? 1 : 0) | (isEvilBlock ? 2 : 0) | (mVUlow.badBranch ? 4 : 0);
	}

	mVUop(mVU_JR)
	{
		mVUbranch = 9;
		pass1 { mVUanalyzeJump(_Is_, 0, false); }
		pass2 { normJumpPass2(); }
	}

	mVUop(mVU_JALR)
	{
		mVUbranch = 10;
		pass1 { mVUanalyzeJump(_Is_, _It_, 1); }
		pass2
		{
			normJumpPass2();
			emitLink(_It_);
		}
	}

	mVUop(mVUunknown)
	{
		pass1
		{
			if (mVU.code != 0x8000033c)
				mVUinfo.isBadOp = true;
		}
	}

	//------------------------------------------------------------------
	// Opcode tables (x86/microVU_Tables.inl)
	//------------------------------------------------------------------

	using RecFn = void (*)(int);

	mVUop(mVU_UPPER_FD_00);
	mVUop(mVU_UPPER_FD_01);
	mVUop(mVU_UPPER_FD_10);
	mVUop(mVU_UPPER_FD_11);
	mVUop(mVULowerOP);
	mVUop(mVULowerOP_T3_00);
	mVUop(mVULowerOP_T3_01);
	mVUop(mVULowerOP_T3_10);
	mVUop(mVULowerOP_T3_11);

	const RecFn mVULOWER_OPCODE[128] = {
		mVU_LQ     , mVU_SQ     , mVUunknown , mVUunknown,
		mVU_ILW    , mVU_ISW    , mVUunknown , mVUunknown,
		mVU_IADDIU , mVU_ISUBIU , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVU_FCEQ   , mVU_FCSET  , mVU_FCAND  , mVU_FCOR,
		mVU_FSEQ   , mVU_FSSET  , mVU_FSAND  , mVU_FSOR,
		mVU_FMEQ   , mVUunknown , mVU_FMAND  , mVU_FMOR,
		mVU_FCGET  , mVUunknown , mVUunknown , mVUunknown,
		mVU_B      , mVU_BAL    , mVUunknown , mVUunknown,
		mVU_JR     , mVU_JALR   , mVUunknown , mVUunknown,
		mVU_IBEQ   , mVU_IBNE   , mVUunknown , mVUunknown,
		mVU_IBLTZ  , mVU_IBGTZ  , mVU_IBLEZ  , mVU_IBGEZ,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVULowerOP , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
	};

	const RecFn mVULowerOP_T3_00_OPCODE[32] = {
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVU_MOVE   , mVU_LQI    , mVU_DIV    , mVU_MTIR,
		mVU_RNEXT  , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVU_MFP    , mVU_XTOP   , mVU_XGKICK,
		mVU_ESADD  , mVU_EATANxy, mVU_ESQRT  , mVU_ESIN,
	};

	const RecFn mVULowerOP_T3_01_OPCODE[32] = {
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVU_MR32   , mVU_SQI    , mVU_SQRT   , mVU_MFIR,
		mVU_RGET   , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVU_XITOP  , mVUunknown,
		mVU_ERSADD , mVU_EATANxz, mVU_ERSQRT , mVU_EATAN,
	};

	const RecFn mVULowerOP_T3_10_OPCODE[32] = {
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVU_LQD    , mVU_RSQRT  , mVU_ILWR,
		mVU_RINIT  , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVU_ELENG  , mVU_ESUM   , mVU_ERCPR  , mVU_EEXP,
	};

	const RecFn mVULowerOP_T3_11_OPCODE[32] = {
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVU_SQD    , mVU_WAITQ  , mVU_ISWR,
		mVU_RXOR   , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVU_ERLENG , mVUunknown , mVU_WAITP  , mVUunknown,
	};

	const RecFn mVULowerOP_OPCODE[64] = {
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVU_IADD   , mVU_ISUB   , mVU_IADDI  , mVUunknown,
		mVU_IAND   , mVU_IOR    , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVULowerOP_T3_00, mVULowerOP_T3_01, mVULowerOP_T3_10, mVULowerOP_T3_11,
	};

	const RecFn mVU_UPPER_OPCODE[64] = {
		mVU_ADDx   , mVU_ADDy   , mVU_ADDz   , mVU_ADDw,
		mVU_SUBx   , mVU_SUBy   , mVU_SUBz   , mVU_SUBw,
		mVU_MADDx  , mVU_MADDy  , mVU_MADDz  , mVU_MADDw,
		mVU_MSUBx  , mVU_MSUBy  , mVU_MSUBz  , mVU_MSUBw,
		mVU_MAXx   , mVU_MAXy   , mVU_MAXz   , mVU_MAXw,
		mVU_MINIx  , mVU_MINIy  , mVU_MINIz  , mVU_MINIw,
		mVU_MULx   , mVU_MULy   , mVU_MULz   , mVU_MULw,
		mVU_MULq   , mVU_MAXi   , mVU_MULi   , mVU_MINIi,
		mVU_ADDq   , mVU_MADDq  , mVU_ADDi   , mVU_MADDi,
		mVU_SUBq   , mVU_MSUBq  , mVU_SUBi   , mVU_MSUBi,
		mVU_ADD    , mVU_MADD   , mVU_MUL    , mVU_MAX,
		mVU_SUB    , mVU_MSUB   , mVU_OPMSUB , mVU_MINI,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVU_UPPER_FD_00, mVU_UPPER_FD_01, mVU_UPPER_FD_10, mVU_UPPER_FD_11,
	};

	const RecFn mVU_UPPER_FD_00_TABLE[32] = {
		mVU_ADDAx  , mVU_SUBAx  , mVU_MADDAx , mVU_MSUBAx,
		mVU_ITOF0  , mVU_FTOI0  , mVU_MULAx  , mVU_MULAq,
		mVU_ADDAq  , mVU_SUBAq  , mVU_ADDA   , mVU_SUBA,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
	};

	const RecFn mVU_UPPER_FD_01_TABLE[32] = {
		mVU_ADDAy  , mVU_SUBAy  , mVU_MADDAy , mVU_MSUBAy,
		mVU_ITOF4  , mVU_FTOI4  , mVU_MULAy  , mVU_ABS,
		mVU_MADDAq , mVU_MSUBAq , mVU_MADDA  , mVU_MSUBA,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
	};

	const RecFn mVU_UPPER_FD_10_TABLE[32] = {
		mVU_ADDAz  , mVU_SUBAz  , mVU_MADDAz , mVU_MSUBAz,
		mVU_ITOF12 , mVU_FTOI12 , mVU_MULAz  , mVU_MULAi,
		mVU_ADDAi  , mVU_SUBAi  , mVU_MULA   , mVU_OPMULA,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
	};

	const RecFn mVU_UPPER_FD_11_TABLE[32] = {
		mVU_ADDAw  , mVU_SUBAw  , mVU_MADDAw , mVU_MSUBAw,
		mVU_ITOF15 , mVU_FTOI15 , mVU_MULAw  , mVU_CLIP,
		mVU_MADDAi , mVU_MSUBAi , mVUunknown , mVU_NOP,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
		mVUunknown , mVUunknown , mVUunknown , mVUunknown,
	};

	mVUop(mVU_UPPER_FD_00) { mVU_UPPER_FD_00_TABLE[((mVU.code >> 6) & 0x1f)](recPass); }
	mVUop(mVU_UPPER_FD_01) { mVU_UPPER_FD_01_TABLE[((mVU.code >> 6) & 0x1f)](recPass); }
	mVUop(mVU_UPPER_FD_10) { mVU_UPPER_FD_10_TABLE[((mVU.code >> 6) & 0x1f)](recPass); }
	mVUop(mVU_UPPER_FD_11) { mVU_UPPER_FD_11_TABLE[((mVU.code >> 6) & 0x1f)](recPass); }
	mVUop(mVULowerOP) { mVULowerOP_OPCODE[(mVU.code & 0x3f)](recPass); }
	mVUop(mVULowerOP_T3_00) { mVULowerOP_T3_00_OPCODE[((mVU.code >> 6) & 0x1f)](recPass); }
	mVUop(mVULowerOP_T3_01) { mVULowerOP_T3_01_OPCODE[((mVU.code >> 6) & 0x1f)](recPass); }
	mVUop(mVULowerOP_T3_10) { mVULowerOP_T3_10_OPCODE[((mVU.code >> 6) & 0x1f)](recPass); }
	mVUop(mVULowerOP_T3_11) { mVULowerOP_T3_11_OPCODE[((mVU.code >> 6) & 0x1f)](recPass); }
	mVUop(mVUopU) { mVU_UPPER_OPCODE[(mVU.code & 0x3f)](recPass); }
	mVUop(mVUopL) { mVULOWER_OPCODE[(mVU.code >> 25)](recPass); }

	//------------------------------------------------------------------
	// Block ends and links (x86/microVU_Branch.inl)
	//------------------------------------------------------------------

	int getLastFlagInst(microRegInfo& pState, int* xFlag, int flagType, int isEbit)
	{
		if (isEbit)
			return findFlagInst(xFlag, 0x7fffffff);
		if (pState.needExactMatch & (1 << flagType))
			return 3;
		return (((pState.flagInfo >> (2 * flagType + 2)) & 3) - 1) & 3;
	}

	bool syncHack() { return EmuConfig.Gamefixes.VUSyncHack || EmuConfig.Gamefixes.FullVU0SyncHack; }

	void emitEnd(int fStatus, int fMac, int fClip, u8 bits, u8 exitKind)
	{
		Op& o = emit(&H_End);
		o.a = static_cast<u8>(fStatus);
		o.b = static_cast<u8>(fMac);
		o.c = static_cast<u8>(fClip);
		o.d = bits;
		o.e = exitKind;
		o.w3 = static_cast<u16>(xPC);
	}

	void mVUDTendProgram(microFlagCycles* mFC, int isEbit)
	{
		int fStatus = getLastFlagInst(mVUpBlock->pState, mFC->xStatus, 0, isEbit);
		int fMac = getLastFlagInst(mVUpBlock->pState, mFC->xMac, 1, isEbit);
		int fClip = getLastFlagInst(mVUpBlock->pState, mFC->xClip, 2, isEbit);
		int qInst = 0;
		int pInst = 0;
		microRegInfo stateBackup;
		std::memcpy(&stateBackup, &mVUregs, sizeof(mVUregs)); // The state is about to get screwed with

		if (isEbit)
		{
			mVUincCycles(100); // Ensures valid P/Q instances (and sets all cycle data to 0)
			mVUcycles -= 100;
			qInst = mVU.q;
			pInst = mVU.p;
			mVUregs.xgkickcycles = 0;
			if (mVUinfo.doDivFlag)
			{
				sFLAG.doFlag = true;
				sFLAG.write = fStatus;
				mVUdivSet();
			}
			// Run any pending XGKick, providing we've got to it
			if (mVUinfo.doXGKICK && xPC >= mVUinfo.XGKICKPC)
				emitXgkickDelay();
			emit(&H_ClearLP);
		}

		u8 bits = (qInst ? END_QINST : 0) | (pInst ? END_PINST : 0);
		if (isEbit)
			bits |= END_FLUSH | END_CLEARBUSY;
		if (syncHack())
			bits |= END_NBC0;
		emitEnd(fStatus, fMac, fClip, bits, (isEbit != 2) ? EXIT_TBIT : EXIT_NONE);

		std::memcpy(&mVUregs, &stateBackup, sizeof(mVUregs));
	}

	void mVUendProgram(microFlagCycles* mFC, int isEbit)
	{
		int fStatus = getLastFlagInst(mVUpBlock->pState, mFC->xStatus, 0, isEbit && isEbit != 3);
		int fMac = getLastFlagInst(mVUpBlock->pState, mFC->xMac, 1, isEbit && isEbit != 3);
		int fClip = getLastFlagInst(mVUpBlock->pState, mFC->xClip, 2, isEbit && isEbit != 3);
		int qInst = 0;
		int pInst = 0;
		microRegInfo stateBackup;
		std::memcpy(&stateBackup, &mVUregs, sizeof(mVUregs));

		if (isEbit && isEbit != 3)
		{
			std::memset(&mVUinfo, 0, sizeof(mVUinfo));
			std::memset(&mVUregsTemp, 0, sizeof(mVUregsTemp));
			mVUincCycles(100); // Ensures valid P/Q instances (and sets all cycle data to 0)
			mVUcycles -= 100;
			qInst = mVU.q;
			pInst = mVU.p;
			mVUregs.xgkickcycles = 0;
			if (mVUinfo.doDivFlag)
			{
				sFLAG.doFlag = true;
				sFLAG.write = fStatus;
				mVUdivSet();
			}
			if (mVUinfo.doXGKICK)
				emitXgkickDelay();
			emit(&H_ClearLP);
		}

		u8 bits = (qInst ? END_QINST : 0) | (pInst ? END_PINST : 0);
		if (isEbit && isEbit != 3)
			bits |= END_FLUSH | END_CLEARBUSY;
		if (isEbit && syncHack())
			bits |= END_NBC0;
		emitEnd(fStatus, fMac, fClip, bits, (isEbit != 2 && isEbit != 3) ? EXIT_EBIT : EXIT_NONE);

		std::memcpy(&mVUregs, &stateBackup, sizeof(mVUregs));
	}

	u8 packFlagOrder(const int* b) { return static_cast<u8>(b[0] | (b[1] << 2) | (b[2] << 4) | (b[3] << 6)); }

	// Proper flag instances on block links
	void mVUsetupFlags(microFlagCycles& mFC)
	{
		u8 which = 0, sOrder = 0xe4, mOrder = 0xe4, cOrder = 0xe4;
		if (__Status)
		{
			int bStatus[4];
			sortFlag(mFC.xStatus, bStatus, mFC.cycles);
			sOrder = packFlagOrder(bStatus);
		}
		if (__Mac)
		{
			int bMac[4];
			sortFlag(mFC.xMac, bMac, mFC.cycles);
			mOrder = packFlagOrder(bMac);
		}
		if (__Clip)
		{
			int bClip[4];
			sortFlag(mFC.xClip, bClip, mFC.cycles);
			cOrder = packFlagOrder(bClip);
		}
		// 0xe4 is the identity order
		which = (sOrder != 0xe4 ? 1 : 0) | (mOrder != 0xe4 ? 2 : 0) | (cOrder != 0xe4 ? 4 : 0);
		if (which || mVU.p || mVU.q)
		{
			static constexpr OpFn handlers[] = {H_SetupFlags<0>, H_SetupFlags<1>, H_SetupFlags<2>, H_SetupFlags<3>,
				H_SetupFlags<4>, H_SetupFlags<5>, H_SetupFlags<6>, H_SetupFlags<7>};
			Op& o = emit(handlers[which]);
			// Exchange the low (Q) or high (P) pair of lane indices.
			o.a = 0xe4 ^ (mVU.q ? 0x05 : 0) ^ (mVU.p ? 0x50 : 0);
			o.b = sOrder;
			o.c = mOrder;
			o.d = cOrder;
		}
	}

	// Flags and P/Q instances must be normalized before linking to another block
	void mVUsetupBranch(microFlagCycles& mFC)
	{
		mVUsetupFlags(mFC);
		mVU.p = 0, mVU.q = 0;
	}

	Link* newLink(u32 pc)
	{
		Link* link = static_cast<Link*>(s_arena.alloc(sizeof(Link), alignof(Link)));
		std::memcpy(&link->state, &mVUregs, sizeof(microRegInfo));
		link->target = nullptr;
		link->pc = pc & 0x3ff8;
		return link;
	}

	void normBranchCompile(u32 branchPC)
	{
		Op& o = emit(&H_Link);
		o.p = newLink(branchPC);
	}

	void normJumpCompile(microFlagCycles& mFC, bool isEvilJump)
	{
		std::memcpy(&mVUpBlock->pStateEnd, &mVUregs, sizeof(microRegInfo));
		mVUsetupBranch(mFC);

		if (!mVUpBlock->jc)
		{
			JumpEntry* jc = static_cast<JumpEntry*>(s_arena.alloc(sizeof(JumpEntry) * kJumpCacheSize, alignof(JumpEntry)));
			for (u32 i = 0; i < kJumpCacheSize; i++)
				jc[i] = {0xffffffffu, nullptr};
			mVUpBlock->jc = jc;
		}

		if (isEvilJump)
			emit(&H_EvilSwap);

		if (mVUup.eBit && isEvilJump) // E-bit EvilJump (Xtreme G 3)
		{
			mVUendProgram(&mFC, 2);
			Op& o = emit(&H_VarTPCExit);
			o.a = BR_JUMPARG;
			o.e = EXIT_EBIT;
		}

		Op& o = emit(isEvilJump ? &H_Jump<BR_JUMPARG> : &H_Jump<BR_BRANCH>);
		o.p = mVUpBlock;
	}

	void normBranch(microFlagCycles& mFC)
	{
		if (mVUup.tBit)
		{
			u32 tempPC = iPC;
			const size_t t = emitIndex(&H_TBit);
			iPC = branchAddr() / 4;
			mVUDTendProgram(&mFC, 1);
			patchSkip(t);
			iPC = tempPC;
		}
		if (mVUup.eBit)
		{
			iPC = branchAddr() / 4;
			mVUendProgram(&mFC, 1);
			return;
		}

		mVUsetupBranch(mFC);
		normBranchCompile(branchAddr());
	}

	void condBranch(microFlagCycles& mFC, int type)
	{
		mVUsetupBranch(mFC);

		if (mVUup.tBit)
		{
			u32 tempPC = iPC;
			const size_t t = emitIndex(&H_TBit);
			mVUDTendProgram(&mFC, 2);
			incPC(4); // First instruction of the non-taken side
			const u32 notTaken = xPC;
			incPC(-4);
			iPC = branchAddr() / 4;
			const u32 taken = xPC;
			Op& o = emit(pickCondTPCExit(type));
			o.w0 = static_cast<u16>(taken);
			o.w1 = static_cast<u16>(notTaken);
			o.e = EXIT_TBIT;
			patchSkip(t);
			iPC = tempPC;
		}
		if (mVUup.eBit) // Conditional Branch With E-Bit Set
		{
			mVUendProgram(&mFC, 2);
			incPC(3);
			incPC(1); // First instruction of the non-taken side
			const u32 notTaken = xPC;
			incPC(-4);
			iPC = branchAddr() / 4;
			const u32 taken = xPC;
			Op& o = emit(pickCondTPCExit(type));
			o.w0 = static_cast<u16>(taken);
			o.w1 = static_cast<u16>(notTaken);
			o.e = EXIT_EBIT;
			return;
		}

		incPC(3);
		incPC2(1);
		const u32 notTaken = xPC;
		incPC2(-1);
		incPC(-3); // Go back to branch opcode (to get branch imm addr)
		const u32 taken = branchAddr();

		Link* links = static_cast<Link*>(s_arena.alloc(sizeof(Link) * 2, alignof(Link)));
		for (int i = 0; i < 2; i++)
		{
			std::memcpy(&links[i].state, &mVUregs, sizeof(microRegInfo));
			links[i].target = nullptr;
		}
		links[0].pc = taken;
		links[1].pc = notTaken;
		Op& o = emit(pickCondLink(type));
		o.p = links;
	}

	void normJump(microFlagCycles& mFC)
	{
		if (mVUup.tBit)
		{
			const size_t t = emitIndex(&H_TBit);
			mVUDTendProgram(&mFC, 2);
			Op& o = emit(&H_VarTPCExit);
			o.a = BR_BRANCH;
			o.e = EXIT_TBIT;
			patchSkip(t);
		}
		if (mVUup.eBit) // E-bit Jump
		{
			mVUendProgram(&mFC, 2);
			Op& o = emit(&H_VarTPCExit);
			o.a = BR_BRANCH;
			o.e = EXIT_EBIT;
		}
		else
		{
			normJumpCompile(mFC, false);
		}
	}

	//------------------------------------------------------------------
	// Compile (x86/microVU_Compile.inl)
	//------------------------------------------------------------------

	void doUpperOp()
	{
		mVUopU(1);
		mVUdivSet();
	}

	void emitLowerOp()
	{
		// The branch that follows reads this VI's old value
		if (mVUlow.backupVI && mVUlow.VI_write.reg)
		{
			Op& o = emit(&H_Single<doBackupVI>);
			o.a = mVUlow.VI_write.reg;
		}
		mVUopL(1);
	}

	void doLowerOp()
	{
		incPC(-1);
		emitLowerOp();
		incPC(1);
	}

	void doIbit()
	{
		if (mVUup.iBit)
		{
			incPC(-1);
			u32 tempI = curI;
			if (!EmuConfig.Gamefixes.IbitHack && CHECK_VU_OVERFLOW(1) && ((curI & 0x7fffffff) >= 0x7f800000))
				tempI = (0x80000000 & curI) | 0x7f7fffff; // Clamp I Reg
			Op& o = emit(&H_SetI);
			o.lo = tempI;
			incPC(1);
		}
	}

	void doSwapOp()
	{
		if (mVUinfo.backupVF && !mVUlow.noWriteVF)
		{
			// The upper op must still see the old value of the VF reg the lower op writes
			const u8 reg = mVUlow.VF_write.reg;
			emit(&H_BackupVF).a = reg;
			emitLowerOp();
			emit(&H_SwapVF).a = reg;
			incPC(1);
			doUpperOp();
			emit(&H_RestoreVF).a = reg;
		}
		else
		{
			emitLowerOp();
			incPC(1);
			doUpperOp();
		}
	}

	void mVUexecuteInstruction()
	{
		if (mVUlow.isNOP)
		{
			incPC(1);
			doUpperOp();
			doIbit();
		}
		else if (!mVUinfo.swapOps)
		{
			incPC(1);
			doUpperOp();
			doLowerOp();
		}
		else
		{
			doSwapOp();
		}
	}

	// If 1st op in block is a bad opcode, then don't compile rest of block (Dawn of Mana Level 2)
	void mVUcheckBadOp()
	{
		// The BIOS writes upper and lower NOPs in reversed slots
		if (mVUinfo.isBadOp && mVU.code != 0x8000033c)
			mVUinfo.isEOB = true;
	}

	void branchWarning()
	{
		incPC(-2);
		if (mVUup.eBit && mVUbranch)
		{
			incPC(2);
			mVUlow.isNOP = true;
		}
		else
			incPC(2);

		if (mVUinfo.isBdelay && !mVUlow.evilBranch) // VI written in a branch delay slot
		{
			if (mVUlow.VI_write.reg && mVUlow.VI_write.used && !mVUlow.readFlags)
			{
				mVUlow.backupVI = true;
				mVUregs.viBackUp = mVUlow.VI_write.reg;
			}
		}
	}

	void eBitPass1(int& branch)
	{
		if (mVUregs.blockType != 1)
		{
			branch = 1;
			mVUup.eBit = true;
		}
	}

	void eBitWarning()
	{
		incPC(2);
		if (curI & _Ebit_) // E-bit in Branch delay slot
			mVUregs.blockType = 1;
		incPC(-2);
	}

	void mVUtestCycles(microFlagCycles& mFC)
	{
		iPC = mVUstartPC;

		const size_t t = emitIndex(EmuConfig.Gamefixes.VUSyncHack ? &H_CycleTest<true> : &H_CycleTest<false>);
		s_ops[t].lo = mVUcycles;
		s_ops[t].w3 = static_cast<u16>(mVUcount);

		Op& lp = emit(&H_CopyLP);
		lp.p = &mVUpBlock->pState;

		if (syncHack())
			emit(&H_SetNBC).lo = mVUcycles;
		mVUendProgram(&mFC, 0);

		s_ops[t].w2 = static_cast<u16>(s_ops.size() - t);
	}

	void startLoop()
	{
		std::memset(&mVUinfo, 0, sizeof(mVUinfo));
		std::memset(&mVUregsTemp, 0, sizeof(mVUregsTemp));
	}

	void mVUinitConstValues()
	{
		for (int i = 0; i < 16; i++)
		{
			mVUconstReg[i].isValid = 0;
			mVUconstReg[i].regValue = 0;
		}
		mVUconstReg[15].isValid = mVUregs.vi15v;
		mVUconstReg[15].regValue = mVUregs.vi15v ? mVUregs.vi15 : 0;
	}

	Block* addBlock(u32 startPC, const microRegInfo& pState)
	{
		Block* b = static_cast<Block*>(s_arena.alloc(sizeof(Block), alignof(Block)));
		std::memset(b, 0, sizeof(Block));
		std::memcpy(&b->pState, &pState, sizeof(microRegInfo));
		b->pc = startPC;
		b->gen = s_gen;

		Manager& m = s_mgr[startPC >> 3];
		if (pState.needExactMatch)
		{
			b->inFull = true;
			Block** tail = &m.full;
			while (*tail)
				tail = &(*tail)->nextFull;
			*tail = b;
		}
		if (m.quickTail)
			m.quickTail->nextQuick = b;
		else
			m.quickHead = b;
		m.quickTail = b;
		return b;
	}

	void mVUinitFirstPass(u32 startPC, const microRegInfo* pState)
	{
		mVUstartPC = iPC; // Block Start PC
		mVUbranch = 0;
		mVUcount = 0;
		mVUcycles = 0; // Skips "M" phase, and starts counting cycles at "T" stage
		mVU.p = 0;     // All blocks start at p index #0
		mVU.q = 0;     // All blocks start at q index #0
		if (&mVUregs != pState)
			std::memcpy(&mVUregs, pState, sizeof(microRegInfo));
		if (&mVU.prog.lpState != pState)
			std::memcpy(&mVU.prog.lpState, pState, sizeof(microRegInfo));
		mVUpBlock = addBlock(startPC, mVUregs);
		mVUregs.needExactMatch = (mVUpBlock->pState.blockType) ? 7 : 0; // ToDo: Fix 1-Op block flag linking (MGS2:Demo/Sly Cooper)
		mVUregs.blockType = 0;
		mVUregs.viBackUp = 0;
		mVUregs.flagInfo = 0;
		mVUsFlagHack = CHECK_VU_FLAGHACK;
		mVUinitConstValues();
	}

	void finalizeBlock(Block* b, u32 pairs)
	{
		const size_t nOps = s_ops.size();
		Op* ops = static_cast<Op*>(s_arena.alloc(nOps * sizeof(Op), alignof(Op)));
		std::memcpy(ops, s_ops.data(), nOps * sizeof(Op));
		HotPairs::combine(ops, nOps);

		const u64* micro = reinterpret_cast<const u64*>(VU1.Micro);
		const u32 start = b->pc >> 3;
		u64* snap = static_cast<u64*>(s_arena.alloc(pairs * sizeof(u64), alignof(u64)));
		for (u32 i = 0; i < pairs; i++)
			snap[i] = micro[(start + i) & 0x7ff];

		std::sort(s_flagPassPairs.begin(), s_flagPassPairs.end());
		s_flagPassPairs.erase(std::unique(s_flagPassPairs.begin(), s_flagPassPairs.end()), s_flagPassPairs.end());
		s_flagPassPairs.erase(std::remove_if(s_flagPassPairs.begin(), s_flagPassPairs.end(),
								  [start, pairs](u16 idx) { return ((idx - start) & 0x7ff) < pairs; }),
			s_flagPassPairs.end());

		const u32 nExtra = static_cast<u32>(s_flagPassPairs.size());
		if (nExtra)
		{
			u16* idx = static_cast<u16*>(s_arena.alloc(nExtra * sizeof(u16), alignof(u16)));
			u64* val = static_cast<u64*>(s_arena.alloc(nExtra * sizeof(u64), alignof(u64)));
			for (u32 i = 0; i < nExtra; i++)
			{
				idx[i] = s_flagPassPairs[i];
				val[i] = micro[s_flagPassPairs[i] & 0x7ff];
			}
			b->extraIdx = idx;
			b->extraVal = val;
		}

		b->ops = ops;
		b->snap = snap;
		b->nPairs = static_cast<u16>(pairs);
		b->nExtra = static_cast<u16>(nExtra);
		b->gen = s_gen;
	}

	Block* mVUcompile(u32 startPC, const microRegInfo* pState)
	{
		microFlagCycles mFC;
		const u32 endCount = (pState->blockType) ? 1 : (mVU.microMemSize / 8);

		s_ops.clear();
		s_flagPassPairs.clear();

		// First Pass
		iPC = startPC / 4;
		mVUinitFirstPass(startPC, pState);
		mVUbranch = 0;
		for (int branch = 0; mVUcount < endCount;)
		{
			incPC(1);
			startLoop();
			mVUincCycles(1);
			mVUopU(0);
			mVUcheckBadOp();
			if (curI & _Ebit_)
				eBitPass1(branch);

			if (curI & _Ibit_)
			{
				mVUlow.isNOP = true;
				mVUup.iBit = true;
			}
			else
			{
				incPC(-1);
				mVUopL(0);
				incPC(1);
			}
			if (curI & _Dbit_)
				mVUup.dBit = true;
			if (curI & _Tbit_)
				mVUup.tBit = true;
			mVUsetCycles();
			// Update XGKick information
			if (!mVUlow.isKick)
			{
				mVUregs.xgkickcycles += 1 + mVUstall;
				if (mVUlow.isMemWrite)
				{
					mVUlow.kickcycles = mVUregs.xgkickcycles;
					mVUregs.xgkickcycles = 0;
				}
			}
			else
			{
				// XGKick command counts as one cycle for the transfer.
				mVUregs.xgkickcycles = 1;
				mVUlow.kickcycles = 0;
			}

			mVUinfo.readQ = mVU.q;
			mVUinfo.writeQ = !mVU.q;
			mVUinfo.readP = mVU.p;
			mVUinfo.writeP = !mVU.p;
			mVUcount++;

			if (branch >= 2)
			{
				mVUinfo.isEOB = true;

				if (branch == 3)
					mVUinfo.isBdelay = true;

				branchWarning();
				if (mVUregs.xgkickcycles)
				{
					mVUlow.kickcycles = mVUregs.xgkickcycles;
					mVUregs.xgkickcycles = 0;
				}
				break;
			}
			else if (branch == 1)
			{
				branch = 2;
			}

			if (mVUbranch)
			{
				mVUsetFlagInfo();
				eBitWarning();
				branch = 3;
				mVUbranch = 0;
			}

			if (mVUinfo.isEOB)
			{
				if (mVUregs.xgkickcycles)
				{
					mVUlow.kickcycles = mVUregs.xgkickcycles;
					mVUregs.xgkickcycles = 0;
				}
				break;
			}

			incPC(1);
		}
		const u32 pairs = mVUcount;
		Block* block = mVUpBlock;

		mVUregs.vi15 = 0;
		mVUregs.vi15v = 0;
		mVUsetFlags(mFC);       // Sets Up Flag instances
		mVUoptimizePipeState(); // Optimize the End Pipeline State for nicer Block Linking
		mVUtestCycles(mFC);     // Update VU Cycles and Exit Early if Necessary

		// Second Pass
		iPC = mVUstartPC;
		setCode();
		mVUbranch = 0;
		u32 x = 0;

		for (; x < endCount; x++)
		{
			if (mVUinfo.isEOB)
				x = 0xffff;

			mVUexecuteInstruction();
			if (!mVUinfo.isBdelay && !mVUlow.branch) // T-Bit on branch is handled after the branch
			{
				if (mVUup.tBit)
				{
					const size_t t = emitIndex(&H_TBit);
					incPC(1);
					mVUDTendProgram(&mFC, 1);
					incPC(-1);
					patchSkip(t);
				}
			}

			if (mVUinfo.doXGKICK)
				emitXgkickDelay();

			if (isEvilBlock)
			{
				normJumpCompile(mFC, true);
				goto done;
			}
			else if (!mVUinfo.isBdelay)
			{
				incPC(1);
			}
			else
			{
				incPC(1);
				incPC(-4); // Go back to branch opcode

				switch (mVUlow.branch)
				{
					case 1: // B/BAL
					case 2:
						normBranch(mFC);
						goto done;
					case 9: // JR/JALR
					case 10:
						normJump(mFC);
						goto done;
					case 3: // IBEQ
					case 4: // IBGEZ
					case 5: // IBGTZ
					case 6: // IBLEQ
					case 7: // IBLTZ
					case 8: // IBNEQ
						condBranch(mFC, static_cast<int>(mVUlow.branch));
						goto done;
				}
			}
		}

		// E-bit End
		mVUendProgram(&mFC, 1);

	done:
		finalizeBlock(block, pairs);
		return block;
	}

	//------------------------------------------------------------------
	// Block manager
	//------------------------------------------------------------------

	void unlinkBlock(Block* b)
	{
		Manager& m = s_mgr[b->pc >> 3];
		if (b->inFull)
		{
			for (Block** pp = &m.full; *pp; pp = &(*pp)->nextFull)
			{
				if (*pp == b)
				{
					*pp = b->nextFull;
					break;
				}
			}
			b->inFull = false;
		}
		Block* prev = nullptr;
		for (Block* it = m.quickHead; it; prev = it, it = it->nextQuick)
		{
			if (it == b)
			{
				if (prev)
					prev->nextQuick = it->nextQuick;
				else
					m.quickHead = it->nextQuick;
				if (m.quickTail == b)
					m.quickTail = prev;
				break;
			}
		}
	}

	bool snapshotMatches(const Block* b)
	{
		const u64* micro = reinterpret_cast<const u64*>(VU1.Micro);
		const u32 start = b->pc >> 3;
		const u32 n = b->nPairs;
		if (start + n <= 0x800)
		{
			if (std::memcmp(micro + start, b->snap, n * sizeof(u64)) != 0)
				return false;
		}
		else
		{
			const u32 first = 0x800 - start;
			if (std::memcmp(micro + start, b->snap, first * sizeof(u64)) != 0 ||
				std::memcmp(micro, b->snap + first, (n - first) * sizeof(u64)) != 0)
				return false;
		}
		for (u32 i = 0; i < b->nExtra; i++)
		{
			if (micro[b->extraIdx[i] & 0x7ff] != b->extraVal[i])
				return false;
		}
		return true;
	}

	/// A block stays usable while the micro words it was compiled from are unchanged.
	bool validate(Block* b)
	{
		if (b->gen == s_gen)
			return true;
		if (b->dead)
			return false;
		if (snapshotMatches(b))
		{
			b->gen = s_gen;
			return true;
		}
		b->dead = true;
		unlinkBlock(b);
		return false;
	}

	Block* searchBlocks(u32 pc, const microRegInfo* pState)
	{
		Manager& m = s_mgr[pc >> 3];
		if (pState->needExactMatch) // Needs Detailed Search (Exact Match of Pipeline State)
		{
			Block* prev = nullptr;
			for (Block* b = m.full; b;)
			{
				if (std::memcmp(pState, &b->pState, sizeof(microRegInfo)) == 0)
				{
					if (!validate(b))
					{
						b = prev ? prev->nextFull : m.full;
						continue;
					}
					if (prev)
					{
						prev->nextFull = b->nextFull;
						b->nextFull = m.full;
						m.full = b;
					}
					return b;
				}
				prev = b;
				b = b->nextFull;
			}
		}
		else // Simple Search (Only Matches the Important Pipeline Stuff)
		{
			// With the flag hack, mac flag linking info is ignored unless an exact match was requested
			const u64 mask = mVUsFlagHack ? ~u64(0x3002) : ~u64(0);
			const u64 quick64 = pState->quick64[0];
			for (Block* b = m.quickHead; b;)
			{
				Block* next = b->nextQuick;
				if (((b->pState.quick64[0] ^ quick64) & mask) == 0 && validate(b))
					return b;
				b = next;
			}
		}
		return nullptr;
	}

	Block* fetchBlock(u32 pc, const microRegInfo* pState)
	{
		pc &= 0x3ff8;
		if (Block* b = searchBlocks(pc, pState))
			return b;
		return mVUcompile(pc, pState);
	}

	Block* resolveLink(Link* link)
	{
		Block* t = link->target;
		if (t && validate(t))
			return t;
		t = fetchBlock(link->pc, &link->state);
		link->target = t;
		return t;
	}

	Block* resolveJump(Block* src, u32 target)
	{
		JumpEntry& e = src->jc[(target >> 3) & (kJumpCacheSize - 1)];
		if (e.pc == target && e.block && validate(e.block))
			return e.block;
		Block* t = fetchBlock(target, &src->pStateEnd);
		e.pc = target;
		e.block = t;
		return t;
	}

	void freeAllBlocks()
	{
		s_arena.reset();
		std::memset(s_mgr, 0, sizeof(s_mgr));
		s_gen++;
	}
} // namespace

static_assert(offsetof(VURegs, VI) == 32 * 16 && offsetof(VURegs, ACC) == 64 * 16, "VUThreaded register indexing");

bool VUThreaded::IsActive()
{
	// Same role as PCSX2's fast VU1 interpreter: on only while the VU1 recompiler is off.
	return EmuConfig.Cpu.Recompiler.EnableFastInterp && !EmuConfig.Cpu.Recompiler.EnableVU1 && !CHECK_XGKICKHACK;
}

void VUThreaded::Reset()
{
	if (THREAD_VU1 && vu1Thread.IsOpen())
		vu1Thread.WaitVU();
	freeAllBlocks();
	std::memset(&mVU.prog.lpState, 0, sizeof(mVU.prog.lpState));
	s_cleared = true;
}

void VUThreaded::Clear(u32 addr, u32 size)
{
	if (!s_cleared)
	{
		s_cleared = true; // Next execution searches/creates a new microprogram
		std::memset(&mVU.prog.lpState, 0, sizeof(mVU.prog.lpState));
	}
	s_gen++;
}

void VUThreaded::Execute(u32 cycles)
{
	const bool mtvu = THREAD_VU1;
	if (!mtvu && !(VU0.VI[REG_VPU_STAT].UL & 0x100))
		return;

	// Never free blocks while handlers may still reference them, only between executions.
	if (s_arena.total > kArenaLimit)
		freeAllBlocks();
	s_cleared = false;

	const FPControlRegisterBackup fpcr_backup(EmuConfig.Cpu.VU1FPCR);

	VU1.VI[REG_TPC].UL <<= 3;

	Ctx* C = &s_ctx;
	C->cycles = static_cast<s32>(cycles);
	C->totalCycles = cycles;
	C->gen = s_gen;
	C->steps = 0;
	C->mtvu = mtvu;
	C->mem = VU1.Mem;
	C->vifRegs = mtvu ? &vu1Thread.vifRegs : &vif1Regs;
	C->fbrst = mtvu ? &vu1Thread.vuFBRST : &VU0.VI[REG_FBRST].UL;
	C->pq[0] = VU1.VI[REG_Q].F;
	C->pq[1] = asf(VU1.pending_q);
	C->pq[2] = VU1.VI[REG_P].F;
	C->pq[3] = asf(VU1.pending_p);
	std::memcpy(C->sflag, VU1.micro_statusflags, sizeof(C->sflag));
	std::memcpy(C->mflag, VU1.micro_macflags, sizeof(C->mflag));
	std::memcpy(C->cflag, VU1.micro_clipflags, sizeof(C->cflag));

	Block* entry = fetchBlock(VU1.VI[REG_TPC].UL & 0x3ff8, &mVU.prog.lpState);
	entry->ops->fn(entry->ops, reinterpret_cast<u8*>(&VU1), C);

	const s32 ran = static_cast<s32>(C->totalCycles - static_cast<u32>(std::max(0, C->cycles)));
	VU1.cycle += ran;
	if (!mtvu)
	{
		const u32 passed = static_cast<u32>(std::min(ran, 3000)) * EmuConfig.Speedhacks.EECycleSkip;
		if (passed > 0)
		{
			cpuRegs.cycle += passed;
			VU0.cycle += passed; // VU0 needs to stay in sync with the CPU
		}
	}
	s_steps.fetch_add(C->steps, std::memory_order_relaxed);

	VU1.VI[REG_TPC].UL >>= 3;
	if ((VU1.flags & VUFLAG_INTCINTERRUPT) && !mtvu)
	{
		VU1.flags &= ~VUFLAG_INTCINTERRUPT;
		hwIntcIrq(7);
	}
}

u64 VUThreaded::ConsumeSteps()
{
	return s_steps.exchange(0, std::memory_order_relaxed);
}

void* VUThreaded::GetLPState()
{
	return &mVU.prog.lpState;
}

#else

bool VUThreaded::IsActive()
{
	return false;
}

void VUThreaded::Reset()
{
}

void VUThreaded::Clear(u32 addr, u32 size)
{
}

void VUThreaded::Execute(u32 cycles)
{
}

u64 VUThreaded::ConsumeSteps()
{
	return 0;
}

void* VUThreaded::GetLPState()
{
	return nullptr;
}

#endif
