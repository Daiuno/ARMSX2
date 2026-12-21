// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "Common.h"
#include "R5900FastInterp.h"
#include "EECycleRate.h"
#include "R5900OpcodeTables.h"
#include "IopThread/IopThreadMode.h"
#include "vtlb.h"
#include "VUmicro.h"
#if defined(ARCH_ARM64)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <cstring>

using namespace vtlb_private;

// Shared with the plain interpreter so both paths settle cycles through intUpdateCPUCycles().
extern u32 cpuBlockCycles;

namespace
{
	enum class Kind : u8
	{
		// Pure ALU ops: they never fault or touch memory, so their cycles ride on the next flush point.
		LI,
		MOVE,
		ADDIU,
		DADDIU,
		SLTI,
		SLTIU,
		ANDI,
		ORI,
		XORI,
		ADDU,
		SUBU,
		DADDU,
		DSUBU,
		AND,
		OR,
		XOR,
		NOR,
		SLT,
		SLTU,
		SLL,
		SRL,
		SRA,
		SLLV,
		SRLV,
		SRAV,
		DSLL,
		DSRL,
		DSRA,
		DSLLV,
		DSRLV,
		DSRAV,
		MOVZ,
		MOVN,
		MFHI,
		MFLO,
		MTHI,
		MTLO,
		MFC1,
		MTC1,

		// Direct RAM ops may defer cycles until the next observable boundary.
		LB,
		LBU,
		LH,
		LHU,
		LW,
		LWU,
		LD,
		LQ,
		SB,
		SH,
		SW,
		SD,
		SQ,
		LWC1,
		SWC1,

		// Interpreter handler; InterpEnd also terminates the block (COP0, SYSCALL, BREAK, ERET).
		LQC2,
		SQC2,
		Cop2Macro,
		Interp,
		InterpEnd,

		// Branches are followed by their delay slot op (unless it is a NOP) and BranchEnd.
		BEQ,
		BNE,
		BLEZ,
		BGTZ,
		BLTZ,
		BGEZ,
		BC1F,
		BC1T,
		JUMP,
		JUMPR,
		BranchEnd,

		// Block ran out of space or stops before an op that must go through execI().
		Fallthrough,
	};

	enum class Class : u8
	{
		Nop,
		Alu,
		Flush,
		End,
		Branch,
		Unsupported,
	};

	enum : u8
	{
		FLAG_LIKELY = 1 << 0,
		FLAG_LINK = 1 << 1,
		FLAG_SLOT_DONE = 1 << 2,
	};

	enum : int
	{
		EXIT_TAKEN = 0,
		EXIT_FALL = 1,
		EXIT_OTHER = 2,
	};

	// A decoded operation holds either operands or a handler. Handlers
	// recover the original word from the block's validation buffer.
	struct Operands
	{
		u8 rs, rt, rd, sa;
		union
		{
			u32 aux;
			s32 imm;
		};
	};

	struct Op
	{
		Kind kind;
		u8 flags;
		u16 cyc;
		u32 pc;
		union
		{
			Operands args;
			void (*interp)();
		};
	};
	static_assert(sizeof(Op) == 16);
	static_assert(sizeof(VECTOR) == 16);

	struct Block
	{
		u32 start;
		u16 nwords; // Guest words covered, compared against memory on every entry.
		u16 nops;
		bool valid;
		bool idle; // Recompiler-style wait loop: the loop body cannot change state between iterations.
		bool register_loop; // No memory access or handler before the back edge.
		bool fallback; // First instruction must be stepped by execI().
		Block* link[2]; // Last successor seen for the taken and fall-through exits.

		Op* ops() { return reinterpret_cast<Op*>(this + 1); }
		const Op* ops() const { return reinterpret_cast<const Op*>(this + 1); }
		const u32* raw() const { return reinterpret_cast<const u32*>(ops() + nops); }
		u32* raw() { return reinterpret_cast<u32*>(ops() + nops); }
	};
	static_assert(sizeof(Block) % alignof(Op) == 0);

	constexpr u32 MAX_BLOCK_INSNS = 256;
	static_assert((MAX_BLOCK_INSNS + 1) * 176 <= 0xffff);
	constexpr u32 MAX_BLOCK_OPS = MAX_BLOCK_INSNS + 3;
	constexpr size_t MAX_BLOCK_BYTES = sizeof(Block) + MAX_BLOCK_OPS * sizeof(Op) + (MAX_BLOCK_INSNS + 2) * sizeof(u32) + 16;
	constexpr size_t ARENA_SIZE = 16 * 1024 * 1024;
	constexpr u32 TABLE_BITS = 16;
	constexpr u32 TABLE_SIZE = 1u << TABLE_BITS;

	u8* s_arena = nullptr;
	size_t s_arena_used = 0;
	Block** s_table = nullptr;
	u32 s_epoch = 0;
	bool s_reset_pending = false;

	Op s_scratch_ops[MAX_BLOCK_OPS];

	__fi u32 HashPC(u32 pc)
	{
		return ((pc >> 2) * 0x9E3779B1u) >> (32 - TABLE_BITS);
	}

	bool AllocateCache()
	{
		if (s_arena)
			return true;

		s_arena = static_cast<u8*>(std::malloc(ARENA_SIZE));
		s_table = static_cast<Block**>(std::calloc(TABLE_SIZE, sizeof(Block*)));
		if (!s_arena || !s_table)
		{
			Console.Error("EE: out of memory for the block cache.");
			std::free(s_arena);
			std::free(s_table);
			s_arena = nullptr;
			s_table = nullptr;
			return false;
		}

		s_arena_used = 0;
		return true;
	}

	void ClearCache()
	{
		if (s_table)
			std::memset(s_table, 0, TABLE_SIZE * sizeof(Block*));
		s_arena_used = 0;
		s_epoch++;
	}

	__fi bool BlockMatches(const Block* b, const u32* src)
	{
		// Check the actual bytes, including writes from DMA, aliases and patches.
		// Short blocks dominate. Compare the ends with overlapping loads, never past a page.
		const u32* raw = b->raw();
		const u32 n = b->nwords;
		if (n <= 4)
		{
			if (n == 1)
				return raw[0] == src[0];
			return std::memcmp(raw, src, 8) == 0 && std::memcmp(raw + n - 2, src + n - 2, 8) == 0;
		}
		if (n <= 8)
			return std::memcmp(raw, src, 16) == 0 && std::memcmp(raw + n - 4, src + n - 4, 16) == 0;
		if (n <= 16)
			return std::memcmp(raw, src, 32) == 0 && std::memcmp(raw + n - 8, src + n - 8, 32) == 0;
		return std::memcmp(raw, src, n * sizeof(u32)) == 0;
	}

	/// Same test as the recompiler's s_nBlockFF: a self loop whose body only reloads state it does not modify.
	bool IsIdleLoop(const u32* src, u32 count)
	{
		u32 reads = 0, loads = 1;
		for (u32 i = 0; i < count; i++)
		{
			if (i == count - 2)
				continue;

			const u32 code = src[i];
			const u32 opc = code >> 26;
			const u32 funct = code & 0x3F;
			const u32 rs = (code >> 21) & 0x1F;
			const u32 rt = (code >> 16) & 0x1F;
			const u32 rd = (code >> 11) & 0x1F;

			if (code == 0)
				continue;
			else if (opc == 057 || (opc == 0 && funct == 017))
				continue;
			else if ((opc & 070) == 010 || (opc & 076) == 030)
			{
				if (loads & (1u << rs))
				{
					loads |= 1u << rt;
					continue;
				}
				reads |= 1u << rs;
				if (reads & (1u << rt))
					return false;
			}
			else if (opc == 0 && (funct & 060) == 040 && (funct & 076) != 050)
			{
				if ((loads & (1u << rs)) && (loads & (1u << rt)))
				{
					loads |= 1u << rd;
					continue;
				}
				reads |= (1u << rs) | (1u << rt);
				if (reads & (1u << rd))
					return false;
			}
			else if ((opc & 070) == 040 || (opc & 076) == 032 || opc == 067)
			{
				if (loads & (1u << rs))
				{
					loads |= 1u << rt;
					continue;
				}
				reads |= 1u << rs;
				if (reads & (1u << rt))
					return false;
			}
			else if ((opc & 074) == 020 && rs < 4)
			{
				loads |= 1u << rt;
			}
			else
			{
				return false;
			}
		}
		return true;
	}

#if defined(ARCH_ARM64)
	enum : u8
	{
		FM_MUL = 1,
		FM_ADD = 2,
		FM_SUB = 4,
		FM_ACC = 8,
		FM_BROADCAST = 16,
	};

	// Decode the arithmetic subset of COP2 SPECIAL1/SPECIAL2. Keep the
	// original handler for exceptional operands and all other instructions.
	u8 DecodeFmac(u32 fn, u32 sa)
	{
		const bool acc = fn >= 60;
		const u32 index = acc ? (sa << 2) | (fn & 3) : fn;
		const u8 dst = acc ? FM_ACC : 0;
		if (index < 16 || (index >= 24 && index < 28))
		{
			constexpr u8 types[] = {FM_ADD, FM_SUB, FM_MUL | FM_ADD, FM_MUL | FM_SUB, 0, 0, FM_MUL};
			return dst | FM_BROADCAST | types[index >> 2];
		}
		switch (index)
		{
			case 40: return dst | FM_ADD;
			case 41: return dst | FM_MUL | FM_ADD;
			case 42: return dst | FM_MUL;
			case 44: return dst | FM_SUB;
			case 45: return dst | FM_MUL | FM_SUB;
			default: return 0;
		}
	}

	// Restrict nonzero inputs to [2^-48, 2^49). Products, cancellation
	// and sums then stay normal (or exact zero) throughout both stages.
	__fi uint32x4_t OutsideFmacRange(uint32x4_t bits)
	{
		const uint32x4_t mag = vandq_u32(bits, vdupq_n_u32(0x7fffffff));
		const uint32x4_t biased = vsubq_u32(mag, vdupq_n_u32(79u << 23));
		return vandq_u32(vcgtq_u32(mag, vdupq_n_u32(0)), vcgeq_u32(biased, vdupq_n_u32(97u << 23)));
	}

	__fi uint32x4_t GuardOperand(uint32x4_t bits, int32x4_t delta)
	{
		// Keep one guard bit. At a gap of 25 or more only the sign survives.
		const int32x4_t shift = vmaxq_s32(vsubq_s32(delta, vdupq_n_s32(1)), vdupq_n_s32(0));
		const uint32x4_t mask = vshlq_u32(vdupq_n_u32(~0u), shift);
		return vandq_u32(bits, vbslq_u32(vcgtq_s32(delta, vdupq_n_s32(24)), vdupq_n_u32(0x80000000), mask));
	}

	__fi u32 MacFlags(uint32x4_t bits, uint32x4_t lanes)
	{
		const uint32x4_t zero = vceqzq_u32(vshlq_n_u32(bits, 1));
		const uint32x4_t negative = vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(bits), 31));
		return vaddvq_u32(vorrq_u32(vandq_u32(zero, lanes), vandq_u32(negative, vshlq_n_u32(lanes, 4))));
	}

	bool TryFmac(u32 code, u8 flags)
	{
		const u32 fs = (code >> 11) & 31;
		const u32 ft = (code >> 16) & 31;
		const u32 fd = (code >> 6) & 31;
		const uint32x4_t weights = {8, 4, 2, 1};
		const uint32x4_t lanes = vandq_u32(weights, vdupq_n_u32(code >> 21));
		const uint32x4_t mask = vtstq_u32(lanes, lanes);
		uint32x4_t a = vld1q_u32(VU0.VF[fs].UL);
		uint32x4_t b = (flags & FM_BROADCAST) ? vdupq_n_u32(VU0.VF[ft].UL[code & 3]) : vld1q_u32(VU0.VF[ft].UL);
		const bool accumulate = (flags & FM_MUL) && (flags & (FM_ADD | FM_SUB));
		uint32x4_t invalid = vorrq_u32(OutsideFmacRange(a), OutsideFmacRange(b));
		if (accumulate)
			invalid = vorrq_u32(invalid, OutsideFmacRange(vld1q_u32(VU0.ACC.UL)));
		if (vmaxvq_u32(invalid)) [[unlikely]]
			return false;

		u32 sticky = 0;
		if (flags & FM_MUL)
		{
			uint32x4_t product = vreinterpretq_u32_f32(vmulq_f32(vreinterpretq_f32_u32(a), vreinterpretq_f32_u32(b)));
			// Only a short tail can borrow into the rounded significand.
			// Its low 23 bits are independent of sign, exponent and hidden bit.
			const uint32x4_t tail = vandq_u32(vmulq_u32(a, b), vdupq_n_u32(0x7fffff));
			uint32x4_t check = vcltq_u32(tail, vdupq_n_u32(0x8000));
			// The truncated array only reads bits 0..15 of Ft. If all are
			// zero there is no partial product to borrow from column 15.
			check = vandq_u32(check, vtstq_u32(b, vdupq_n_u32(0xffff)));
			check = vandq_u32(check, vandq_u32(mask, vtstq_u32(product, vdupq_n_u32(0x7f800000))));
			if (vmaxvq_u32(check))
			{
				for (int i = 0; i < 4; ++i)
				{
					if (!check[i])
						continue;
					if ((a[i] & 0x7fffff) == 0)
					{
						// A power-of-two Fs gives an exact product. This is the
						// exact-tail Booth predicate from VuFmacFlags-arm64.h.
						const u32 ftBits = b[i];
						const u32 boundary = (ftBits >> 15) & ~((ftBits >> 14) & (ftBits >> 13));
						product[i] -= ((ftBits & 0x2aa) != 0 || (((ftBits >> 11) ^ boundary) & 1));
					}
					else if (R5900::Interpreter::OpcodeImpl::COP1::eeMulOneUlpLow(a[i], b[i]))
						product[i]--;
				}
			}
			b = product;
			if (accumulate)
			{
				const u32 mac = MacFlags(product, lanes);
				sticky = (mac & 15 ? 1 : 0) | (mac & 240 ? 2 : 0);
				a = vld1q_u32(VU0.ACC.UL);
			}
		}
		if (flags & (FM_ADD | FM_SUB))
		{
			const uint32x4_t ea = vshrq_n_u32(vshlq_n_u32(a, 1), 24);
			const uint32x4_t eb = vshrq_n_u32(vshlq_n_u32(b, 1), 24);
			a = GuardOperand(a, vreinterpretq_s32_u32(vsubq_u32(eb, ea)));
			b = GuardOperand(b, vreinterpretq_s32_u32(vsubq_u32(ea, eb)));
			if (flags & FM_SUB)
				b = veorq_u32(b, vdupq_n_u32(0x80000000));
			b = vreinterpretq_u32_f32(vaddq_f32(vreinterpretq_f32_u32(a), vreinterpretq_f32_u32(b)));
		}

		if ((flags & FM_ACC) || fd)
		{
			VECTOR& dst = (flags & FM_ACC) ? VU0.ACC : VU0.VF[fd];
			vst1q_u32(dst.UL, vbslq_u32(mask, b, vld1q_u32(dst.UL)));
		}
		VU0.code = code;
		// The range guard rules out overflow and underflow here. Keep both
		// stages' sticky bits, just as VU_STAT_UPDATE does for the scalar path.
		const u32 mac = MacFlags(b, lanes);
		const u32 cause = (mac & 15 ? 1 : 0) | (mac & 240 ? 2 : 0);
		VU0.macflag = (VU0.macflag & 0xffff0000) | mac;
		VU0.statusflag = (VU0.statusflag & 0xFC0) | cause | ((cause | sticky) << 6);
		VU0.VI[REG_STATUS_FLAG].UL = (VU0.VI[REG_STATUS_FLAG].UL & 0xFF0) | (VU0.statusflag & 0xFCF);
		VU0.VI[REG_MAC_FLAG].UL = VU0.macflag;
		return true;
	}
#endif

	/// Decodes one instruction. Ops writing r0 without side effects become NOPs.
	Class Decode(u32 code, u32 pc, Op& op)
	{
		const u32 opc = code >> 26;
		const u8 rs = (code >> 21) & 0x1F;
		const u8 rt = (code >> 16) & 0x1F;
		const u8 rd = (code >> 11) & 0x1F;
		const u8 sa = (code >> 6) & 0x1F;
		const u32 funct = code & 0x3F;
		const s32 simm = static_cast<s16>(code & 0xFFFF);
		const s32 uimm = code & 0xFFFF;

		op = {};
		op.args.rs = rs;
		op.args.rt = rt;
		op.args.rd = rd;
		op.args.sa = sa;
		op.pc = pc;

		const auto alu_rt = [&](Kind kind, s32 imm = 0) {
			if (rt == 0)
				return Class::Nop;
			op.kind = kind;
			op.args.imm = imm;
			return Class::Alu;
		};
		const auto alu_rd = [&](Kind kind) {
			if (rd == 0)
				return Class::Nop;
			op.kind = kind;
			return Class::Alu;
		};
		const auto mem = [&](Kind kind) {
			op.kind = kind;
			op.args.imm = simm;
			return Class::Flush;
		};
		const auto branch = [&](Kind kind, u32 target, u8 flags, u8 link) {
			op.kind = kind;
			op.args.aux = target;
			op.flags = flags;
			op.args.rd = link;
			return Class::Branch;
		};
		const auto interp = [&]() {
			const auto& opcode = R5900::GetInstruction(code);
			op.interp = opcode.interpret;
			op.kind = Kind::Interp;
			return (opcode.flags & IS_BRANCH) ? Class::Unsupported : Class::Flush;
		};
		const auto interp_end = [&]() {
			op.interp = R5900::GetInstruction(code).interpret;
			op.kind = Kind::InterpEnd;
			return Class::End;
		};

		const u32 branch_target = static_cast<u32>(simm * 4) + pc + 4;

		switch (opc)
		{
			case 0x00: // SPECIAL
				if (code == 0)
					return Class::Nop;
				switch (funct)
				{
					case 0x00: return alu_rd(Kind::SLL);
					case 0x02: return alu_rd(Kind::SRL);
					case 0x03: return alu_rd(Kind::SRA);
					case 0x04: return alu_rd(Kind::SLLV);
					case 0x06: return alu_rd(Kind::SRLV);
					case 0x07: return alu_rd(Kind::SRAV);
					case 0x08: return branch(Kind::JUMPR, 0, 0, 0);
					case 0x09: return branch(Kind::JUMPR, 0, rd ? FLAG_LINK : 0, rd);
					case 0x0A: return alu_rd(Kind::MOVZ);
					case 0x0B: return alu_rd(Kind::MOVN);
					case 0x0C: // SYSCALL
					case 0x0D: // BREAK
						return interp_end();
					case 0x0F: // SYNC
						return Class::Nop;
					case 0x10: return alu_rd(Kind::MFHI);
					case 0x11: op.kind = Kind::MTHI; return Class::Alu;
					case 0x12: return alu_rd(Kind::MFLO);
					case 0x13: op.kind = Kind::MTLO; return Class::Alu;
					case 0x14: return alu_rd(Kind::DSLLV);
					case 0x16: return alu_rd(Kind::DSRLV);
					case 0x17: return alu_rd(Kind::DSRAV);
					case 0x21: return alu_rd(Kind::ADDU);
					case 0x23: return alu_rd(Kind::SUBU);
					case 0x24: return alu_rd(Kind::AND);
					case 0x25:
						if (rt == 0 || rs == 0)
						{
							op.args.rs = rt == 0 ? rs : rt;
							return alu_rd(Kind::MOVE);
						}
						return alu_rd(Kind::OR);
					case 0x26: return alu_rd(Kind::XOR);
					case 0x27: return alu_rd(Kind::NOR);
					case 0x2A: return alu_rd(Kind::SLT);
					case 0x2B: return alu_rd(Kind::SLTU);
					case 0x2D:
						if (rt == 0 || rs == 0)
						{
							op.args.rs = rt == 0 ? rs : rt;
							return alu_rd(Kind::MOVE);
						}
						return alu_rd(Kind::DADDU);
					case 0x2F: return alu_rd(Kind::DSUBU);
					case 0x38: return alu_rd(Kind::DSLL);
					case 0x3A: return alu_rd(Kind::DSRL);
					case 0x3B: return alu_rd(Kind::DSRA);
					case 0x3C: op.args.sa = sa + 32; return alu_rd(Kind::DSLL);
					case 0x3E: op.args.sa = sa + 32; return alu_rd(Kind::DSRL);
					case 0x3F: op.args.sa = sa + 32; return alu_rd(Kind::DSRA);
					default: return interp();
				}

			case 0x01: // REGIMM
				switch (rt)
				{
					case 0x00: return branch(Kind::BLTZ, branch_target, 0, 0);
					case 0x01: return branch(Kind::BGEZ, branch_target, 0, 0);
					case 0x02: return branch(Kind::BLTZ, branch_target, FLAG_LIKELY, 0);
					case 0x03: return branch(Kind::BGEZ, branch_target, FLAG_LIKELY, 0);
					case 0x10: return branch(Kind::BLTZ, branch_target, FLAG_LINK, 31);
					case 0x11: return branch(Kind::BGEZ, branch_target, FLAG_LINK, 31);
					case 0x12: return branch(Kind::BLTZ, branch_target, FLAG_LINK | FLAG_LIKELY, 31);
					case 0x13: return branch(Kind::BGEZ, branch_target, FLAG_LINK | FLAG_LIKELY, 31);
					default: return interp();
				}

			case 0x02: return branch(Kind::JUMP, ((code & 0x03FFFFFF) << 2) | ((pc + 4) & 0xF0000000), 0, 0);
			case 0x03: return branch(Kind::JUMP, ((code & 0x03FFFFFF) << 2) | ((pc + 4) & 0xF0000000), FLAG_LINK, 31);
			case 0x04: return branch(Kind::BEQ, branch_target, 0, 0);
			case 0x05: return branch(Kind::BNE, branch_target, 0, 0);
			case 0x06: return branch(Kind::BLEZ, branch_target, 0, 0);
			case 0x07: return branch(Kind::BGTZ, branch_target, 0, 0);
			case 0x09:
				if (rs == 0)
					return alu_rt(Kind::LI, simm);
				return alu_rt(Kind::ADDIU, simm);
			case 0x0A: return alu_rt(Kind::SLTI, simm);
			case 0x0B: return alu_rt(Kind::SLTIU, simm);
			case 0x0C: return alu_rt(Kind::ANDI, uimm);
			case 0x0D:
				if (rs == 0)
					return alu_rt(Kind::LI, uimm);
				return alu_rt(Kind::ORI, uimm);
			case 0x0E: return alu_rt(Kind::XORI, uimm);
			case 0x0F: return alu_rt(Kind::LI, static_cast<s32>(code << 16));

			case 0x10: // COP0
				return (rs == 0x08) ? Class::Unsupported : interp_end();

			case 0x11: // COP1
				if (rs == 0x00)
				{
					if (rt == 0)
						return Class::Nop;
					op.kind = Kind::MFC1;
					return Class::Alu;
				}
				if (rs == 0x04)
				{
					op.kind = Kind::MTC1;
					return Class::Alu;
				}
				if (rs == 0x08 && rt < 4)
					return branch((rt & 1) ? Kind::BC1T : Kind::BC1F, branch_target, (rt & 2) ? FLAG_LIKELY : 0, 0);
				return interp();

			case 0x12: // COP2
				// BC2 can redirect the PC and execute a delay slot.
				if (rs == 8)
					return Class::Unsupported;
				if (rs < 16)
				{
					op.kind = Kind::Interp;
					op.interp = Int_COP2PrintTable[rs];
				}
				else
				{
					op.kind = Kind::Cop2Macro;
#if defined(ARCH_ARM64)
					op.flags = DecodeFmac(funct, sa);
#endif
					op.interp = funct < 60 ? Int_COP2SPECIAL1PrintTable[funct] :
						Int_COP2SPECIAL2PrintTable[(sa << 2) | (funct & 3)];
				}
				return Class::Flush;

			case 0x14: return branch(Kind::BEQ, branch_target, FLAG_LIKELY, 0);
			case 0x15: return branch(Kind::BNE, branch_target, FLAG_LIKELY, 0);
			case 0x16: return branch(Kind::BLEZ, branch_target, FLAG_LIKELY, 0);
			case 0x17: return branch(Kind::BGTZ, branch_target, FLAG_LIKELY, 0);
			case 0x19: return alu_rt(Kind::DADDIU, simm);

			case 0x1E: return mem(Kind::LQ);
			case 0x1F: return mem(Kind::SQ);
			case 0x20: return mem(Kind::LB);
			case 0x21: return mem(Kind::LH);
			case 0x23: return mem(Kind::LW);
			case 0x24: return mem(Kind::LBU);
			case 0x25: return mem(Kind::LHU);
			case 0x27: return mem(Kind::LWU);
			case 0x28: return mem(Kind::SB);
			case 0x29: return mem(Kind::SH);
			case 0x2B: return mem(Kind::SW);
			case 0x31: return mem(Kind::LWC1);
			case 0x33: // PREF
				return Class::Nop;
			case 0x36: return mem(Kind::LQC2);
			case 0x37: return mem(Kind::LD);
			case 0x39: return mem(Kind::SWC1);
			case 0x3E: return mem(Kind::SQC2);
			case 0x3F: return mem(Kind::SD);

			default:
				return interp();
		}
	}

	// PCSX2 flat interpreter weights, in eighths of an EE cycle. ARMSX2's
	// opcode table no longer stores these. Resolve once when decoding.
	u32 FlatCycles(u32 code)
	{
		constexpr u32 normal = 9, branch = 11, cop = 7, memory = 14;
		constexpr u32 mult = 2 * 8, div = 14 * 8, mmi = 14;
		const u32 fn = code & 63;
		const u32 rs = (code >> 21) & 31;
		const u32 sa = (code >> 6) & 31;
		switch (code >> 26)
		{
			case 0x00:
				if (fn == 0x18 || fn == 0x19)
					return mult;
				if (fn == 0x1A || fn == 0x1B)
					return div;
				return (fn >= 0x30 && fn <= 0x36 && fn != 0x35) ? branch : normal;
			case 0x01:
				return ((code >> 16) & 31) >= 0x18 ? normal : branch;
			case 0x04: case 0x05: case 0x06: case 0x07:
			case 0x14: case 0x15: case 0x16: case 0x17:
				return branch;
			case 0x10:
				return rs == 8 ? branch : cop;
			case 0x11:
				if (rs != 0x10)
					return rs == 8 ? branch : cop;
				switch (fn)
				{
					case 0x02: case 0x1A: // MUL, MULA
					case 0x1C: case 0x1D: case 0x1E: case 0x1F: // MADD, MSUB, MADDA, MSUBA
						return 4 * 8;
					case 0x03: case 0x04: return 6 * 8; // DIV, SQRT
					case 0x16: return 8 * 8; // RSQRT
					default: return cop;
				}
			case 0x1C:
				switch (fn)
				{
					case 0x00: case 0x01: case 0x18: case 0x19: case 0x20: case 0x21: return mult;
					case 0x1A: case 0x1B: return div;
					case 0x10: case 0x11: case 0x12: case 0x13: return normal;
					case 0x09: // MMI2
						switch (sa)
						{
							case 0x0D: case 0x1D: return 22 * 8;
							case 0x00: case 0x04: case 0x08: case 0x09: case 0x0C:
							case 0x10: case 0x11: case 0x14: case 0x15: case 0x1C: return 3 * 8;
							default: return mmi;
						}
					case 0x29: // MMI3
						if (sa == 0x0D)
							return 22 * 8;
						return (sa == 0 || sa == 0x0C) ? 3 * 8 : mmi;
					default: return mmi;
				}
			case 0x1A: case 0x1B: case 0x1E: case 0x1F:
			case 0x20: case 0x21: case 0x22: case 0x23: case 0x24: case 0x25: case 0x26: case 0x27:
			case 0x28: case 0x29: case 0x2A: case 0x2B: case 0x2C: case 0x2D: case 0x2E:
			case 0x31: case 0x36: case 0x37: case 0x39: case 0x3E: case 0x3F:
				return memory;
			default:
				return normal;
		}
	}

	/// Builds a block at `start`. Cycle charges are the flat opcode weights, not the issue model.
	Block* BuildBlock(u32 start, const u32* src)
	{
		if (s_arena_used + MAX_BLOCK_BYTES > ARENA_SIZE)
			ClearCache();

		const u32 page_words = (VTLB_PAGE_SIZE - (start & VTLB_PAGE_MASK)) >> 2;
		const u32 max_words = std::min(MAX_BLOCK_INSNS, page_words);

		u32 nops = 0;
		u32 nwords = 0;
		u32 pending = 0;
		bool terminated = false;
		bool fallback = false;
		bool idle = false;
		bool register_loop = false;
		bool registers_only = true;

		const auto emit = [&](const Op& op) -> Op& {
			s_scratch_ops[nops] = op;
			return s_scratch_ops[nops++];
		};
		const auto emit_fallthrough = [&](u32 next_pc) {
			Op& op = emit(Op{});
			op.kind = Kind::Fallthrough;
			op.cyc = pending;
			op.args.aux = next_pc;
			pending = 0;
		};

		for (u32 i = 0; i < max_words && !terminated; i++)
		{
			const u32 pc = start + i * 4;
			const u32 code = src[i];
			Op op;
			const Class cls = Decode(code, pc, op);

			switch (cls)
			{
				case Class::Nop:
					pending += FlatCycles(code);
					nwords = i + 1;
					break;

				case Class::Alu:
					emit(op);
					pending += FlatCycles(code);
					nwords = i + 1;
					break;

				case Class::Flush:
					registers_only = false;
					op.cyc = pending + FlatCycles(code);
					pending = 0;
					emit(op);
					nwords = i + 1;
					break;

				case Class::End:
					op.cyc = pending + FlatCycles(code);
					pending = 0;
					emit(op);
					nwords = i + 1;
					terminated = true;
					break;

				case Class::Branch:
				{
					// The delay slot must sit in the same page and be an op we can run inline.
					Op ds;
					const Class ds_cls = (i + 1 < page_words) ? Decode(src[i + 1], pc + 4, ds) : Class::Unsupported;
					if (ds_cls == Class::Branch || ds_cls == Class::End || ds_cls == Class::Unsupported)
					{
						if (i == 0)
							fallback = true;
						else
							emit_fallthrough(pc);
						nwords = std::max(nwords, 1u);
						terminated = true;
						break;
					}

					op.cyc = pending + FlatCycles(code);
					pending = 0;
					nwords = i + 2;
					terminated = true;
					if (op.kind != Kind::JUMPR && op.args.aux == start)
					{
						idle = IsIdleLoop(src, nwords);
						register_loop = registers_only && (ds_cls == Class::Alu || ds_cls == Class::Nop);
					}

					const u32 ds_cycles = FlatCycles(src[i + 1]);
					// A pure slot can run first if it cannot change the condition or
					// target. Conservatively check both possible destinations. Keep
					// link writes and annulled slots in architectural order.
					const auto independent = [&](u8 reg) {
						return !reg || (reg != op.args.rs && reg != op.args.rt);
					};
					const bool hoist = ds_cls == Class::Alu && !(op.flags & FLAG_LINK) &&
						independent(ds.args.rd) && independent(ds.args.rt);
					if ((ds_cls == Class::Nop || hoist) && !(op.flags & FLAG_LIKELY))
					{
						if (hoist)
							emit(ds);
						op.flags |= FLAG_SLOT_DONE;
						op.cyc += ds_cycles;
						emit(op);
						break;
					}
					emit(op);
					if (ds_cls == Class::Alu || ds_cls == Class::Nop)
					{
						if (ds_cls == Class::Alu)
							emit(ds);
						pending += ds_cycles;
					}
					else
					{
						ds.cyc = ds_cycles;
						emit(ds);
					}

					Op& end = emit(Op{});
					end.kind = Kind::BranchEnd;
					end.cyc = pending;
					end.args.aux = pc + 8;
					break;
				}

				case Class::Unsupported:
					if (i == 0)
					{
						fallback = true;
						nwords = 1;
					}
					else
					{
						emit_fallthrough(pc);
					}
					terminated = true;
					break;
			}
		}

		if (!terminated)
			emit_fallthrough(start + nwords * 4);

		const size_t bytes = (sizeof(Block) + nops * sizeof(Op) + nwords * sizeof(u32) + 7) & ~static_cast<size_t>(7);
		Block* b = reinterpret_cast<Block*>(s_arena + s_arena_used);
		s_arena_used += bytes;

		b->start = start;
		b->nwords = static_cast<u16>(nwords);
		b->nops = static_cast<u16>(nops);
		b->valid = true;
		b->idle = idle;
		b->register_loop = register_loop;
		b->fallback = fallback;
		b->link[0] = nullptr;
		b->link[1] = nullptr;
		std::memcpy(b->ops(), s_scratch_ops, nops * sizeof(Op));
		std::memcpy(b->raw(), src, nwords * sizeof(u32));
		return b;
	}

	// RAM accesses cannot redirect the PC. Keep their cycles in the loop
	// until a handler, counter, branch or block exit can observe them.
	__fi void PublishMemory(const Op* op, u32& deferred)
	{
		cpuBlockCycles += deferred;
		deferred = 0;
		cpuRegs.pc = op->pc + 4;
	}

	template <typename T>
	__fi T ReadMem(const Op* op, u32& deferred, u32 addr)
	{
		const auto vmv = vtlbdata.vmap[addr >> VTLB_PAGE_BITS];
		if (!vmv.isHandler(addr)) [[likely]]
			return *reinterpret_cast<const T*>(vmv.assumePtr(addr));
		PublishMemory(op, deferred);
		return vtlb_memRead<T>(addr);
	}

	template <typename T>
	__fi void WriteMem(const Op* op, u32& deferred, u32 addr, T data)
	{
		const auto vmv = vtlbdata.vmap[addr >> VTLB_PAGE_BITS];
		if (!vmv.isHandler(addr)) [[likely]]
		{
			*reinterpret_cast<T*>(vmv.assumePtr(addr)) = data;
			return;
		}
		PublishMemory(op, deferred);
		vtlb_memWrite<T>(addr, data);
	}

	__fi r128 ReadMem128(const Op* op, u32& deferred, u32 addr)
	{
		const auto vmv = vtlbdata.vmap[addr >> VTLB_PAGE_BITS];
		if (!vmv.isHandler(addr)) [[likely]]
			return r128_load(reinterpret_cast<const void*>(vmv.assumePtr(addr)));
		PublishMemory(op, deferred);
		return vtlb_memRead128(addr);
	}

	__fi void WriteMem128(const Op* op, u32& deferred, u32 addr, const GPR_reg& value)
	{
		const auto vmv = vtlbdata.vmap[addr >> VTLB_PAGE_BITS];
		if (!vmv.isHandler(addr)) [[likely]]
		{
			std::memcpy(reinterpret_cast<void*>(vmv.assumePtr(addr)), &value, sizeof(value));
			return;
		}
		PublishMemory(op, deferred);
		vtlb_memWrite128(addr, r128_load(&value));
	}

	/// Runs the interpreter handler with execI()'s register conventions. Returns false if pc was redirected.
	__fi bool RunInterp(const Block* b, const Op* op)
	{
		cpuRegs.code = b->raw()[(op->pc - b->start) >> 2];
		cpuRegs.pc = op->pc + 4;
		if (op->kind == Kind::Interp || op->kind == Kind::InterpEnd)
			op->interp();
		else
			R5900::GetInstruction(cpuRegs.code).interpret();
		return cpuRegs.pc == op->pc + 4;
	}

	/// The interpreter forces an event test after loads from the EE counters (ESPN games rely on it).
	__fi bool IsCounterAddr(u32 addr)
	{
		return (addr & 0xFFFFE000) == 0x10000000;
	}

	__fi void CommitCycles()
	{
		// The governor can change the effective rate even at a nominal setting of zero.
		if (EECycleRate::GetEffective() == 0) [[likely]]
		{
			cpuRegs.cycle += std::max(1u, cpuBlockCycles >> 3);
			cpuBlockCycles &= 7;
			return;
		}
		intUpdateCPUCycles();
	}

	__fi bool CounterSync(const Op* op, u32& deferred)
	{
		if (deferred)
			PublishMemory(op, deferred);
		CommitCycles();
		intEventTest();
		return cpuRegs.pc == op->pc + 4;
	}

	__fi int ExecuteBlock(const Block* b)
	{
		GPR_reg* const gpr = cpuRegs.GPR.r;
		const u32 mult = 2 - ((cpuRegs.CP0.n.Config >> 18) & 0x1);
		u32 target = 0;
		bool taken = false;
		int exit_kind = EXIT_OTHER;

		u32 deferred = 0;

#define FLUSH_CYCLES() \
	do \
	{ \
		cpuBlockCycles += deferred + op->cyc * mult; \
		deferred = 0; \
	} while (0)
#define INTERP_OR_EXIT() \
	do \
	{ \
		if (!RunInterp(b, op)) \
			goto exit_other; \
	} while (0)

	repeat_block:
		for (const Op* op = b->ops();; ++op)
		{
			// All entries are emitted by Decode or the block terminators.
#if defined(__clang__)
			__builtin_assume(op->kind <= Kind::Fallthrough);
#endif
			switch (op->kind)
			{
				case Kind::LI: gpr[op->args.rt].SD[0] = op->args.imm; continue;
				case Kind::MOVE: gpr[op->args.rd].UD[0] = gpr[op->args.rs].UD[0]; continue;
				case Kind::ADDIU: gpr[op->args.rt].SD[0] = static_cast<s32>(gpr[op->args.rs].UL[0] + static_cast<u32>(op->args.imm)); continue;
				case Kind::DADDIU: gpr[op->args.rt].UD[0] = gpr[op->args.rs].UD[0] + static_cast<u64>(op->args.imm); continue;
				case Kind::SLTI: gpr[op->args.rt].UD[0] = (gpr[op->args.rs].SD[0] < op->args.imm) ? 1 : 0; continue;
				case Kind::SLTIU: gpr[op->args.rt].UD[0] = (gpr[op->args.rs].UD[0] < static_cast<u64>(op->args.imm)) ? 1 : 0; continue;
				case Kind::ANDI: gpr[op->args.rt].UD[0] = gpr[op->args.rs].UD[0] & static_cast<u64>(op->args.imm); continue;
				case Kind::ORI: gpr[op->args.rt].UD[0] = gpr[op->args.rs].UD[0] | static_cast<u64>(op->args.imm); continue;
				case Kind::XORI: gpr[op->args.rt].UD[0] = gpr[op->args.rs].UD[0] ^ static_cast<u64>(op->args.imm); continue;
				case Kind::ADDU: gpr[op->args.rd].SD[0] = static_cast<s32>(gpr[op->args.rs].UL[0] + gpr[op->args.rt].UL[0]); continue;
				case Kind::SUBU: gpr[op->args.rd].SD[0] = static_cast<s32>(gpr[op->args.rs].UL[0] - gpr[op->args.rt].UL[0]); continue;
				case Kind::DADDU: gpr[op->args.rd].UD[0] = gpr[op->args.rs].UD[0] + gpr[op->args.rt].UD[0]; continue;
				case Kind::DSUBU: gpr[op->args.rd].UD[0] = gpr[op->args.rs].UD[0] - gpr[op->args.rt].UD[0]; continue;
				case Kind::AND: gpr[op->args.rd].UD[0] = gpr[op->args.rs].UD[0] & gpr[op->args.rt].UD[0]; continue;
				case Kind::OR: gpr[op->args.rd].UD[0] = gpr[op->args.rs].UD[0] | gpr[op->args.rt].UD[0]; continue;
				case Kind::XOR: gpr[op->args.rd].UD[0] = gpr[op->args.rs].UD[0] ^ gpr[op->args.rt].UD[0]; continue;
				case Kind::NOR: gpr[op->args.rd].UD[0] = ~(gpr[op->args.rs].UD[0] | gpr[op->args.rt].UD[0]); continue;
				case Kind::SLT: gpr[op->args.rd].UD[0] = (gpr[op->args.rs].SD[0] < gpr[op->args.rt].SD[0]) ? 1 : 0; continue;
				case Kind::SLTU: gpr[op->args.rd].UD[0] = (gpr[op->args.rs].UD[0] < gpr[op->args.rt].UD[0]) ? 1 : 0; continue;
				case Kind::SLL: gpr[op->args.rd].SD[0] = static_cast<s32>(gpr[op->args.rt].UL[0] << op->args.sa); continue;
				case Kind::SRL: gpr[op->args.rd].SD[0] = static_cast<s32>(gpr[op->args.rt].UL[0] >> op->args.sa); continue;
				case Kind::SRA: gpr[op->args.rd].SD[0] = static_cast<s32>(gpr[op->args.rt].SL[0] >> op->args.sa); continue;
				case Kind::SLLV: gpr[op->args.rd].SD[0] = static_cast<s32>(gpr[op->args.rt].UL[0] << (gpr[op->args.rs].UL[0] & 0x1F)); continue;
				case Kind::SRLV: gpr[op->args.rd].SD[0] = static_cast<s32>(gpr[op->args.rt].UL[0] >> (gpr[op->args.rs].UL[0] & 0x1F)); continue;
				case Kind::SRAV: gpr[op->args.rd].SD[0] = static_cast<s32>(gpr[op->args.rt].SL[0] >> (gpr[op->args.rs].UL[0] & 0x1F)); continue;
				case Kind::DSLL: gpr[op->args.rd].UD[0] = gpr[op->args.rt].UD[0] << op->args.sa; continue;
				case Kind::DSRL: gpr[op->args.rd].UD[0] = gpr[op->args.rt].UD[0] >> op->args.sa; continue;
				case Kind::DSRA: gpr[op->args.rd].SD[0] = gpr[op->args.rt].SD[0] >> op->args.sa; continue;
				case Kind::DSLLV: gpr[op->args.rd].UD[0] = gpr[op->args.rt].UD[0] << (gpr[op->args.rs].UL[0] & 0x3F); continue;
				case Kind::DSRLV: gpr[op->args.rd].UD[0] = gpr[op->args.rt].UD[0] >> (gpr[op->args.rs].UL[0] & 0x3F); continue;
				case Kind::DSRAV: gpr[op->args.rd].SD[0] = gpr[op->args.rt].SD[0] >> (gpr[op->args.rs].UL[0] & 0x3F); continue;
				case Kind::MOVZ:
					if (gpr[op->args.rt].UD[0] == 0)
						gpr[op->args.rd].UD[0] = gpr[op->args.rs].UD[0];
					continue;
				case Kind::MOVN:
					if (gpr[op->args.rt].UD[0] != 0)
						gpr[op->args.rd].UD[0] = gpr[op->args.rs].UD[0];
					continue;
				case Kind::MFHI: gpr[op->args.rd].UD[0] = cpuRegs.HI.UD[0]; continue;
				case Kind::MFLO: gpr[op->args.rd].UD[0] = cpuRegs.LO.UD[0]; continue;
				case Kind::MTHI: cpuRegs.HI.UD[0] = gpr[op->args.rs].UD[0]; continue;
				case Kind::MTLO: cpuRegs.LO.UD[0] = gpr[op->args.rs].UD[0]; continue;
				case Kind::MFC1: gpr[op->args.rt].SD[0] = static_cast<s32>(fpuRegs.fpr[op->args.rd].Word()); continue;
				case Kind::MTC1: fpuRegs.fpr[op->args.rd].SetWord(gpr[op->args.rt].UL[0]); continue;

				case Kind::LB:
				{
					deferred += op->cyc * mult;
					const u32 addr = gpr[op->args.rs].UL[0] + static_cast<u32>(op->args.imm);
					const s8 v = static_cast<s8>(ReadMem<u8>(op, deferred, addr));
					if (op->args.rt)
					{
						gpr[op->args.rt].SD[0] = v;
						if (IsCounterAddr(addr) && !CounterSync(op, deferred))
							goto exit_other;
					}
					continue;
				}
				case Kind::LBU:
				{
					deferred += op->cyc * mult;
					const u32 addr = gpr[op->args.rs].UL[0] + static_cast<u32>(op->args.imm);
					const u8 v = ReadMem<u8>(op, deferred, addr);
					if (op->args.rt)
					{
						gpr[op->args.rt].UD[0] = v;
						if (IsCounterAddr(addr) && !CounterSync(op, deferred))
							goto exit_other;
					}
					continue;
				}
				case Kind::LH:
				{
					deferred += op->cyc * mult;
					const u32 addr = gpr[op->args.rs].UL[0] + static_cast<u32>(op->args.imm);
					if (addr & 1) [[unlikely]]
					{
						PublishMemory(op, deferred);
						INTERP_OR_EXIT();
						continue;
					}
					const s16 v = static_cast<s16>(ReadMem<u16>(op, deferred, addr));
					if (op->args.rt)
					{
						gpr[op->args.rt].SD[0] = v;
						if (IsCounterAddr(addr) && !CounterSync(op, deferred))
							goto exit_other;
					}
					continue;
				}
				case Kind::LHU:
				{
					deferred += op->cyc * mult;
					const u32 addr = gpr[op->args.rs].UL[0] + static_cast<u32>(op->args.imm);
					if (addr & 1) [[unlikely]]
					{
						PublishMemory(op, deferred);
						INTERP_OR_EXIT();
						continue;
					}
					const u16 v = ReadMem<u16>(op, deferred, addr);
					if (op->args.rt)
					{
						gpr[op->args.rt].UD[0] = v;
						if (IsCounterAddr(addr) && !CounterSync(op, deferred))
							goto exit_other;
					}
					continue;
				}
				case Kind::LW:
				{
					deferred += op->cyc * mult;
					const u32 addr = gpr[op->args.rs].UL[0] + static_cast<u32>(op->args.imm);
					if (addr & 3) [[unlikely]]
					{
						PublishMemory(op, deferred);
						INTERP_OR_EXIT();
						continue;
					}
					const u32 v = ReadMem<u32>(op, deferred, addr);
					if (op->args.rt)
					{
						gpr[op->args.rt].SD[0] = static_cast<s32>(v);
						if (IsCounterAddr(addr) && !CounterSync(op, deferred))
							goto exit_other;
					}
					continue;
				}
				case Kind::LWU:
				{
					deferred += op->cyc * mult;
					const u32 addr = gpr[op->args.rs].UL[0] + static_cast<u32>(op->args.imm);
					if (addr & 3) [[unlikely]]
					{
						PublishMemory(op, deferred);
						INTERP_OR_EXIT();
						continue;
					}
					const u32 v = ReadMem<u32>(op, deferred, addr);
					if (op->args.rt)
						gpr[op->args.rt].UD[0] = v;
					continue;
				}
				case Kind::LD:
				{
					deferred += op->cyc * mult;
					const u32 addr = gpr[op->args.rs].UL[0] + static_cast<u32>(op->args.imm);
					if (addr & 7) [[unlikely]]
					{
						PublishMemory(op, deferred);
						INTERP_OR_EXIT();
						continue;
					}
					const u64 v = ReadMem<u64>(op, deferred, addr);
					if (op->args.rt)
						gpr[op->args.rt].UD[0] = v;
					continue;
				}
				case Kind::LQ:
				{
					deferred += op->cyc * mult;
					const u32 addr = (gpr[op->args.rs].UL[0] + static_cast<u32>(op->args.imm)) & ~0xFu;
					const r128 v = ReadMem128(op, deferred, addr);
					if (op->args.rt)
						r128_store(&gpr[op->args.rt], v);
					continue;
				}
				case Kind::SB:
				{
					deferred += op->cyc * mult;
					const u32 addr = gpr[op->args.rs].UL[0] + static_cast<u32>(op->args.imm);
					WriteMem<u8>(op, deferred, addr, gpr[op->args.rt].UC[0]);
					continue;
				}
				case Kind::SH:
				{
					deferred += op->cyc * mult;
					const u32 addr = gpr[op->args.rs].UL[0] + static_cast<u32>(op->args.imm);
					if (addr & 1) [[unlikely]]
					{
						PublishMemory(op, deferred);
						INTERP_OR_EXIT();
						continue;
					}
					WriteMem<u16>(op, deferred, addr, gpr[op->args.rt].US[0]);
					continue;
				}
				case Kind::SW:
				{
					deferred += op->cyc * mult;
					const u32 addr = gpr[op->args.rs].UL[0] + static_cast<u32>(op->args.imm);
					if (addr & 3) [[unlikely]]
					{
						PublishMemory(op, deferred);
						INTERP_OR_EXIT();
						continue;
					}
					WriteMem<u32>(op, deferred, addr, gpr[op->args.rt].UL[0]);
					continue;
				}
				case Kind::SD:
				{
					deferred += op->cyc * mult;
					const u32 addr = gpr[op->args.rs].UL[0] + static_cast<u32>(op->args.imm);
					if (addr & 7) [[unlikely]]
					{
						PublishMemory(op, deferred);
						INTERP_OR_EXIT();
						continue;
					}
					WriteMem<u64>(op, deferred, addr, gpr[op->args.rt].UD[0]);
					continue;
				}
				case Kind::SQ:
				{
					deferred += op->cyc * mult;
					const u32 addr = (gpr[op->args.rs].UL[0] + static_cast<u32>(op->args.imm)) & ~0xFu;
					WriteMem128(op, deferred, addr, gpr[op->args.rt]);
					continue;
				}
				case Kind::LWC1:
				{
					deferred += op->cyc * mult;
					const u32 addr = gpr[op->args.rs].UL[0] + static_cast<u32>(op->args.imm);
					if (addr & 3) [[unlikely]]
					{
						PublishMemory(op, deferred);
						INTERP_OR_EXIT();
						continue;
					}
					fpuRegs.fpr[op->args.rt].SetWord(ReadMem<u32>(op, deferred, addr));
					continue;
				}
				case Kind::SWC1:
				{
					deferred += op->cyc * mult;
					const u32 addr = gpr[op->args.rs].UL[0] + static_cast<u32>(op->args.imm);
					if (addr & 3) [[unlikely]]
					{
						PublishMemory(op, deferred);
						INTERP_OR_EXIT();
						continue;
					}
					WriteMem<u32>(op, deferred, addr, fpuRegs.fpr[op->args.rt].Word());
					continue;
				}

				case Kind::LQC2:
				case Kind::SQC2:
				{
					deferred += op->cyc * mult;
					const u32 addr = gpr[op->args.rs].UL[0] + static_cast<u32>(op->args.imm);
					// Let the original handler sync an active VU0, handle unusual
					// alignment and preserve the original code on a TLB fault.
					const auto vmv = vtlbdata.vmap[addr >> VTLB_PAGE_BITS];
					if ((VU0.VI[REG_VPU_STAT].UL & 1) || (addr & 15) || vmv.isHandler(addr)) [[unlikely]]
					{
						PublishMemory(op, deferred);
						INTERP_OR_EXIT();
						continue;
					}
					void* const ptr = reinterpret_cast<void*>(vmv.assumePtr(addr));
					if (op->kind == Kind::SQC2)
						std::memcpy(ptr, &VU0.VF[op->args.rt], sizeof(VECTOR));
					else if (op->args.rt)
						std::memcpy(&VU0.VF[op->args.rt], ptr, sizeof(VECTOR));
					continue;
				}

				case Kind::Cop2Macro:
				next_macro:
					FLUSH_CYCLES();
					cpuRegs.code = b->raw()[(op->pc - b->start) >> 2];
					cpuRegs.pc = op->pc + 4;
					// COP2_SPECIAL waits for micro mode before issuing a macro.
					if (VU0.VI[REG_VPU_STAT].UL & 1) [[unlikely]]
						_vu0FinishMicro();
#if defined(ARCH_ARM64)
					if (op->flags && TryFmac(cpuRegs.code, op->flags))
					{
						// A macro cannot terminate a block. Bypass the general
						// opcode dispatch for a run of vector arithmetic.
						if (op[1].kind == Kind::Cop2Macro)
						{
							++op;
							goto next_macro;
						}
						continue;
					}
#endif
					op->interp();
					if (cpuRegs.pc != op->pc + 4) [[unlikely]]
						goto exit_other;
					continue;

				case Kind::Interp:
					for (;;)
					{
						FLUSH_CYCLES();
						INTERP_OR_EXIT();
						if (op[1].kind != Kind::Interp)
							break;
						++op;
					}
					continue;

				case Kind::InterpEnd:
					FLUSH_CYCLES();
					if (!RunInterp(b, op))
						goto exit_other;
					exit_kind = EXIT_FALL;
					goto exit_block;

				// Conditions read registers before the delay slot executes, as on hardware.
				case Kind::BEQ: taken = gpr[op->args.rs].SD[0] == gpr[op->args.rt].SD[0]; target = op->args.aux; goto branch;
				case Kind::BNE: taken = gpr[op->args.rs].SD[0] != gpr[op->args.rt].SD[0]; target = op->args.aux; goto branch;
				case Kind::BLEZ: taken = gpr[op->args.rs].SD[0] <= 0; target = op->args.aux; goto branch;
				case Kind::BGTZ: taken = gpr[op->args.rs].SD[0] > 0; target = op->args.aux; goto branch;
				case Kind::BLTZ: taken = gpr[op->args.rs].SD[0] < 0; target = op->args.aux; goto branch;
				case Kind::BGEZ: taken = gpr[op->args.rs].SD[0] >= 0; target = op->args.aux; goto branch;
				case Kind::BC1F: taken = (fpuRegs.fprc[31] & 0x00800000) == 0; target = op->args.aux; goto branch;
				case Kind::BC1T: taken = (fpuRegs.fprc[31] & 0x00800000) != 0; target = op->args.aux; goto branch;
				case Kind::JUMP: taken = true; target = op->args.aux; goto branch;
				case Kind::JUMPR: taken = true; target = gpr[op->args.rs].UL[0]; goto branch;

				case Kind::BranchEnd:
					FLUSH_CYCLES();
					if (taken)
					{
						cpuRegs.branch = 0;
						cpuRegs.pc = target;
						exit_kind = EXIT_TAKEN;
					}
					else
					{
						cpuRegs.pc = op->args.aux;
						exit_kind = EXIT_FALL;
					}
					goto exit_block;

				case Kind::Fallthrough:
					FLUSH_CYCLES();
					cpuRegs.pc = op->args.aux;
					exit_kind = EXIT_FALL;
					goto exit_block;
			}

		branch:
			FLUSH_CYCLES();
			if (op->flags & FLAG_LINK)
				gpr[op->args.rd].UD[0] = op->pc + 8;
			if (op->flags & FLAG_SLOT_DONE)
			{
				cpuRegs.pc = taken ? target : op->pc + 8;
				exit_kind = taken ? EXIT_TAKEN : EXIT_FALL;
				goto exit_block;
			}
			if (taken)
			{
				// Marks the delay slot so exceptions raised in it set Cause.BD (see cpuException).
				cpuRegs.branch = 1;
			}
			else if (op->flags & FLAG_LIKELY)
			{
				cpuRegs.pc = op->pc + 8;
				exit_kind = EXIT_FALL;
				goto exit_block;
			}
		}

	exit_other:
		exit_kind = EXIT_OTHER;

	exit_block:
#undef INTERP_OR_EXIT
#undef FLUSH_CYCLES

		CommitCycles();

		if (exit_kind == EXIT_TAKEN && b->idle && target == b->start && EmuConfig.Speedhacks.WaitLoop)
		{
			// Nothing changes between iterations, so skip straight to the next scheduled event.
			if (static_cast<s64>(cpuRegs.nextEventCycle - cpuRegs.cycle) > 0)
				cpuRegs.cycle = cpuRegs.nextEventCycle;
			eeFastForwardKind |= IopThread::FastForward::WaitLoop;
			intEventTest();
		}
		else if (static_cast<s64>(cpuRegs.cycle - cpuRegs.nextEventCycle) >= 0)
		{
			intEventTest();
		}
		else if (exit_kind == EXIT_TAKEN && b->register_loop)
		{
			// Nothing can invalidate the block until the next event. Still charge every iteration.
			goto repeat_block;
		}

		return exit_kind;
	}
} // namespace

bool R5900FastInterp::IsUsable()
{
#if defined(PCSX2_DEVBUILD) || defined(PCSX2_RECOMPILER_TESTS)
	// Debug stepping and the interpreter oracle need the one-instruction path.
	return false;
#else
	return EmuConfig.Cpu.Recompiler.EnableFastInterp && !CHECK_EEREC && !CHECK_CACHE &&
		   !EmuConfig.Gamefixes.GoemonTlbHack;
#endif
}

// Keep one dispatch loop for boot and gameplay so that the operation loop
// and successor lookup can share registers across block boundaries.
static __noinline void RunBlocks(bool boot, u32 eeload_main, u32 eeload_exec, u32 elf_entry)
{
	if (!R5900FastInterp::IsUsable() || !AllocateCache())
		return;

	// Blocks start fresh issue paths; a delay slot the plain interpreter still owes must run there first.
	if (!intIssueBeginFastPath())
		return;

	Block* prev = nullptr;
	u32 prev_epoch = 0;
	int prev_exit = EXIT_OTHER;

	for (;;)
	{
		if (s_reset_pending)
		{
			s_reset_pending = false;
			ClearCache();
			if (!R5900FastInterp::IsUsable())
				return;
		}

		const u32 pc = cpuRegs.pc;
		if (pc & 3)
			return;

		if (boot) [[unlikely]]
		{
			// A block never crosses a page. Step the hook pages so the loader
			// sees every entry, including one reached by straight-line code.
			const auto same_page = [pc](u32 addr) { return (pc ^ addr) < VTLB_PAGE_SIZE; };
			if (same_page(EELOAD_START) || same_page(eeload_main) || same_page(eeload_exec) || same_page(elf_entry))
				return;
		}

		const auto vmv = vtlbdata.vmap[pc >> VTLB_PAGE_BITS];
		if (vmv.isHandler(pc))
			return;
		const u32* src = reinterpret_cast<const u32*>(vmv.assumePtr(pc));

		const bool prev_live = prev && prev_epoch == s_epoch && prev_exit != EXIT_OTHER;
		Block* b = nullptr;
		if (prev_live)
		{
			Block* linked = prev->link[prev_exit];
			if (linked && linked->start == pc && linked->valid)
				b = linked;
		}

		if (!b)
		{
			const u32 slot = HashPC(pc);
			b = s_table[slot];
			if (!b || b->start != pc || !b->valid)
			{
				b = BuildBlock(pc, src);
				s_table[slot] = b;
			}
			if (prev_live && prev_epoch == s_epoch)
				prev->link[prev_exit] = b;
		}

		if (!BlockMatches(b, src)) [[unlikely]]
		{
			// Self-modifying code: drop the stale block and decode again from memory.
			b->valid = false;
			b = BuildBlock(pc, src);
			s_table[HashPC(pc)] = b;
		}

		if (b->fallback)
			return;

		prev = b;
		prev_epoch = s_epoch;
		prev_exit = ExecuteBlock(b);
	}
}

void R5900FastInterp::Run()
{
	RunBlocks(false, 0, 0, 0);
}

void R5900FastInterp::RunBoot(u32 eeload_main, u32 eeload_exec, u32 elf_entry)
{
	RunBlocks(true, eeload_main, eeload_exec, elf_entry);
}

void R5900FastInterp::Reset()
{
	s_reset_pending = true;
}

void R5900FastInterp::Shutdown()
{
	std::free(s_arena);
	std::free(s_table);
	s_arena = nullptr;
	s_table = nullptr;
	s_arena_used = 0;
	s_reset_pending = false;
	s_epoch++;
}
