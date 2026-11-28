// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "Common.h"
#include "R5900FastInterp.h"
#include "R5900OpcodeTables.h"
#include "vtlb.h"

#include <cstdlib>
#include <cstring>

using namespace vtlb_private;

// Shared with the plain interpreter so both paths settle cycles through intUpdateCPUCycles().
extern u32 cpuBlockCycles;

// Physical 4 KB pages in the low 512 MB. A store bumps only its page, so a hot
// code page is not recompared just because the stack was written.
static u32 s_page_epoch[1 << 17];
static u32 s_bulk_epoch;

// Host pointer for one direct-mapped 4 KB page. Consecutive loads in a loop stay on it.
static u32 s_fast_page = ~0u;
static uptr s_fast_base = 0;

static void NoteStore(u32 addr, u32 size)
{
	if (size == 0)
		return;
	const u32 first = (addr & 0x1fffffffu) >> 12;
	const u32 last = ((addr + size - 1) & 0x1fffffffu) >> 12;
	s_page_epoch[first]++;
	if (last != first && last < std::size(s_page_epoch))
		s_page_epoch[last]++;
}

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

		// Memory ops: commit cycles and the pre-incremented pc first, like execI(), so TLB misses,
		// hardware handlers and counter syncs observe the same state as upstream.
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

		// Upstream handler; InterpEnd also terminates the block (COP0, SYSCALL, BREAK, ERET).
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
	};

	enum : int
	{
		EXIT_TAKEN = 0,
		EXIT_FALL = 1,
		EXIT_OTHER = 2,
	};

	struct Op
	{
		Kind kind;
		u8 rs;
		u8 rt;
		u8 rd;
		u8 sa;
		u8 flags;
		u16 pad;
		u32 code;
		u32 pc;
		u32 cyc; // Raw cycles (x8 fixed point, before the dual-issue multiplier) committed at this op.
		u32 aux; // Branch target / next pc.
		s64 imm;
		void (*interp)();
	};

	struct Block
	{
		u32 start;
		u16 nwords; // Guest words covered, compared against memory on every entry.
		u16 nops;
		bool valid;
		bool idle; // Recompiler-style wait loop: the loop body cannot change state between iterations.
		bool fallback; // First instruction must be stepped by execI().
		u32 page_epoch;
		u32 bulk_epoch;
		Block* link[2]; // Last successor seen for the taken and fall-through exits.

		Op* ops() { return reinterpret_cast<Op*>(this + 1); }
		const Op* ops() const { return reinterpret_cast<const Op*>(this + 1); }
		const u32* raw() const { return reinterpret_cast<const u32*>(ops() + nops); }
		u32* raw() { return reinterpret_cast<u32*>(ops() + nops); }
	};
	static_assert(sizeof(Block) % alignof(Op) == 0);

	// Straight-line code used to split every 64 instructions and pay for a lookup
	// and a memory compare on each piece. The arena is already 16 MB.
	constexpr u32 MAX_BLOCK_INSNS = 256;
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
	R5900FastInterp::Stats s_probe{};

	Op s_scratch_ops[MAX_BLOCK_OPS];

	__fi u32 HashPC(u32 pc)
	{
		return ((pc >> 2) * 0x9E3779B1u) >> (32 - TABLE_BITS);
	}

	__fi bool IsUsable()
	{
		return EmuConfig.Cpu.Recompiler.EnableEEOpt && !CHECK_CACHE && !EmuConfig.Gamefixes.GoemonTlbHack;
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
		const u8* a = reinterpret_cast<const u8*>(b->raw());
		const u8* s = reinterpret_cast<const u8*>(src);
		u32 n = b->nwords * sizeof(u32);
		for (; n >= 8; a += 8, s += 8, n -= 8)
		{
			u64 x, y;
			std::memcpy(&x, a, 8);
			std::memcpy(&y, s, 8);
			if (x != y)
				return false;
		}
		if (n)
		{
			u32 x, y;
			std::memcpy(&x, a, 4);
			std::memcpy(&y, s, 4);
			return x == y;
		}
		return true;
	}

	/// Same test as recRecompile's s_nBlockFF: a self loop whose body only reloads state it does not modify.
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

	/// Decodes one instruction. Ops writing r0 without side effects become NOPs.
	Class Decode(u32 code, u32 pc, Op& op)
	{
		const R5900::OPCODE& opcode = R5900::GetInstruction(code);
		const u32 opc = code >> 26;
		const u8 rs = (code >> 21) & 0x1F;
		const u8 rt = (code >> 16) & 0x1F;
		const u8 rd = (code >> 11) & 0x1F;
		const u8 sa = (code >> 6) & 0x1F;
		const u32 funct = code & 0x3F;
		const s64 simm = static_cast<s16>(code & 0xFFFF);
		const s64 uimm = static_cast<s64>(code & 0xFFFF);

		op = {};
		op.rs = rs;
		op.rt = rt;
		op.rd = rd;
		op.sa = sa;
		op.code = code;
		op.pc = pc;
		op.interp = opcode.interpret;

		const auto alu_rt = [&](Kind kind, s64 imm = 0) {
			if (rt == 0)
				return Class::Nop;
			op.kind = kind;
			op.imm = imm;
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
			op.imm = simm;
			return Class::Flush;
		};
		const auto branch = [&](Kind kind, u32 target, u8 flags, u8 link) {
			op.kind = kind;
			op.aux = target;
			op.flags = flags;
			op.rd = link;
			return Class::Branch;
		};
		const auto interp = [&]() {
			op.kind = Kind::Interp;
			return (opcode.flags & IS_BRANCH) ? Class::Unsupported : Class::Flush;
		};
		const auto interp_end = [&]() {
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
							op.rs = rt == 0 ? rs : rt;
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
							op.rs = rt == 0 ? rs : rt;
							return alu_rd(Kind::MOVE);
						}
						return alu_rd(Kind::DADDU);
					case 0x2F: return alu_rd(Kind::DSUBU);
					case 0x38: return alu_rd(Kind::DSLL);
					case 0x3A: return alu_rd(Kind::DSRL);
					case 0x3B: return alu_rd(Kind::DSRA);
					case 0x3C: op.sa = sa + 32; return alu_rd(Kind::DSLL);
					case 0x3E: op.sa = sa + 32; return alu_rd(Kind::DSRL);
					case 0x3F: op.sa = sa + 32; return alu_rd(Kind::DSRA);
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
					return alu_rt(Kind::LI, static_cast<s64>(static_cast<s32>(static_cast<u32>(simm))));
				return alu_rt(Kind::ADDIU, simm);
			case 0x0A: return alu_rt(Kind::SLTI, simm);
			case 0x0B: return alu_rt(Kind::SLTIU, simm);
			case 0x0C: return alu_rt(Kind::ANDI, uimm);
			case 0x0D:
				if (rs == 0)
					return alu_rt(Kind::LI, uimm);
				return alu_rt(Kind::ORI, uimm);
			case 0x0E: return alu_rt(Kind::XORI, uimm);
			case 0x0F: return alu_rt(Kind::LI, static_cast<s64>(static_cast<s32>(code << 16)));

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
			case 0x37: return mem(Kind::LD);
			case 0x39: return mem(Kind::SWC1);
			case 0x3F: return mem(Kind::SD);

			default:
				return interp();
		}
	}

	/// Builds a block at `start`. Returns nullptr when the arena could not be allocated.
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

		const auto emit = [&](const Op& op) -> Op& {
			s_scratch_ops[nops] = op;
			return s_scratch_ops[nops++];
		};
		const auto emit_fallthrough = [&](u32 next_pc) {
			Op& op = emit(Op{});
			op.kind = Kind::Fallthrough;
			op.cyc = pending;
			op.aux = next_pc;
			pending = 0;
		};

		for (u32 i = 0; i < max_words && !terminated; i++)
		{
			const u32 pc = start + i * 4;
			const u32 code = src[i];
			Op op;
			const Class cls = Decode(code, pc, op);
			const u32 cycles = R5900::GetInstruction(code).cycles;

			switch (cls)
			{
				case Class::Nop:
					pending += cycles;
					nwords = i + 1;
					break;

				case Class::Alu:
					emit(op);
					pending += cycles;
					nwords = i + 1;
					break;

				case Class::Flush:
					op.cyc = pending + cycles;
					pending = 0;
					emit(op);
					nwords = i + 1;
					break;

				case Class::End:
					op.cyc = pending + cycles;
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

					op.cyc = pending + cycles;
					pending = 0;
					emit(op);

					const u32 ds_cycles = R5900::GetInstruction(src[i + 1]).cycles;
					if (ds_cls == Class::Nop || ds_cls == Class::Alu)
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
					end.aux = pc + 8;
					pending = 0;

					nwords = i + 2;
					terminated = true;

					if (op.kind != Kind::JUMPR && op.aux == start)
						idle = IsIdleLoop(src, nwords);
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
		b->fallback = fallback;
		b->page_epoch = s_page_epoch[(start & 0x1fffffffu) >> 12];
		b->bulk_epoch = s_bulk_epoch;
		b->link[0] = nullptr;
		b->link[1] = nullptr;
		std::memcpy(b->ops(), s_scratch_ops, nops * sizeof(Op));
		std::memcpy(b->raw(), src, nwords * sizeof(u32));
		return b;
	}

	__fi bool PrepareFastPage(u32 addr, u32 size)
	{
		const u32 off = addr & (VTLB_PAGE_SIZE - 1);
		if (off + size > VTLB_PAGE_SIZE)
			return false;
		const u32 page = addr >> VTLB_PAGE_BITS;
		if (page == s_fast_page) [[likely]]
			return true;
		const auto vmv = vtlbdata.vmap[page];
		if (vmv.isHandler(addr))
			return false;
		s_fast_page = page;
		s_fast_base = vmv.assumePtr(addr & ~static_cast<u32>(VTLB_PAGE_MASK));
		return true;
	}

	template <typename T>
	__fi T ReadMem(u32 addr)
	{
		if (PrepareFastPage(addr, sizeof(T))) [[likely]]
			return *reinterpret_cast<const T*>(s_fast_base + (addr & (VTLB_PAGE_SIZE - 1)));
		return vtlb_memRead<T>(addr);
	}

	template <typename T>
	__fi void WriteMem(u32 addr, T data)
	{
		if (PrepareFastPage(addr, sizeof(T))) [[likely]]
		{
			*reinterpret_cast<T*>(s_fast_base + (addr & (VTLB_PAGE_SIZE - 1))) = data;
			NoteStore(addr, sizeof(T));
			return;
		}
		vtlb_memWrite<T>(addr, data);
	}

	__fi r128 ReadMem128(u32 addr)
	{
		if (PrepareFastPage(addr, 16)) [[likely]]
			return r128_load(reinterpret_cast<const void*>(s_fast_base + (addr & (VTLB_PAGE_SIZE - 1))));
		return vtlb_memRead128(addr);
	}

	__fi void WriteMem128(u32 addr, const GPR_reg& value)
	{
		if (PrepareFastPage(addr, 16)) [[likely]]
		{
			std::memcpy(reinterpret_cast<void*>(s_fast_base + (addr & (VTLB_PAGE_SIZE - 1))), &value, sizeof(value));
			NoteStore(addr, sizeof(value));
			return;
		}
		vtlb_memWrite128(addr, r128_load(&value));
	}

	/// Runs the upstream handler with execI()'s register conventions. Returns false if pc was redirected.
	__fi bool RunInterp(const Op* op)
	{
		cpuRegs.code = op->code;
		cpuRegs.pc = op->pc + 4;
		op->interp();
		return cpuRegs.pc == op->pc + 4;
	}

	/// Upstream forces an event test after loads from the EE counters (ESPN games rely on it).
	__fi bool IsCounterAddr(u32 addr)
	{
		return (addr & 0xFFFFE000) == 0x10000000;
	}

	// The default speedhack (rate 0, percent 100) is one shift. The full function
	// is an out-of-line call on every block exit.
	__fi void CommitBlockCycles()
	{
		if (EmuConfig.Speedhacks.EECycleRate == 0 && EmuConfig.Speedhacks.EECyclePercent >= 100) [[likely]]
		{
			const u32 scale = cpuBlockCycles >> 3;
			cpuRegs.cycle += scale < 1 ? 1u : scale;
			cpuBlockCycles &= 7u;
			return;
		}
		intUpdateCPUCycles();
	}

	__fi bool CounterSync(const Op* op)
	{
		CommitBlockCycles();
		intEventTest();
		return cpuRegs.pc == op->pc + 4;
	}

	int ExecuteBlock(const Block* b)
	{
		GPR_reg* const gpr = cpuRegs.GPR.r;
		const u32 mult = 2 - ((cpuRegs.CP0.n.Config >> 18) & 0x1);
		u32 target = 0;
		bool taken = false;
		int exit_kind = EXIT_OTHER;

#define FLUSH_CYCLES() cpuBlockCycles += op->cyc * mult
#define INTERP_OR_EXIT() \
	do \
	{ \
		if (!RunInterp(op)) \
			goto exit_other; \
	} while (0)

		for (const Op* op = b->ops();; ++op)
		{
			switch (op->kind)
			{
				case Kind::LI: gpr[op->rt].SD[0] = op->imm; continue;
				case Kind::MOVE: gpr[op->rd].UD[0] = gpr[op->rs].UD[0]; continue;
				case Kind::ADDIU: gpr[op->rt].SD[0] = static_cast<s32>(gpr[op->rs].UL[0] + static_cast<u32>(op->imm)); continue;
				case Kind::DADDIU: gpr[op->rt].UD[0] = gpr[op->rs].UD[0] + static_cast<u64>(op->imm); continue;
				case Kind::SLTI: gpr[op->rt].UD[0] = (gpr[op->rs].SD[0] < op->imm) ? 1 : 0; continue;
				case Kind::SLTIU: gpr[op->rt].UD[0] = (gpr[op->rs].UD[0] < static_cast<u64>(op->imm)) ? 1 : 0; continue;
				case Kind::ANDI: gpr[op->rt].UD[0] = gpr[op->rs].UD[0] & static_cast<u64>(op->imm); continue;
				case Kind::ORI: gpr[op->rt].UD[0] = gpr[op->rs].UD[0] | static_cast<u64>(op->imm); continue;
				case Kind::XORI: gpr[op->rt].UD[0] = gpr[op->rs].UD[0] ^ static_cast<u64>(op->imm); continue;
				case Kind::ADDU: gpr[op->rd].SD[0] = static_cast<s32>(gpr[op->rs].UL[0] + gpr[op->rt].UL[0]); continue;
				case Kind::SUBU: gpr[op->rd].SD[0] = static_cast<s32>(gpr[op->rs].UL[0] - gpr[op->rt].UL[0]); continue;
				case Kind::DADDU: gpr[op->rd].UD[0] = gpr[op->rs].UD[0] + gpr[op->rt].UD[0]; continue;
				case Kind::DSUBU: gpr[op->rd].UD[0] = gpr[op->rs].UD[0] - gpr[op->rt].UD[0]; continue;
				case Kind::AND: gpr[op->rd].UD[0] = gpr[op->rs].UD[0] & gpr[op->rt].UD[0]; continue;
				case Kind::OR: gpr[op->rd].UD[0] = gpr[op->rs].UD[0] | gpr[op->rt].UD[0]; continue;
				case Kind::XOR: gpr[op->rd].UD[0] = gpr[op->rs].UD[0] ^ gpr[op->rt].UD[0]; continue;
				case Kind::NOR: gpr[op->rd].UD[0] = ~(gpr[op->rs].UD[0] | gpr[op->rt].UD[0]); continue;
				case Kind::SLT: gpr[op->rd].UD[0] = (gpr[op->rs].SD[0] < gpr[op->rt].SD[0]) ? 1 : 0; continue;
				case Kind::SLTU: gpr[op->rd].UD[0] = (gpr[op->rs].UD[0] < gpr[op->rt].UD[0]) ? 1 : 0; continue;
				case Kind::SLL: gpr[op->rd].SD[0] = static_cast<s32>(gpr[op->rt].UL[0] << op->sa); continue;
				case Kind::SRL: gpr[op->rd].SD[0] = static_cast<s32>(gpr[op->rt].UL[0] >> op->sa); continue;
				case Kind::SRA: gpr[op->rd].SD[0] = static_cast<s32>(gpr[op->rt].SL[0] >> op->sa); continue;
				case Kind::SLLV: gpr[op->rd].SD[0] = static_cast<s32>(gpr[op->rt].UL[0] << (gpr[op->rs].UL[0] & 0x1F)); continue;
				case Kind::SRLV: gpr[op->rd].SD[0] = static_cast<s32>(gpr[op->rt].UL[0] >> (gpr[op->rs].UL[0] & 0x1F)); continue;
				case Kind::SRAV: gpr[op->rd].SD[0] = static_cast<s32>(gpr[op->rt].SL[0] >> (gpr[op->rs].UL[0] & 0x1F)); continue;
				case Kind::DSLL: gpr[op->rd].UD[0] = gpr[op->rt].UD[0] << op->sa; continue;
				case Kind::DSRL: gpr[op->rd].UD[0] = gpr[op->rt].UD[0] >> op->sa; continue;
				case Kind::DSRA: gpr[op->rd].SD[0] = gpr[op->rt].SD[0] >> op->sa; continue;
				case Kind::DSLLV: gpr[op->rd].UD[0] = gpr[op->rt].UD[0] << (gpr[op->rs].UL[0] & 0x3F); continue;
				case Kind::DSRLV: gpr[op->rd].UD[0] = gpr[op->rt].UD[0] >> (gpr[op->rs].UL[0] & 0x3F); continue;
				case Kind::DSRAV: gpr[op->rd].SD[0] = gpr[op->rt].SD[0] >> (gpr[op->rs].UL[0] & 0x3F); continue;
				case Kind::MOVZ:
					if (gpr[op->rt].UD[0] == 0)
						gpr[op->rd].UD[0] = gpr[op->rs].UD[0];
					continue;
				case Kind::MOVN:
					if (gpr[op->rt].UD[0] != 0)
						gpr[op->rd].UD[0] = gpr[op->rs].UD[0];
					continue;
				case Kind::MFHI: gpr[op->rd].UD[0] = cpuRegs.HI.UD[0]; continue;
				case Kind::MFLO: gpr[op->rd].UD[0] = cpuRegs.LO.UD[0]; continue;
				case Kind::MTHI: cpuRegs.HI.UD[0] = gpr[op->rs].UD[0]; continue;
				case Kind::MTLO: cpuRegs.LO.UD[0] = gpr[op->rs].UD[0]; continue;
				case Kind::MFC1: gpr[op->rt].SD[0] = fpuRegs.fpr[op->rd].SL; continue;
				case Kind::MTC1: fpuRegs.fpr[op->rd].UL = gpr[op->rt].UL[0]; continue;

				case Kind::LB:
				{
					FLUSH_CYCLES();
					const u32 addr = gpr[op->rs].UL[0] + static_cast<u32>(op->imm);
					cpuRegs.pc = op->pc + 4;
					const s8 v = static_cast<s8>(ReadMem<u8>(addr));
					if (op->rt)
					{
						gpr[op->rt].SD[0] = v;
						if (IsCounterAddr(addr) && !CounterSync(op))
							goto exit_other;
					}
					continue;
				}
				case Kind::LBU:
				{
					FLUSH_CYCLES();
					const u32 addr = gpr[op->rs].UL[0] + static_cast<u32>(op->imm);
					cpuRegs.pc = op->pc + 4;
					const u8 v = ReadMem<u8>(addr);
					if (op->rt)
					{
						gpr[op->rt].UD[0] = v;
						if (IsCounterAddr(addr) && !CounterSync(op))
							goto exit_other;
					}
					continue;
				}
				case Kind::LH:
				{
					FLUSH_CYCLES();
					const u32 addr = gpr[op->rs].UL[0] + static_cast<u32>(op->imm);
					if (addr & 1) [[unlikely]]
					{
						INTERP_OR_EXIT();
						continue;
					}
					cpuRegs.pc = op->pc + 4;
					const s16 v = static_cast<s16>(ReadMem<u16>(addr));
					if (op->rt)
					{
						gpr[op->rt].SD[0] = v;
						if (IsCounterAddr(addr) && !CounterSync(op))
							goto exit_other;
					}
					continue;
				}
				case Kind::LHU:
				{
					FLUSH_CYCLES();
					const u32 addr = gpr[op->rs].UL[0] + static_cast<u32>(op->imm);
					if (addr & 1) [[unlikely]]
					{
						INTERP_OR_EXIT();
						continue;
					}
					cpuRegs.pc = op->pc + 4;
					const u16 v = ReadMem<u16>(addr);
					if (op->rt)
					{
						gpr[op->rt].UD[0] = v;
						if (IsCounterAddr(addr) && !CounterSync(op))
							goto exit_other;
					}
					continue;
				}
				case Kind::LW:
				{
					FLUSH_CYCLES();
					const u32 addr = gpr[op->rs].UL[0] + static_cast<u32>(op->imm);
					if (addr & 3) [[unlikely]]
					{
						INTERP_OR_EXIT();
						continue;
					}
					cpuRegs.pc = op->pc + 4;
					const u32 v = ReadMem<u32>(addr);
					if (op->rt)
					{
						gpr[op->rt].SD[0] = static_cast<s32>(v);
						if (IsCounterAddr(addr) && !CounterSync(op))
							goto exit_other;
					}
					continue;
				}
				case Kind::LWU:
				{
					FLUSH_CYCLES();
					const u32 addr = gpr[op->rs].UL[0] + static_cast<u32>(op->imm);
					if (addr & 3) [[unlikely]]
					{
						INTERP_OR_EXIT();
						continue;
					}
					cpuRegs.pc = op->pc + 4;
					const u32 v = ReadMem<u32>(addr);
					if (op->rt)
						gpr[op->rt].UD[0] = v;
					continue;
				}
				case Kind::LD:
				{
					FLUSH_CYCLES();
					const u32 addr = gpr[op->rs].UL[0] + static_cast<u32>(op->imm);
					if (addr & 7) [[unlikely]]
					{
						INTERP_OR_EXIT();
						continue;
					}
					if (op->rt)
					{
						cpuRegs.pc = op->pc + 4;
						gpr[op->rt].UD[0] = ReadMem<u64>(addr);
					}
					continue;
				}
				case Kind::LQ:
				{
					FLUSH_CYCLES();
					const u32 addr = (gpr[op->rs].UL[0] + static_cast<u32>(op->imm)) & ~0xFu;
					cpuRegs.pc = op->pc + 4;
					const r128 v = ReadMem128(addr);
					if (op->rt)
						r128_store(&gpr[op->rt], v);
					continue;
				}
				case Kind::SB:
				{
					FLUSH_CYCLES();
					const u32 addr = gpr[op->rs].UL[0] + static_cast<u32>(op->imm);
					cpuRegs.pc = op->pc + 4;
					WriteMem<u8>(addr, gpr[op->rt].UC[0]);
					continue;
				}
				case Kind::SH:
				{
					FLUSH_CYCLES();
					const u32 addr = gpr[op->rs].UL[0] + static_cast<u32>(op->imm);
					if (addr & 1) [[unlikely]]
					{
						INTERP_OR_EXIT();
						continue;
					}
					cpuRegs.pc = op->pc + 4;
					WriteMem<u16>(addr, gpr[op->rt].US[0]);
					continue;
				}
				case Kind::SW:
				{
					FLUSH_CYCLES();
					const u32 addr = gpr[op->rs].UL[0] + static_cast<u32>(op->imm);
					if (addr & 3) [[unlikely]]
					{
						INTERP_OR_EXIT();
						continue;
					}
					cpuRegs.pc = op->pc + 4;
					WriteMem<u32>(addr, gpr[op->rt].UL[0]);
					continue;
				}
				case Kind::SD:
				{
					FLUSH_CYCLES();
					const u32 addr = gpr[op->rs].UL[0] + static_cast<u32>(op->imm);
					if (addr & 7) [[unlikely]]
					{
						INTERP_OR_EXIT();
						continue;
					}
					cpuRegs.pc = op->pc + 4;
					WriteMem<u64>(addr, gpr[op->rt].UD[0]);
					continue;
				}
				case Kind::SQ:
				{
					FLUSH_CYCLES();
					const u32 addr = (gpr[op->rs].UL[0] + static_cast<u32>(op->imm)) & ~0xFu;
					cpuRegs.pc = op->pc + 4;
					WriteMem128(addr, gpr[op->rt]);
					continue;
				}
				case Kind::LWC1:
				{
					FLUSH_CYCLES();
					const u32 addr = gpr[op->rs].UL[0] + static_cast<u32>(op->imm);
					if (addr & 3) [[unlikely]]
					{
						INTERP_OR_EXIT();
						continue;
					}
					cpuRegs.pc = op->pc + 4;
					fpuRegs.fpr[op->rt].UL = ReadMem<u32>(addr);
					continue;
				}
				case Kind::SWC1:
				{
					FLUSH_CYCLES();
					const u32 addr = gpr[op->rs].UL[0] + static_cast<u32>(op->imm);
					if (addr & 3) [[unlikely]]
					{
						INTERP_OR_EXIT();
						continue;
					}
					cpuRegs.pc = op->pc + 4;
					WriteMem<u32>(addr, fpuRegs.fpr[op->rt].UL);
					continue;
				}

				case Kind::Interp:
					FLUSH_CYCLES();
					INTERP_OR_EXIT();
					continue;

				case Kind::InterpEnd:
					FLUSH_CYCLES();
					exit_kind = RunInterp(op) ? EXIT_FALL : EXIT_OTHER;
					goto exit_block;

				// Conditions read registers before the delay slot executes, as on hardware.
				case Kind::BEQ: taken = gpr[op->rs].SD[0] == gpr[op->rt].SD[0]; target = op->aux; goto branch;
				case Kind::BNE: taken = gpr[op->rs].SD[0] != gpr[op->rt].SD[0]; target = op->aux; goto branch;
				case Kind::BLEZ: taken = gpr[op->rs].SD[0] <= 0; target = op->aux; goto branch;
				case Kind::BGTZ: taken = gpr[op->rs].SD[0] > 0; target = op->aux; goto branch;
				case Kind::BLTZ: taken = gpr[op->rs].SD[0] < 0; target = op->aux; goto branch;
				case Kind::BGEZ: taken = gpr[op->rs].SD[0] >= 0; target = op->aux; goto branch;
				case Kind::BC1F: taken = (fpuRegs.fcr31 & 0x00800000) == 0; target = op->aux; goto branch;
				case Kind::BC1T: taken = (fpuRegs.fcr31 & 0x00800000) != 0; target = op->aux; goto branch;
				case Kind::JUMP: taken = true; target = op->aux; goto branch;
				case Kind::JUMPR: taken = true; target = gpr[op->rs].UL[0]; goto branch;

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
						cpuRegs.pc = op->aux;
						exit_kind = EXIT_FALL;
					}
					goto exit_block;

				case Kind::Fallthrough:
					FLUSH_CYCLES();
					cpuRegs.pc = op->aux;
					exit_kind = EXIT_FALL;
					goto exit_block;
			}

		branch:
			FLUSH_CYCLES();
			if (op->flags & FLAG_LINK)
				gpr[op->rd].UD[0] = op->pc + 8;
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

		CommitBlockCycles();

		if (exit_kind == EXIT_TAKEN && b->idle && target == b->start && EmuConfig.Speedhacks.WaitLoop)
		{
			// Nothing changes between iterations, so skip straight to the next scheduled event.
			if (static_cast<s64>(cpuRegs.nextEventCycle - cpuRegs.cycle) > 0)
				cpuRegs.cycle = cpuRegs.nextEventCycle;
			intEventTest();
		}
		else if (static_cast<s64>(cpuRegs.cycle - cpuRegs.nextEventCycle) >= 0)
		{
			intEventTest();
		}

		return exit_kind;
	}
} // namespace

void R5900FastInterp::Run()
{
	if (!IsUsable() || !AllocateCache())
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
			if (!IsUsable())
				return;
		}

		const u32 pc = cpuRegs.pc;
		if (pc & 3)
			return;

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

		const u32 page = (b->start & 0x1fffffffu) >> 12;
		if (s_page_epoch[page] != b->page_epoch || s_bulk_epoch != b->bulk_epoch)
		{
			if (!BlockMatches(b, src)) [[unlikely]]
			{
				// Self-modifying code: drop the stale block and decode again from memory.
				b->valid = false;
				b = BuildBlock(pc, src);
				s_table[HashPC(pc)] = b;
			}
			else
			{
				b->page_epoch = s_page_epoch[page];
				b->bulk_epoch = s_bulk_epoch;
			}
		}

		if (b->fallback)
			return;

		prev = b;
		prev_epoch = s_epoch;
		prev_exit = ExecuteBlock(b);
	}
}

R5900FastInterp::Stats R5900FastInterp::ConsumeStats()
{
	const Stats stats = s_probe;
	s_probe = {};
	return stats;
}

void R5900FastInterp::Reset()
{
	s_reset_pending = true;
}

void R5900FastInterp::NotifyGuestStore(u32 addr, u32 size)
{
	NoteStore(addr, size);
}

void R5900FastInterp::NotifyGuestBulk()
{
	s_bulk_epoch++;
}

void R5900FastInterp::DropFastPage()
{
	s_fast_page = ~0u;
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
