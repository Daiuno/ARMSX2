// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// Threaded VU1 runtime handlers; textually included inside VUThreaded.cpp's anonymous namespace.

#pragma once

	//------------------------------------------------------------------
	// Runtime helpers
	//------------------------------------------------------------------

	struct LaneTables
	{
		u32 mask[16][4]; // VU xyzw mask (bit 3 = x) to per-lane select masks
		u32 macS[16][4]; // Sign bit weights of the MAC flag (x = 0x80 ... w = 0x10)
		u32 macZ[16][4]; // Zero bit weights of the MAC flag (x = 0x08 ... w = 0x01)
	};

	constexpr LaneTables makeLaneTables()
	{
		LaneTables t{};
		for (int m = 0; m < 16; m++)
		{
			for (int l = 0; l < 4; l++)
			{
				const bool on = (m & (8 >> l)) != 0;
				t.mask[m][l] = on ? 0xffffffffu : 0u;
				t.macS[m][l] = on ? (0x80u >> l) : 0u;
				t.macZ[m][l] = on ? (0x08u >> l) : 0u;
			}
		}
		return t;
	}

	alignas(16) constexpr LaneTables kLane = makeLaneTables();
	alignas(16) constexpr u32 kClipPlus[4] = {0x01, 0x04, 0x10, 0};
	alignas(16) constexpr u32 kClipMinus[4] = {0x02, 0x08, 0x20, 0};

	constexpr float fbits(u32 v) { return std::bit_cast<float>(v); }
	constexpr float kFltMax = fbits(0x7f7fffff);
	constexpr float kPi4 = fbits(0x3f490fdb);
	constexpr float kT1 = fbits(0x3f7ffff5);
	constexpr float kT2 = fbits(0xbeaaa61c);
	constexpr float kT3 = fbits(0x3e4c40a6);
	constexpr float kT4 = fbits(0xbe0e6c63);
	constexpr float kT5 = fbits(0x3dc577df);
	constexpr float kT6 = fbits(0xbd6501c4);
	constexpr float kT7 = fbits(0x3cb31652);
	constexpr float kT8 = fbits(0xbb84d7e7);
	constexpr float kS2 = fbits(0xbe2aaaa4);
	constexpr float kS3 = fbits(0x3c08873e);
	constexpr float kS4 = fbits(0xb94fb21f);
	constexpr float kS5 = fbits(0x362e9c14);
	constexpr float kE1 = fbits(0x3e7fffa8);
	constexpr float kE2 = fbits(0x3d0007f4);
	constexpr float kE3 = fbits(0x3b29d3ff);
	constexpr float kE4 = fbits(0x3933e553);
	constexpr float kE5 = fbits(0x36b63510);
	constexpr float kE6 = fbits(0x353961ac);
	constexpr float kScale[4] = {1.0f, 16.0f, 4096.0f, 32768.0f};
	constexpr float kInvScale[4] = {1.0f, 0.0625f, 0.000244140625f, 0.000030517578125f};

	__fi float asf(u32 v) { return std::bit_cast<float>(v); }
	__fi u32 asu(float v) { return std::bit_cast<u32>(v); }

	// R is &VU1: VF[i] is at i*16, VI[i] at (32+i)*16, ACC at 64*16.
	__fi float32x4_t LDF(const u8* R, u32 i) { return vld1q_f32(reinterpret_cast<const float*>(R + i * 16)); }
	__fi uint32x4_t LDU(const u8* R, u32 i) { return vld1q_u32(reinterpret_cast<const u32*>(R + i * 16)); }
	__fi void STF(u8* R, u32 i, float32x4_t v) { vst1q_f32(reinterpret_cast<float*>(R + i * 16), v); }
	__fi void STM(u8* R, u32 i, float32x4_t v, u32 m)
	{
		float* ptr = reinterpret_cast<float*>(R + i * 16);
		vst1q_f32(ptr, vbslq_f32(vld1q_u32(kLane.mask[m]), v, vld1q_f32(ptr)));
	}
	template <bool FULL>
	__fi void STV(u8* R, u32 i, float32x4_t v, u32 m)
	{
		if constexpr (FULL)
			STF(R, i, v);
		else
			STM(R, i, v, m);
	}
	__fi float LDS(const u8* R, u32 reg, u32 lane) { return *reinterpret_cast<const float*>(R + reg * 16 + lane * 4); }
	__fi u32 VIR(const u8* R, u32 i) { return *reinterpret_cast<const u16*>(R + (32 + i) * 16); }
	__fi void VIW(u8* R, u32 i, u32 v) { *reinterpret_cast<u16*>(R + (32 + i) * 16) = static_cast<u16>(v); }
	__fi u32& VIU(u8* R, u32 i) { return *reinterpret_cast<u32*>(R + (32 + i) * 16); }

	// MINPS(max) + MAXPS(min): exact compare/select so NaN-like bit patterns become +FLT_MAX like SSE.
	// The empty asm keeps LLVM from folding this into FMINNM/FMAXNM, which turn signaling NaNs into -FLT_MAX.
	__fi float32x4_t clampMM(float32x4_t v)
	{
		const float32x4_t mx = vreinterpretq_f32_u32(vdupq_n_u32(0x7f7fffff));
		const float32x4_t mn = vreinterpretq_f32_u32(vdupq_n_u32(0xff7fffff));
		uint32x4_t lt = vcltq_f32(v, mx);
		__asm__("" : "+w"(lt));
		v = vbslq_f32(lt, v, mx);
		uint32x4_t gt = vcgtq_f32(v, mn);
		__asm__("" : "+w"(gt));
		return vbslq_f32(gt, v, mn);
	}

	// PMINSD(0x7f7fffff) + PMINUD(0xff7fffff): keeps the sign of out-of-range values.
	__fi float32x4_t clampSign(float32x4_t v)
	{
		const int32x4_t i = vminq_s32(vreinterpretq_s32_f32(v), vdupq_n_s32(0x7f7fffff));
		return vreinterpretq_f32_u32(vminq_u32(vreinterpretq_u32_s32(i), vdupq_n_u32(0xff7fffff)));
	}

	__fi float sClampMM(float v)
	{
		return vgetq_lane_f32(clampMM(vdupq_n_f32(v)), 0);
	}

	__fi float sClampSign(float v)
	{
		const s32 i = std::min(std::bit_cast<s32>(v), static_cast<s32>(0x7f7fffff));
		return asf(std::min(static_cast<u32>(i), 0xff7fffffu));
	}

	// Scalar SSE_xxSS with extra-overflow clamping; eb bit0 = enabled, bit1 = sign mode.
	__fi float eOpS(float v, u32 eb)
	{
		if (!(eb & 1))
			return v;
		return (eb & 2) ? sClampSign(v) : sClampMM(v);
	}
	__fi float eResS(float v, u32 eb) { return ((eb & 3) == 1) ? sClampMM(v) : v; }
	__fi float sAdd(float a, float b, u32 eb) { return eResS(eOpS(a, eb) + eOpS(b, eb), eb); }
	__fi float sSub(float a, float b, u32 eb) { return eResS(eOpS(a, eb) - eOpS(b, eb), eb); }
	__fi float sMul(float a, float b, u32 eb) { return eResS(eOpS(a, eb) * eOpS(b, eb), eb); }
	__fi float sDiv(float a, float b, u32 eb) { return eResS(eOpS(a, eb) / eOpS(b, eb), eb); }

	__fi float fsqrt(float v) { return vget_lane_f32(vsqrt_f32(vdup_n_f32(v)), 0); }
	__fi float fabsBits(float v) { return asf(asu(v) & 0x7fffffff); }

	// DPPS 0x71 rounding order: (x*x + y*y) + z*z
	__fi float sumXYZ(const float* v)
	{
		const float xx = v[0] * v[0];
		const float yy = v[1] * v[1];
		const float zz = v[2] * v[2];
		return (xx + yy) + zz;
	}

	__fi u32 normStatus(u32 s)
	{
		u32 r = 0;
		if (s & 0x0f00) r |= 0x0001; // Z
		if (s & 0xf000) r |= 0x0002; // S
		if (s & 0x000f) r |= 0x0040; // ZS
		if (s & 0x00f0) r |= 0x0080; // SS
		return r | ((s & 0xffff0000) >> 14);
	}

	template <int T>
	__fi bool brCond(u32 v)
	{
		const s16 s = static_cast<s16>(v);
		if constexpr (T == 3)
			return s == 0;
		else if constexpr (T == 4)
			return s >= 0;
		else if constexpr (T == 5)
			return s > 0;
		else if constexpr (T == 6)
			return s <= 0;
		else if constexpr (T == 7)
			return s < 0;
		else
			return s != 0;
	}

	void xgkickDirect(u32 addr)
	{
		addr = (addr & 0x3ff) * 16;
		const u32 diff = 0x4000 - addr;
		// REC_VU1 is false on this build, so GetGSPacketSize ORs the EOP flag into bit 31.
		// The interpreter masks it off (VUops.cpp); copying the raw value overflows the GS buffer.
		u32 size = gifUnit.GetGSPacketSize(GIF_PATH_1, vuRegs[1].Mem, addr, ~0u, true) & 0xffff;
		if (size == 0)
			return;

		if (size > diff)
		{
			gifUnit.gifPath[GIF_PATH_1].CopyGSPacketData(&vuRegs[1].Mem[addr], diff, true);
			gifUnit.TransferGSPacketData(GIF_TRANS_XGKICK, &vuRegs[1].Mem[0], size - diff, true);
		}
		else
		{
			gifUnit.TransferGSPacketData(GIF_TRANS_XGKICK, &vuRegs[1].Mem[addr], size, true);
		}
	}

#define OPH(name) void name(const Op* op, u8* R, Ctx* C)
#define NEXT() [[clang::musttail]] return op[1].fn(op + 1, R, C)
#define GOTO(dst) \
	do \
	{ \
		const Op* const target_op = (dst); \
		[[clang::musttail]] return target_op->fn(target_op, R, C); \
	} while (0)

	//------------------------------------------------------------------
	// Upper handlers
	//------------------------------------------------------------------

	enum FmacKind
	{
		K_ADD,
		K_SUB,
		K_MUL,
		K_MAX,
		K_MIN,
		K_MADD,  // Fs*Ft + ACC
		K_MADDA, // ACC + Fs*Ft
		K_MSUB,  // ACC - Fs*Ft
	};
	enum FmacSrc
	{
		S_REG,
		S_BC,
		S_I,
		S_Q,
	};
	enum FmacStore
	{
		ST_FULL,
		ST_MASK,
		ST_RES,
	};
	enum FmacClamp
	{
		CL_NONE,
		CL_FS,   // min/max clamp on Fs
		CL_FSFT, // min/max clamp on Fs and Ft
		CL_GEN,  // per-op bits in Op::h
	};
	enum : u8
	{
		CG_FS_MM = 0x01,
		CG_FS_SG = 0x02,
		CG_FT_MM = 0x04,
		CG_FT_SG = 0x08,
		CG_E = 0x10,      // Extra overflow mode: clamp operands/results of every SSE op
		CG_ESIGN = 0x20,  // ... with the sign-preserving clamp
		CG_E_NOFT = 0x40, // Ft side is never clamped (VF0 or I register)
		CG_E_NOFS = 0x80, // Fs register came from VF0, so neither it nor its result is clamped
	};

	__fi int32x4_t mmKey(float32x4_t v)
	{
		const int32x4_t i = vreinterpretq_s32_f32(v);
		return veorq_s32(i, vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32(vshrq_n_s32(i, 31)), 1)));
	}

	template <int K>
	__fi float32x4_t fmacCore(float32x4_t fs, float32x4_t ft, const u8* R)
	{
		if constexpr (K == K_ADD)
			return vaddq_f32(fs, ft);
		else if constexpr (K == K_SUB)
			return vsubq_f32(fs, ft);
		else if constexpr (K == K_MUL)
			return vmulq_f32(fs, ft);
		else if constexpr (K == K_MAX)
			return vbslq_f32(vcgtq_s32(mmKey(fs), mmKey(ft)), fs, ft);
		else if constexpr (K == K_MIN)
			return vbslq_f32(vcgtq_s32(mmKey(ft), mmKey(fs)), fs, ft);
		else if constexpr (K == K_MADD)
			return vaddq_f32(vmulq_f32(fs, ft), LDF(R, 64));
		else if constexpr (K == K_MADDA)
			return vaddq_f32(LDF(R, 64), vmulq_f32(fs, ft));
		else
			return vsubq_f32(LDF(R, 64), vmulq_f32(fs, ft));
	}

	__fi float32x4_t eClampOp(float32x4_t v, u32 h) { return (h & CG_ESIGN) ? clampSign(v) : clampMM(v); }
	__fi float32x4_t eClampRes(float32x4_t v, u32 h) { return (h & CG_ESIGN) ? v : clampMM(v); }

	template <int K>
	__fi float32x4_t fmacGeneric(float32x4_t fs, float32x4_t ft, const u8* R, u32 h)
	{
		if (h & CG_FS_MM)
			fs = clampMM(fs);
		else if (h & CG_FS_SG)
			fs = clampSign(fs);
		if (h & CG_FT_MM)
			ft = clampMM(ft);
		else if (h & CG_FT_SG)
			ft = clampSign(ft);
		if constexpr (K == K_MAX || K == K_MIN)
			return fmacCore<K>(fs, ft, R);
		if (!(h & CG_E))
			return fmacCore<K>(fs, ft, R);

		const bool nfs = (h & CG_E_NOFS) != 0;
		const bool nft = (h & CG_E_NOFT) != 0;
		const float32x4_t a = nfs ? fs : eClampOp(fs, h);
		const float32x4_t b = nft ? ft : eClampOp(ft, h);
		if constexpr (K == K_ADD)
		{
			const float32x4_t r = vaddq_f32(a, b);
			return nfs ? r : eClampRes(r, h);
		}
		else if constexpr (K == K_SUB)
		{
			const float32x4_t r = vsubq_f32(a, b);
			return nfs ? r : eClampRes(r, h);
		}
		else if constexpr (K == K_MUL)
		{
			const float32x4_t r = vmulq_f32(a, b);
			return nfs ? r : eClampRes(r, h);
		}
		else
		{
			float32x4_t prod = vmulq_f32(a, b);
			if (!nfs)
				prod = eClampRes(prod, h);
			const float32x4_t p = nfs ? prod : eClampOp(prod, h);
			const float32x4_t acc = eClampOp(LDF(R, 64), h);
			if constexpr (K == K_MADD)
			{
				const float32x4_t r = vaddq_f32(p, acc);
				return nfs ? r : eClampRes(r, h);
			}
			else if constexpr (K == K_MADDA)
				return eClampRes(vaddq_f32(acc, p), h);
			else
				return eClampRes(vsubq_f32(acc, p), h);
		}
	}

	template <int SRC>
	__fi float32x4_t loadFt(const Op* op, const u8* R, const Ctx* C)
	{
		if constexpr (SRC == S_REG)
			return LDF(R, op->c);
		else if constexpr (SRC == S_BC)
			return vld1q_dup_f32(reinterpret_cast<const float*>(R + op->c * 16 + op->e * 4));
		else if constexpr (SRC == S_I)
			return vld1q_dup_f32(reinterpret_cast<const float*>(R + (32 + REG_I) * 16));
		else
			return vld1q_dup_f32(&C->pq[op->c]);
	}

	template <int ST>
	__fi void storeRes(const Op* op, u8* R, Ctx* C, float32x4_t r)
	{
		if constexpr (ST == ST_FULL)
			STF(R, op->a, r);
		else if constexpr (ST == ST_MASK)
			STM(R, op->a, r, op->d);
		else
			vst1q_f32(C->res, r);
	}

	template <bool S, bool M>
	__fi void updateFlags(Ctx* C, float32x4_t r, u32 m, u32 c, u32 mode)
	{
		const uint32x4_t neg = vcltzq_s32(vreinterpretq_s32_f32(r));
		const uint32x4_t zero = vceqzq_f32(r);
		u32 mac = vaddvq_u32(vorrq_u32(vandq_u32(neg, vld1q_u32(kLane.macS[m])), vandq_u32(zero, vld1q_u32(kLane.macZ[m]))));
		if constexpr (S)
		{
			u32 s = C->sflag[(c >> 2) & 3];
			s &= (mode & 1) ? 0xfffc00ffu : ~0u; // Clear O,U,S,Z flags
			if (mode & 2) [[unlikely]]
			{
				const uint32x4_t ovf = vmvnq_u32(vcaltq_f32(r, vdupq_n_f32(kFltMax)));
				const u32 bits = vaddvq_u32(vandq_u32(ovf, vld1q_u32(kLane.macZ[m])));
				if (bits)
				{
					s |= 0x820000;
					if constexpr (M)
						mac |= bits << 12;
				}
			}
			if constexpr (M)
				C->mflag[(c >> 4) & 3] = mac;
			const u32 lo = mac & 0xff;
			s |= lo;
			if (mode & 1)
				s |= lo << 8;
			C->sflag[c & 3] = s;
		}
		else
		{
			C->mflag[(c >> 4) & 3] = mac;
		}
	}

	template <int K, int SRC, int ST, int CL, bool FLAGS>
	__fi void doFmac(const Op* op, u8* R, Ctx* C)
	{
		float32x4_t fs = LDF(R, op->b);
		float32x4_t ft = loadFt<SRC>(op, R, C);
		float32x4_t r;
		if constexpr (CL == CL_GEN)
		{
			r = fmacGeneric<K>(fs, ft, R, op->h);
		}
		else
		{
			if constexpr (CL == CL_FS || CL == CL_FSFT)
				fs = clampMM(fs);
			if constexpr (CL == CL_FSFT)
				ft = clampMM(ft);
			r = fmacCore<K>(fs, ft, R);
		}
		storeRes<ST>(op, R, C, r);
		// Disabled lanes never contribute to MAC or status, even for a masked store.
		if constexpr (FLAGS)
			updateFlags<true, true>(C, r, op->d, op->f, op->g);
	}

	// SUB with Fs == Ft: forced +0
	template <int ST>
	OPH(H_Zero)
	{
		storeRes<ST>(op, R, C, vdupq_n_f32(0.0f));
		NEXT();
	}

	// VuAddSubHack ADDi on a single lane (Tri-Ace)
	template <int ST>
	OPH(H_TriAce)
	{
		u32 to = *reinterpret_cast<const u32*>(R + op->b * 16 + op->e * 4);
		u32 from = VIU(R, REG_I);
		const s32 diff = static_cast<s32>((from >> 23) & 0xff) - static_cast<s32>((to >> 23) & 0xff);
		if (diff <= -25)
			from &= 0x80000000;
		else if (diff >= 25)
			to &= 0x80000000;
		storeRes<ST>(op, R, C, vdupq_n_f32(asf(to) + asf(from)));
		NEXT();
	}

	/// mVUupdateFlags: a = source (0xff = VF0 result), b = mask, c = sWrite | sLast << 2 | mWrite << 4,
	/// d = nonSticky | overflowHack << 1.
	template <bool S, bool M>
	OPH(H_Flags)
	{
		const float32x4_t r = (op->a == 0xff) ? vld1q_f32(C->res) : LDF(R, op->a);
		updateFlags<S, M>(C, r, op->b, op->c, op->d);
		NEXT();
	}

	template <bool FULL>
	OPH(H_Abs)
	{
		STV<FULL>(R, op->a, vreinterpretq_f32_u32(vandq_u32(LDU(R, op->b), vdupq_n_u32(0x7fffffff))), op->d);
		NEXT();
	}

	template <int SC, bool FULL>
	__fi void doFtoi(const Op* op, u8* R, Ctx* C)
	{
		float32x4_t f = LDF(R, op->b);
		if constexpr (SC != 0)
			f = vmulq_f32(f, vdupq_n_f32(kScale[SC]));
		// CVTTPS2DQ gives 0x80000000 for unrepresentable values; microVU flips it to 0x7fffffff when positive.
		const uint32x4_t pos = vcgtq_s32(vreinterpretq_s32_f32(f), vdupq_n_s32(0x4effffff));
		const uint32x4_t nan = vmvnq_u32(vceqq_f32(f, f));
		const int32x4_t nanRes = veorq_s32(vdupq_n_s32(INT32_MIN), vreinterpretq_s32_u32(pos));
		const int32x4_t r = vbslq_s32(nan, nanRes, vcvtq_s32_f32(f));
		STV<FULL>(R, op->a, vreinterpretq_f32_s32(r), op->d);
	}

	template <int SC, bool FULL>
	__fi void doItof(const Op* op, u8* R, Ctx* C)
	{
		float32x4_t f = vcvtq_f32_s32(vreinterpretq_s32_u32(LDU(R, op->b)));
		if constexpr (SC != 0)
			f = vmulq_f32(f, vdupq_n_f32(kInvScale[SC]));
		STV<FULL>(R, op->a, f, op->d);
	}

	OPH(H_Clip)
	{
		const uint32x4_t fs0 = LDU(R, op->a);
		const uint32x4_t den = vceqzq_u32(vandq_u32(fs0, vdupq_n_u32(0x7f800000)));
		const int32x4_t fs = vreinterpretq_s32_u32(vbicq_u32(fs0, den)); // Denormals become 0
		const int32x4_t w = vdupq_n_s32(static_cast<s32>(*reinterpret_cast<const u32*>(R + op->b * 16 + 12) & 0x7fffffff));
		const uint32x4_t plus = vcgtq_s32(fs, w);
		const uint32x4_t minus = vcgtq_s32(veorq_s32(fs, vdupq_n_s32(INT32_MIN)), w);
		const u32 bits = vaddvq_u32(vorrq_u32(vandq_u32(plus, vld1q_u32(kClipPlus)), vandq_u32(minus, vld1q_u32(kClipMinus))));
		C->cflag[op->c] = ((C->cflag[op->d] << 6) & 0xffffff) | bits;
		NEXT();
	}

	/// OPMULA / OPMSUB: a = dest, b = Fs, c = Ft, d = mask, h = extra-overflow bits.
	template <bool MSUB, int ST>
	OPH(H_OpMul)
	{
		float32x4_t fs = LDF(R, op->b);
		float32x4_t ft = LDF(R, op->c);
		fs = __builtin_shufflevector(fs, fs, 1, 2, 0, 3);
		ft = __builtin_shufflevector(ft, ft, 2, 0, 1, 3);
		const u32 h = op->h;
		float32x4_t r;
		if (!(h & CG_E)) [[likely]]
		{
			r = vmulq_f32(fs, ft);
			if constexpr (MSUB)
				r = vsubq_f32(LDF(R, 64), r);
		}
		else
		{
			const bool nfs = (h & CG_E_NOFS) != 0;
			const bool nft = (h & CG_E_NOFT) != 0;
			r = vmulq_f32(nfs ? fs : eClampOp(fs, h), nft ? ft : eClampOp(ft, h));
			if (!nfs)
				r = eClampRes(r, h);
			if constexpr (MSUB)
				r = eClampRes(vsubq_f32(eClampOp(LDF(R, 64), h), nfs ? r : eClampOp(r, h)), h);
		}
		storeRes<ST>(op, R, C, r);
		NEXT();
	}

	__fi void doDivSet(const Op* op, u8* R, Ctx* C)
	{
		const u32 s = op->c ? C->sflag[op->a] : C->sflag[op->b];
		C->sflag[op->a] = (s & 0xfff3ffff) | C->br[BR_DIVFLAG];
	}

	OPH(H_SetI)
	{
		VIU(R, REG_I) = op->lo;
		NEXT();
	}

	__fi void doBackupVI(const Op* op, u8* R, Ctx* C)
	{
		C->br[BR_VIBACKUP] = VIR(R, op->a);
	}

	OPH(H_BackupVF)
	{
		vst1q_f32(C->tempVF, LDF(R, op->a));
		NEXT();
	}

	OPH(H_SwapVF)
	{
		const float32x4_t v = LDF(R, op->a);
		STF(R, op->a, vld1q_f32(C->tempVF));
		vst1q_f32(C->tempVF, v);
		NEXT();
	}

	OPH(H_RestoreVF)
	{
		STF(R, op->a, vld1q_f32(C->tempVF));
		NEXT();
	}

	//------------------------------------------------------------------
	// Lower handlers
	//------------------------------------------------------------------

	__fi u32 vuAddr(u32 v) { return (v & 0x3ff) * 16; }

	template <bool FULL>
	__fi void doLQ(const Op* op, u8* R, Ctx* C)
	{
		const float32x4_t v = vld1q_f32(reinterpret_cast<const float*>(C->mem + vuAddr(VIR(R, op->b) + op->w2)));
		STV<FULL>(R, op->a, v, op->d);
	}

	template <bool FULL>
	OPH(H_LQI)
	{
		const u32 is = op->b;
		const u32 v = VIR(R, is);
		if (!op->c)
			STV<FULL>(R, op->a, vld1q_f32(reinterpret_cast<const float*>(C->mem + vuAddr(v))), op->d);
		if (is)
			VIW(R, is, v + 1);
		NEXT();
	}

	template <bool FULL>
	OPH(H_LQD)
	{
		const u32 is = op->b;
		u32 addr = 0x3ff0;
		if (is)
		{
			const u32 v = VIR(R, is) - 1;
			VIW(R, is, v);
			addr = vuAddr(v);
		}
		if (!op->c)
			STV<FULL>(R, op->a, vld1q_f32(reinterpret_cast<const float*>(C->mem + addr)), op->d);
		NEXT();
	}

	template <bool FULL>
	__fi void storeMem(Ctx* C, u32 addr, float32x4_t v, u32 m)
	{
		float* ptr = reinterpret_cast<float*>(C->mem + addr);
		if constexpr (FULL)
			vst1q_f32(ptr, v);
		else
			vst1q_f32(ptr, vbslq_f32(vld1q_u32(kLane.mask[m]), v, vld1q_f32(ptr)));
	}

	template <bool FULL>
	__fi void doSQ(const Op* op, u8* R, Ctx* C)
	{
		storeMem<FULL>(C, vuAddr(VIR(R, op->b) + op->w2), LDF(R, op->a), op->d);
	}

	template <bool FULL>
	OPH(H_SQI)
	{
		const u32 it = op->b;
		const u32 v = VIR(R, it);
		storeMem<FULL>(C, vuAddr(v), LDF(R, op->a), op->d);
		if (it)
			VIW(R, it, v + 1);
		NEXT();
	}

	template <bool FULL>
	OPH(H_SQD)
	{
		const u32 it = op->b;
		u32 addr = 0x3ff0;
		if (it)
		{
			const u32 v = VIR(R, it) - 1;
			VIW(R, it, v);
			addr = vuAddr(v);
		}
		storeMem<FULL>(C, addr, LDF(R, op->a), op->d);
		NEXT();
	}

	OPH(H_ILW)
	{
		VIW(R, op->a, *reinterpret_cast<const u16*>(C->mem + vuAddr(VIR(R, op->b) + op->w2) + op->d));
		NEXT();
	}

	OPH(H_ILWR)
	{
		VIW(R, op->a, *reinterpret_cast<const u16*>(C->mem + vuAddr(VIR(R, op->b)) + op->d));
		NEXT();
	}

	__fi void storeVI(u32* ptr, u32 v, u32 m)
	{
		if (m & 8) ptr[0] = v;
		if (m & 4) ptr[1] = v;
		if (m & 2) ptr[2] = v;
		if (m & 1) ptr[3] = v;
	}

	OPH(H_ISW)
	{
		storeVI(reinterpret_cast<u32*>(C->mem + vuAddr(VIR(R, op->b) + op->w2)), VIR(R, op->a), op->d);
		NEXT();
	}

	OPH(H_ISWR)
	{
		storeVI(reinterpret_cast<u32*>(C->mem + vuAddr(VIR(R, op->b))), VIR(R, op->a), op->d);
		NEXT();
	}

	__fi void doIAdd(const Op* op, u8* R, Ctx* C)
	{
		VIW(R, op->a, VIR(R, op->b) + VIR(R, op->c));
	}

	OPH(H_ISub)
	{
		VIW(R, op->a, VIR(R, op->b) - VIR(R, op->c));
		NEXT();
	}

	OPH(H_IAnd)
	{
		VIW(R, op->a, VIR(R, op->b) & VIR(R, op->c));
		NEXT();
	}

	OPH(H_IOr)
	{
		VIW(R, op->a, VIR(R, op->b) | VIR(R, op->c));
		NEXT();
	}

	__fi void doIAddI(const Op* op, u8* R, Ctx* C)
	{
		VIW(R, op->a, VIR(R, op->b) + op->w2);
	}

	template <bool FULL>
	OPH(H_MFIR)
	{
		const s32 v = static_cast<s16>(VIR(R, op->b));
		STV<FULL>(R, op->a, vreinterpretq_f32_s32(vdupq_n_s32(v)), op->d);
		NEXT();
	}

	template <bool FULL>
	OPH(H_MFP)
	{
		STV<FULL>(R, op->a, vld1q_dup_f32(&C->pq[2 + op->b]), op->d);
		NEXT();
	}

	template <bool FULL>
	OPH(H_Move)
	{
		STV<FULL>(R, op->a, LDF(R, op->b), op->d);
		NEXT();
	}

	template <bool FULL>
	OPH(H_MR32)
	{
		const float32x4_t v = LDF(R, op->b);
		STV<FULL>(R, op->a, vextq_f32(v, v, 1), op->d);
		NEXT();
	}

	OPH(H_MTIR)
	{
		VIW(R, op->a, *reinterpret_cast<const u32*>(R + op->b * 16 + op->c * 4));
		NEXT();
	}

	OPH(H_RInit)
	{
		VIU(R, REG_R) = (*reinterpret_cast<const u32*>(R + op->b * 16 + op->c * 4) & 0x007fffff) | 0x3f800000;
		NEXT();
	}

	OPH(H_RXor)
	{
		VIU(R, REG_R) ^= *reinterpret_cast<const u32*>(R + op->b * 16 + op->c * 4) & 0x007fffff;
		NEXT();
	}

	template <bool FULL>
	OPH(H_RGet)
	{
		STV<FULL>(R, op->a, vreinterpretq_f32_u32(vdupq_n_u32(VIU(R, REG_R))), op->d);
		NEXT();
	}

	template <bool FULL>
	OPH(H_RNext)
	{
		u32 r = VIU(R, REG_R);
		const u32 x = ((r >> 4) & 1) ^ ((r >> 22) & 1);
		r = (((r << 1) ^ x) & 0x007fffff) | 0x3f800000;
		VIU(R, REG_R) = r;
		if (!op->c)
			STV<FULL>(R, op->a, vreinterpretq_f32_u32(vdupq_n_u32(r)), op->d);
		NEXT();
	}

	OPH(H_XTop)
	{
		VIW(R, op->a, C->vifRegs->top);
		NEXT();
	}

	OPH(H_XITop)
	{
		VIW(R, op->a, C->vifRegs->itop & 0x3ff);
		NEXT();
	}

	OPH(H_SetXgkick)
	{
		C->br[BR_VIXGKICK] = VIR(R, op->a);
		NEXT();
	}

	OPH(H_XgkickDelay)
	{
		xgkickDirect(C->br[BR_VIXGKICK]);
		NEXT();
	}

	OPH(H_FcAnd)
	{
		VIW(R, 1, ((C->cflag[op->a] & op->hi) + 0xffffff) >> 24);
		NEXT();
	}

	OPH(H_FcEq)
	{
		VIW(R, 1, ((C->cflag[op->a] ^ op->hi) - 1) >> 31);
		NEXT();
	}

	OPH(H_FcOr)
	{
		VIW(R, 1, ((C->cflag[op->a] | op->hi) + 1) >> 24);
		NEXT();
	}

	OPH(H_FcGet)
	{
		VIW(R, op->b, C->cflag[op->a] & 0xfff);
		NEXT();
	}

	OPH(H_FcSet)
	{
		C->cflag[op->a] = op->hi;
		NEXT();
	}

	OPH(H_FmAnd)
	{
		VIW(R, op->c, VIR(R, op->b) & (C->mflag[op->a] & 0xffff));
		NEXT();
	}

	OPH(H_FmEq)
	{
		VIW(R, op->c, ((VIR(R, op->b) ^ (C->mflag[op->a] & 0xffff)) - 1) >> 31);
		NEXT();
	}

	OPH(H_FmOr)
	{
		VIW(R, op->c, VIR(R, op->b) | (C->mflag[op->a] & 0xffff));
		NEXT();
	}

	OPH(H_FsAnd)
	{
		VIW(R, op->b, normStatus(C->sflag[op->a]) & op->w1);
		NEXT();
	}

	OPH(H_FsOr)
	{
		VIW(R, op->b, normStatus(C->sflag[op->a]) | op->w1);
		NEXT();
	}

	OPH(H_FsEq)
	{
		u32 s = C->sflag[op->a];
		if (s & 0x0f00) s |= 0x0f00; // Z  bit
		if (s & 0xf000) s |= 0xf000; // S  bit
		if (s & 0x000f) s |= 0x000f; // ZS bit
		if (s & 0x00f0) s |= 0x00f0; // SS bit
		VIW(R, op->b, ((s ^ op->hi) - 1) >> 31);
		NEXT();
	}

	OPH(H_FsSet)
	{
		if (op->c)
			C->sflag[op->a] = C->sflag[op->b];
		C->sflag[op->a] = (C->sflag[op->a] & 0xfff00) | op->hi; // Keep non-sticky bits
		NEXT();
	}

	/// DIV/RSQRT f bits: 1 = result clamp, 2 = extra overflow, 4 = sign mode, 8 = Fs is VF0, 16 = Ft is VF0.
	__fi float divClampOp(float v, u32 f, u32 skip)
	{
		if (!(f & 2) || (f & skip))
			return v;
		return (f & 4) ? sClampSign(v) : sClampMM(v);
	}

	__fi float divQuot(float fs, float ft, u32 f)
	{
		float q = divClampOp(fs, f, 8) / divClampOp(ft, f, 16);
		if ((f & 6) == 2 && !(f & 8))
			q = sClampMM(q);
		if (f & 1)
			q = sClampMM(q);
		return q;
	}

	OPH(H_Div)
	{
		const float fs = LDS(R, op->a, op->b);
		const float ft = LDS(R, op->c, op->d);
		float q;
		if (ft == 0.0f)
		{
			C->br[BR_DIVFLAG] = (fs == 0.0f) ? divI : divD;
			q = asf(((asu(fs) ^ asu(ft)) & 0x80000000) | 0x7f7fffff);
		}
		else
		{
			C->br[BR_DIVFLAG] = 0;
			q = divQuot(fs, ft, op->f);
		}
		C->pq[op->e] = q;
		NEXT();
	}

	OPH(H_Sqrt)
	{
		u32 t = asu(LDS(R, op->c, op->d));
		C->br[BR_DIVFLAG] = 0;
		if (t & 0x80000000)
		{
			C->br[BR_DIVFLAG] = divI;
			t &= 0x7fffffff;
		}
		// MINSS(max) on a non-negative value is an unsigned integer min (NaN/Inf -> FLT_MAX).
		if (op->f & 1)
			t = std::min(t, 0x7f7fffffu);
		C->pq[op->e] = fsqrt(asf(t));
		NEXT();
	}

	OPH(H_Rsqrt)
	{
		const float fs = LDS(R, op->a, op->b);
		u32 t = asu(LDS(R, op->c, op->d));
		C->br[BR_DIVFLAG] = 0;
		if (t & 0x80000000)
		{
			C->br[BR_DIVFLAG] = divI;
			t &= 0x7fffffff;
		}
		const float ft = fsqrt(asf(t));
		float q;
		if (ft == 0.0f)
		{
			if (fs == 0.0f)
				C->br[BR_DIVFLAG] = divI;
			else
				C->br[BR_DIVFLAG] |= divD;
			q = asf((asu(fs) & 0x80000000) | 0x7f7fffff);
		}
		else
		{
			q = divQuot(fs, ft, op->f);
		}
		C->pq[op->e] = q;
		NEXT();
	}

	enum EfuKind
	{
		EF_ATAN,
		EF_ATANXY,
		EF_ATANXZ,
		EF_EXP,
		EF_LENG,
		EF_RCPR,
		EF_RLENG,
		EF_RSADD,
		EF_RSQRT,
		EF_SADD,
		EF_SIN,
		EF_SQRT,
		EF_SUM,
	};

	__fi float eatanCore(float x, u32 eb)
	{
		float pq = x * kT1;
		float t2 = x;
		const float tk[7] = {kT2, kT3, kT4, kT5, kT6, kT7, kT8};
		for (const float k : tk)
		{
			t2 = sMul(t2, x, eb);
			t2 = sMul(t2, x, eb);
			const float t1 = t2 * k;
			pq = sAdd(pq, t1, eb);
		}
		return pq + kPi4;
	}

	__fi float eexpCore(float x, u32 eb)
	{
		float pq = x * kE1;
		pq = pq + 1.0f;
		float t1 = sMul(x, x, eb);
		float t2 = t1;
		t1 = t1 * kE2;
		pq = sAdd(pq, t1, eb);
		const float ek[3] = {kE3, kE4, kE5};
		for (const float k : ek)
		{
			t2 = sMul(t2, x, eb);
			t1 = t2 * k;
			pq = sAdd(pq, t1, eb);
		}
		t2 = sMul(t2, x, eb);
		t2 = t2 * kE6;
		pq = sAdd(pq, t2, eb);
		pq = sMul(pq, pq, eb);
		pq = sMul(pq, pq, eb);
		return sDiv(1.0f, pq, eb);
	}

	__fi float esinCore(float x, u32 eb)
	{
		float pq = x;
		float fs = sMul(x, x, eb); // x^2
		const float t1 = fs;
		fs = sMul(fs, pq, eb); // x^3
		float t2 = fs;
		fs = fs * kS2;
		pq = sAdd(pq, fs, eb);
		t2 = sMul(t2, t1, eb); // x^5
		fs = t2 * kS3;
		pq = sAdd(pq, fs, eb);
		t2 = sMul(t2, t1, eb); // x^7
		fs = t2 * kS4;
		pq = sAdd(pq, fs, eb);
		t2 = sMul(t2, t1, eb); // x^9
		t2 = t2 * kS5;
		return sAdd(pq, t2, eb);
	}

	/// EFU ops: a = Fs, b = Fs lane, c = P instance slot in pq, d = extra-overflow bits.
	template <int KIND>
	OPH(H_Efu)
	{
		const u32 eb = op->d;
		const float* v = reinterpret_cast<const float*>(R + op->a * 16);
		const float x = v[op->b];
		float p;
		if constexpr (KIND == EF_ATAN)
			p = eatanCore(sDiv(x - 1.0f, x + 1.0f, eb), eb);
		else if constexpr (KIND == EF_ATANXY)
			p = eatanCore(sDiv(sSub(v[1], v[0], eb), sAdd(v[0], v[1], eb), eb), eb);
		else if constexpr (KIND == EF_ATANXZ)
			p = eatanCore(sDiv(sSub(v[2], v[0], eb), sAdd(v[0], v[2], eb), eb), eb);
		else if constexpr (KIND == EF_EXP)
			p = eexpCore(x, eb);
		else if constexpr (KIND == EF_LENG)
			p = fsqrt(sumXYZ(v));
		else if constexpr (KIND == EF_RCPR)
			p = sDiv(1.0f, x, eb);
		else if constexpr (KIND == EF_RLENG)
			p = sDiv(1.0f, fsqrt(sumXYZ(v)), eb);
		else if constexpr (KIND == EF_RSADD)
			p = sDiv(1.0f, sumXYZ(v), eb);
		else if constexpr (KIND == EF_RSQRT)
			p = sDiv(1.0f, fsqrt(fabsBits(x)), eb);
		else if constexpr (KIND == EF_SADD)
			p = sumXYZ(v);
		else if constexpr (KIND == EF_SIN)
			p = esinCore(x, eb);
		else if constexpr (KIND == EF_SQRT)
			p = fsqrt(fabsBits(x));
		else
			p = sAdd(sAdd(v[0], v[3], eb), sAdd(v[1], v[2], eb), eb);
		C->pq[op->c] = p;
		NEXT();
	}

	//------------------------------------------------------------------
	// Branch handlers
	//------------------------------------------------------------------

	OPH(H_SetBr)
	{
		C->br[op->a] = op->hi;
		NEXT();
	}

	OPH(H_SetVI)
	{
		VIW(R, op->a, op->w1);
		NEXT();
	}

	// BAL/JALR in an evil delay slot link to the instruction after the first branch's target
	OPH(H_LinkEvil)
	{
		VIW(R, op->a, (C->br[op->b] + 8) >> 3);
		NEXT();
	}

	/// a = Is, b = It, c = memReadIs | memReadIt << 1 | twoRegs << 2,
	/// d = 0 normal / 1 badBranch / 2 evil in evil block / 3 evil, w2 = not-taken PC, w3 = branch address.
	template <int T>
	OPH(H_BrCond)
	{
		const u32 flags = op->c;
		u32 v = (flags & 1) ? C->br[BR_VIBACKUP] : VIR(R, op->a);
		if (flags & 4)
			v ^= (flags & 2) ? C->br[BR_VIBACKUP] : VIR(R, op->b);
		switch (op->d)
		{
			case 0:
				C->br[BR_BRANCH] = v;
				break;
			case 1:
				C->br[BR_BRANCH] = v;
				C->br[BR_BAD] = brCond<T>(v) ? op->w3 : op->w2;
				break;
			case 2:
				C->br[BR_EVILEVIL] = brCond<T>(v) ? op->w3 : (C->br[BR_EVIL] + 8);
				break;
			default:
				C->br[BR_EVIL] = brCond<T>(v) ? op->w3 : (C->br[BR_BAD] + 8);
				break;
		}
		NEXT();
	}

	/// a = Is, b = evilBranch | evilBlock << 1 | badBranch << 2
	OPH(H_Jr)
	{
		const u32 t = (VIR(R, op->a) << 3) & 0x3ff8;
		const u32 mode = op->b;
		if (!(mode & 1))
			C->br[BR_BRANCH] = t;
		else if (mode & 2)
			C->br[BR_EVILEVIL] = t;
		else
			C->br[BR_EVIL] = t;
		if (mode & 4)
			C->br[BR_BAD] = t;
		NEXT();
	}

	//------------------------------------------------------------------
	// Block control handlers
	//------------------------------------------------------------------

	/// lo = block cycles, w2 = offset of the block body, w3 = pairs in the block.
	template <bool SYNC>
	OPH(H_CycleTest)
	{
		const s32 c = C->cycles;
		const s32 left = static_cast<s32>(static_cast<u32>(c) - (SYNC ? op->lo : 1u));
		if (left < 0) [[unlikely]]
			NEXT();
		C->cycles = static_cast<s32>(static_cast<u32>(c) - op->lo);
		C->steps += op->w3;
		GOTO(op + op->w2);
	}

	OPH(H_CopyLP)
	{
		std::memcpy(&mVU.prog.lpState, op->p, sizeof(microRegInfo));
		NEXT();
	}

	OPH(H_SetNBC)
	{
		VU1.nextBlockCycles = static_cast<s32>(op->lo);
		NEXT();
	}

	OPH(H_ClearLP)
	{
		if (!s_cleared)
			std::memset(&mVU.prog.lpState, 0, sizeof(microRegInfo));
		NEXT();
	}

	enum : u8
	{
		END_QINST = 0x01,
		END_PINST = 0x02,
		END_FLUSH = 0x04, // E-bit: broadcast the final flags instead of keeping 4 instances
		END_CLEARBUSY = 0x08,
		END_NBC0 = 0x10,
	};
	enum : u8
	{
		EXIT_NONE = 0,
		EXIT_EBIT = 1,
		EXIT_TBIT = 2,
	};

	__fi void notifyExit(const Ctx* C, u32 kind)
	{
		if (!C->mtvu)
			return;
		if (kind == EXIT_EBIT)
			vu1Thread.CountVU1End();
		else if (kind == EXIT_TBIT)
			vu1Thread.mtvuInterrupts.fetch_or(VU_Thread::InterruptFlagVUTBit, std::memory_order_release);
	}

	/// mVUendProgram/mVUDTendProgram tail: a/b/c = status/mac/clip instance, d = END_* bits,
	/// e = EXIT_* kind, w3 = TPC.
	OPH(H_End)
	{
		VURegs& V = *reinterpret_cast<VURegs*>(R);
		const u32 bits = op->d;
		const u32 q0 = asu(C->pq[0]), q1 = asu(C->pq[1]), p0 = asu(C->pq[2]), p1 = asu(C->pq[3]);
		V.VI[REG_Q].UL = (bits & END_QINST) ? q1 : q0;
		V.pending_q = (bits & END_QINST) ? q0 : q1;
		V.VI[REG_P].UL = (bits & END_PINST) ? p1 : p0;
		V.pending_p = (bits & END_PINST) ? p0 : p1;

		const u32 status = C->sflag[op->a];
		V.VI[REG_STATUS_FLAG].UL = normStatus(status);
		V.VI[REG_MAC_FLAG].UL = C->mflag[op->b] & 0xffff;
		V.VI[REG_CLIP_FLAG].UL = C->cflag[op->c];

		if (!(bits & END_FLUSH))
		{
			std::memcpy(V.micro_macflags, C->mflag, sizeof(V.micro_macflags));
			std::memcpy(V.micro_clipflags, C->cflag, sizeof(V.micro_clipflags));
			std::memcpy(V.micro_statusflags, C->sflag, sizeof(V.micro_statusflags));
		}
		else
		{
			for (int i = 0; i < 4; i++)
			{
				V.micro_clipflags[i] = V.VI[REG_CLIP_FLAG].UL;
				V.micro_macflags[i] = V.VI[REG_MAC_FLAG].UL;
				V.micro_statusflags[i] = status;
			}
		}

		if (bits & END_NBC0)
			V.nextBlockCycles = 0;

		V.VI[REG_TPC].UL = op->w3;

		if ((bits & END_CLEARBUSY) && !C->mtvu)
			VU0.VI[REG_VPU_STAT].UL &= ~0x100;

		if (op->e == EXIT_NONE)
			NEXT();
		notifyExit(C, op->e);
	}

	/// w0 = ops to skip when the T-bit stop is disabled in FBRST.
	OPH(H_TBit)
	{
		if (!(*C->fbrst & 0x800))
			GOTO(op + op->w0);
		if (!C->mtvu)
		{
			VU0.VI[REG_VPU_STAT].UL |= 0x400;
			VU1.flags |= VUFLAG_INTCINTERRUPT;
		}
		NEXT();
	}

	// Each two-bit field selects one of the four 32-bit flag instances.
	// TBL can replicate as well as permute. Load all sources before writing.
	struct FlagShuffles
	{
		alignas(16) u8 bytes[256][16];

		constexpr FlagShuffles() : bytes{}
		{
			for (u32 order = 0; order < 256; ++order)
				for (u32 i = 0; i < 16; ++i)
					bytes[order][i] = ((order >> ((i / 4) * 2)) & 3) * 4 + (i & 3);
		}
	};

	__fi void shuffleFlags(void* flags, u8 order)
	{
		static constexpr FlagShuffles table;
		const uint8x16_t src = vld1q_u8(static_cast<const u8*>(flags));
		vst1q_u8(static_cast<u8*>(flags), vqtbl1q_u8(src, vld1q_u8(table.bytes[order])));
	}

	template <int WHICH>
	OPH(H_SetupFlags)
	{
		if constexpr (WHICH & 1)
			shuffleFlags(C->sflag, op->b);
		if constexpr (WHICH & 2)
			shuffleFlags(C->mflag, op->c);
		if constexpr (WHICH & 4)
			shuffleFlags(C->cflag, op->d);
		if (op->a != 0xe4)
			shuffleFlags(C->pq, op->a);
		NEXT();
	}

	OPH(H_EvilSwap)
	{
		C->br[BR_JUMPARG] = C->br[BR_EVIL];
		C->br[BR_EVIL] = C->br[BR_EVILEVIL];
		NEXT();
	}

	template <int T>
	OPH(H_CondTPCExit)
	{
		VU1.VI[REG_TPC].UL = brCond<T>(C->br[BR_BRANCH]) ? op->w0 : op->w1;
		notifyExit(C, op->e);
	}

	OPH(H_VarTPCExit)
	{
		VU1.VI[REG_TPC].UL = C->br[op->a];
		notifyExit(C, op->e);
	}

	__fi const Op* linkedEntry(const Block* target, Ctx* C)
	{
		const Op* entry = target->ops;
		if (entry->fn != &H_CycleTest<false> || C->cycles <= 0) [[unlikely]]
			return entry;
		C->cycles -= static_cast<s32>(entry->lo);
		C->steps += entry->w3;
		return entry + entry->w2;
	}

	OPH(H_Link)
	{
		Link* link = static_cast<Link*>(op->p);
		Block* t = link->target;
		if (!t || t->gen != C->gen) [[unlikely]]
			t = resolveLink(link);
		GOTO(linkedEntry(t, C));
	}

	template <int T>
	OPH(H_CondLink)
	{
		Link* link = static_cast<Link*>(op->p) + (brCond<T>(C->br[BR_BRANCH]) ? 0 : 1);
		Block* t = link->target;
		if (!t || t->gen != C->gen) [[unlikely]]
			t = resolveLink(link);
		GOTO(linkedEntry(t, C));
	}

	template <u32 SLOT>
	OPH(H_Jump)
	{
		Block* src = static_cast<Block*>(op->p);
		const u32 target = C->br[SLOT];
		const JumpEntry& e = src->jc[(target >> 3) & (kJumpCacheSize - 1)];
		Block* t = e.block;
		if (e.pc != target || !t || t->gen != C->gen) [[unlikely]]
			t = resolveJump(src, target);
		GOTO(linkedEntry(t, C));
	}

	// Only straight-line, non-exiting operations participate. Preserve the
	// original second entry so all precomputed skip distances remain valid.
	template <OpFn Action>
	OPH(H_Single)
	{
		Action(op, R, C);
		NEXT();
	}

	template <OpFn A, OpFn B>
	OPH(H_Pair)
	{
		A(op, R, C);
		B(op + 1, R, C);
		GOTO(op + 2);
	}

	template <OpFn... Actions>
	struct PairTable
	{
		static constexpr size_t count = sizeof...(Actions);

		template <OpFn A>
		static constexpr auto row()
		{
			return std::array<OpFn, count>{&H_Pair<A, Actions>...};
		}

		static size_t index(OpFn fn)
		{
			static constexpr OpFn singles[] = {&H_Single<Actions>...};
			for (size_t i = 0; i < count; ++i)
				if (singles[i] == fn)
					return i;
			return count;
		}

		static void combine(Op* ops, size_t size)
		{
			static constexpr auto pairs = std::array{row<Actions>()...};
			for (size_t i = 0; i + 2 < size; ++i)
			{
				const size_t a = index(ops[i].fn);
				if (a == count)
					continue;
				const size_t b = index(ops[i + 1].fn);
				if (b == count)
					continue;
				ops[i].fn = pairs[a][b];
				++i;
			}
		}
	};

	// Limit specialization to common vector, conversion and integer forms.
	using HotPairs = PairTable<doIAdd, doIAddI, doBackupVI, doDivSet,
		doLQ<false>, doLQ<true>, doSQ<false>, doSQ<true>,
		doItof<1, false>, doItof<2, false>, doFtoi<1, false>,
		doFmac<K_MADDA, S_BC, ST_FULL, CL_FS, false>, doFmac<K_MADD, S_BC, ST_FULL, CL_FS, false>,
		doFmac<K_ADD, S_BC, ST_FULL, CL_NONE, false>, doFmac<K_MUL, S_Q, ST_MASK, CL_FS, false>,
		doFmac<K_MADDA, S_BC, ST_MASK, CL_FS, false>, doFmac<K_MUL, S_BC, ST_FULL, CL_FS, false>,
		doFmac<K_ADD, S_BC, ST_FULL, CL_NONE, true>, doFmac<K_MUL, S_Q, ST_MASK, CL_FS, true>,
		doFmac<K_MADDA, S_BC, ST_FULL, CL_FS, true>>;
