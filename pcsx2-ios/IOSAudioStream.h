// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#pragma once

namespace IOSAudio
{
	/// Silences RemoteIO output while still consuming SPU2 samples.
	void SetMuted(bool muted);
	bool IsMuted();
} // namespace IOSAudio
