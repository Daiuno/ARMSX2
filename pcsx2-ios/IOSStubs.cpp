// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

// No-op implementations for desktop-only subsystems that are excluded from the iOS build
// (FFmpeg capture, physical disc drives, libcurl, libpcap).

#include "common/Error.h"
#include "common/HTTPDownloader.h"
#include "common/Threading.h"

#include "CDVD/CDVDdiscReader.h"
#include "DEV9/pcap_io.h"
#include "GS/GSCapture.h"

// MARK: - GSCapture

bool GSCapture::BeginCapture(float fps, GSVector2i recommendedResolution, float aspect, std::string filename)
{
	return false;
}

bool GSCapture::DeliverVideoFrame(GSTexture* stex)
{
	return false;
}

void GSCapture::DeliverAudioPacket(const float* frames)
{
}

void GSCapture::EndCapture()
{
}

bool GSCapture::IsCapturing()
{
	return false;
}

bool GSCapture::IsCapturingVideo()
{
	return false;
}

bool GSCapture::IsCapturingAudio()
{
	return false;
}

TinyString GSCapture::GetElapsedTime()
{
	return {};
}

const Threading::ThreadHandle& GSCapture::GetEncoderThreadHandle()
{
	static Threading::ThreadHandle s_handle;
	return s_handle;
}

GSVector2i GSCapture::GetSize()
{
	return GSVector2i(0, 0);
}

std::string GSCapture::GetNextCaptureFileName()
{
	return {};
}

void GSCapture::Flush()
{
}

void GSCapture::FlushAudioOnly()
{
}

GSCapture::CodecList GSCapture::GetVideoCodecList(const char* container)
{
	return {};
}

GSCapture::CodecList GSCapture::GetAudioCodecList(const char* container)
{
	return {};
}

GSCapture::FormatList GSCapture::GetVideoFormatList(const char* codec)
{
	return {};
}

// MARK: - Physical disc drives

IOCtlSrc::IOCtlSrc(std::string filename)
	: m_filename(std::move(filename))
{
}

IOCtlSrc::~IOCtlSrc() = default;

bool IOCtlSrc::Reopen(Error* error)
{
	Error::SetString(error, "Physical disc drives are not supported on iOS.");
	return false;
}

u32 IOCtlSrc::GetSectorCount() const
{
	return 0;
}

const std::vector<toc_entry>& IOCtlSrc::ReadTOC() const
{
	return m_toc;
}

bool IOCtlSrc::ReadSectors2048(u32 sector, u32 count, u8* buffer) const
{
	return false;
}

bool IOCtlSrc::ReadSectors2352(u32 sector, u32 count, u8* buffer) const
{
	return false;
}

bool IOCtlSrc::ReadTrackSubQ(cdvdSubQ* subq) const
{
	return false;
}

u32 IOCtlSrc::GetLayerBreakAddress() const
{
	return 0;
}

s32 IOCtlSrc::GetMediaType() const
{
	return -1;
}

void IOCtlSrc::SetSpindleSpeed(bool restore_defaults) const
{
}

bool IOCtlSrc::DiscReady()
{
	return false;
}

bool IOCtlSrc::ReadDVDInfo()
{
	return false;
}

bool IOCtlSrc::ReadCDInfo()
{
	return false;
}

std::vector<std::string> GetOpticalDriveList()
{
	return {};
}

void GetValidDrive(std::string& drive)
{
	drive.clear();
}

// MARK: - HTTP

std::unique_ptr<HTTPDownloader> HTTPDownloader::Create(std::string user_agent)
{
	return {};
}

// MARK: - PCAP networking

PCAPAdapter::PCAPAdapter()
	: switched(false)
	, blocking(false)
{
}

PCAPAdapter::~PCAPAdapter() = default;

bool PCAPAdapter::blocks()
{
	return false;
}

bool PCAPAdapter::isInitialised()
{
	return false;
}

bool PCAPAdapter::recv(NetPacket* pkt)
{
	return false;
}

bool PCAPAdapter::send(NetPacket* pkt)
{
	return false;
}

void PCAPAdapter::reloadSettings()
{
}

std::vector<AdapterEntry> PCAPAdapter::GetAdapters()
{
	return {};
}

AdapterOptions PCAPAdapter::GetAdapterOptions()
{
	return AdapterOptions::None;
}
