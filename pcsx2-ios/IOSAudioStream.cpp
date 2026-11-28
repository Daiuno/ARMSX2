// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#include "IOSAudioStream.h"

#include "Host/AudioStream.h"

#include "common/Console.h"
#include "common/Error.h"

#include <AudioToolbox/AudioToolbox.h>

#include <atomic>
#include <cstring>

static std::atomic_bool s_output_muted{false};

void IOSAudio::SetMuted(bool muted)
{
	s_output_muted.store(muted, std::memory_order_relaxed);
}

bool IOSAudio::IsMuted()
{
	return s_output_muted.load(std::memory_order_relaxed);
}

namespace
{
	/// Stereo float output through a RemoteIO unit. The host app owns the AVAudioSession.
	class RemoteIOAudioStream final : public AudioStream
	{
	public:
		RemoteIOAudioStream(u32 sample_rate, const AudioStreamParameters& parameters);
		~RemoteIOAudioStream() override;

		void SetPaused(bool paused) override;

		bool Open(bool stretch_enabled, Error* error);

	private:
		static OSStatus RenderCallback(void* userdata, AudioUnitRenderActionFlags* flags,
			const AudioTimeStamp* timestamp, UInt32 bus, UInt32 num_frames, AudioBufferList* buffers);

		AudioComponentInstance m_unit = nullptr;
	};
} // namespace

/// The iOS backend only drives two output channels; surround expansion is not routed by RemoteIO.
static AudioStreamParameters StereoParameters(const AudioStreamParameters& parameters)
{
	AudioStreamParameters stereo = parameters;
	stereo.expansion_mode = AudioExpansionMode::Disabled;
	return stereo;
}

RemoteIOAudioStream::RemoteIOAudioStream(u32 sample_rate, const AudioStreamParameters& parameters)
	: AudioStream(sample_rate, StereoParameters(parameters))
{
}

RemoteIOAudioStream::~RemoteIOAudioStream()
{
	if (!m_unit)
		return;

	AudioOutputUnitStop(m_unit);
	AudioUnitUninitialize(m_unit);
	AudioComponentInstanceDispose(m_unit);
	m_unit = nullptr;
}

bool RemoteIOAudioStream::Open(bool stretch_enabled, Error* error)
{
	AudioComponentDescription desc = {};
	desc.componentType = kAudioUnitType_Output;
	desc.componentSubType = kAudioUnitSubType_RemoteIO;
	desc.componentManufacturer = kAudioUnitManufacturer_Apple;

	AudioComponent component = AudioComponentFindNext(nullptr, &desc);
	if (!component)
	{
		Error::SetString(error, "RemoteIO audio unit is unavailable.");
		return false;
	}

	OSStatus status = AudioComponentInstanceNew(component, &m_unit);
	if (status != noErr)
	{
		Error::SetStringFmt(error, "AudioComponentInstanceNew() failed: {}", static_cast<int>(status));
		m_unit = nullptr;
		return false;
	}

	AudioStreamBasicDescription format = {};
	format.mSampleRate = static_cast<Float64>(m_sample_rate);
	format.mFormatID = kAudioFormatLinearPCM;
	format.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
	format.mChannelsPerFrame = NUM_INPUT_CHANNELS;
	format.mBitsPerChannel = sizeof(SampleType) * 8;
	format.mBytesPerFrame = sizeof(SampleType) * NUM_INPUT_CHANNELS;
	format.mFramesPerPacket = 1;
	format.mBytesPerPacket = format.mBytesPerFrame;
	status = AudioUnitSetProperty(m_unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &format, sizeof(format));
	if (status != noErr)
	{
		Error::SetStringFmt(error, "Setting the RemoteIO stream format failed: {}", static_cast<int>(status));
		return false;
	}

	// Keep rendering while the screen is locked, where iOS asks for larger slices.
	const UInt32 max_frames = 4096;
	AudioUnitSetProperty(m_unit, kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitScope_Global, 0, &max_frames, sizeof(max_frames));

	AURenderCallbackStruct callback = {};
	callback.inputProc = &RenderCallback;
	callback.inputProcRefCon = this;
	status = AudioUnitSetProperty(m_unit, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &callback, sizeof(callback));
	if (status != noErr)
	{
		Error::SetStringFmt(error, "Setting the RemoteIO render callback failed: {}", static_cast<int>(status));
		return false;
	}

	status = AudioUnitInitialize(m_unit);
	if (status != noErr)
	{
		Error::SetStringFmt(error, "AudioUnitInitialize() failed: {}", static_cast<int>(status));
		return false;
	}

	BaseInitialize(&StereoSampleReaderImpl, stretch_enabled);

	status = AudioOutputUnitStart(m_unit);
	if (status != noErr)
	{
		Error::SetStringFmt(error, "AudioOutputUnitStart() failed: {}", static_cast<int>(status));
		return false;
	}

	return true;
}

void RemoteIOAudioStream::SetPaused(bool paused)
{
	if (m_paused == paused || !m_unit)
		return;

	if (paused)
		AudioOutputUnitStop(m_unit);
	else
		AudioOutputUnitStart(m_unit);

	m_paused = paused;
}

OSStatus RemoteIOAudioStream::RenderCallback(void* userdata, AudioUnitRenderActionFlags* flags,
	const AudioTimeStamp* timestamp, UInt32 bus, UInt32 num_frames, AudioBufferList* buffers)
{
	RemoteIOAudioStream* const this_ptr = static_cast<RemoteIOAudioStream*>(userdata);
	AudioBuffer& buffer = buffers->mBuffers[0];
	SampleType* const samples = static_cast<SampleType*>(buffer.mData);

	// Always drain the ring buffer so muting does not stall the SPU2 producer.
	this_ptr->ReadFrames(samples, num_frames);

	if (s_output_muted.load(std::memory_order_relaxed))
	{
		std::memset(samples, 0, buffer.mDataByteSize);
		*flags |= kAudioUnitRenderAction_OutputIsSilence;
	}

	return noErr;
}

// MARK: - AudioStream factory hooks

// The Cubeb backend name is reused so stock settings resolve to RemoteIO on iOS.
std::unique_ptr<AudioStream> AudioStream::CreateCubebAudioStream(u32 sample_rate, const AudioStreamParameters& parameters,
	const char* driver_name, const char* device_name, bool stretch_enabled, Error* error)
{
	std::unique_ptr<RemoteIOAudioStream> stream = std::make_unique<RemoteIOAudioStream>(sample_rate, parameters);
	if (!stream->Open(stretch_enabled, error))
		stream.reset();

	return stream;
}

std::vector<std::pair<std::string, std::string>> AudioStream::GetCubebDriverNames()
{
	return {};
}

std::vector<AudioStream::DeviceInfo> AudioStream::GetCubebOutputDevices(const char* driver)
{
	return {};
}

std::unique_ptr<AudioStream> AudioStream::CreateSDLAudioStream(u32 sample_rate, const AudioStreamParameters& parameters,
	bool stretch_enabled, Error* error)
{
	return CreateCubebAudioStream(sample_rate, parameters, nullptr, nullptr, stretch_enabled, error);
}
