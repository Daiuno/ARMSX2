// iOS and tvOS SDKs have RemoteIO but not AudioHardware.h. The device-graph
// calls below are macOS-only; playback never reaches them. Stubs fail closed
// so a stray call reports an error instead of touching a device list.
#pragma once

#include <CoreAudio/AudioHardwareBase.h>
#include <CoreFoundation/CoreFoundation.h>

typedef UInt32 AudioDeviceID;
typedef UInt32 AudioStreamID;

#ifndef kAudioObjectSystemObject
#define kAudioObjectSystemObject 1
#endif

typedef OSStatus (*AudioObjectPropertyListenerProc)(AudioObjectID inObjectID,
	UInt32 inNumberAddresses, const AudioObjectPropertyAddress* inAddresses, void* inClientData);

static inline OSStatus AudioObjectGetPropertyData(AudioObjectID, const AudioObjectPropertyAddress*,
	UInt32, const void*, UInt32*, void*)
{
	return -1;
}
static inline OSStatus AudioObjectGetPropertyDataSize(AudioObjectID, const AudioObjectPropertyAddress*,
	UInt32, const void*, UInt32*)
{
	return -1;
}
static inline OSStatus AudioObjectSetPropertyData(AudioObjectID, const AudioObjectPropertyAddress*,
	UInt32, const void*, UInt32, const void*)
{
	return -1;
}
static inline OSStatus AudioObjectAddPropertyListener(AudioObjectID, const AudioObjectPropertyAddress*,
	AudioObjectPropertyListenerProc, void*)
{
	return -1;
}
static inline OSStatus AudioObjectRemovePropertyListener(AudioObjectID, const AudioObjectPropertyAddress*,
	AudioObjectPropertyListenerProc, void*)
{
	return -1;
}

static inline Boolean AudioObjectHasProperty(AudioObjectID, const AudioObjectPropertyAddress*)
{
	return false;
}

// Aggregate-device dictionary keys. CFSTR() needs a string literal; iOS never creates one.
#define kAudioAggregateDeviceNameKey "name"
#define kAudioAggregateDeviceUIDKey "uid"
#define kAudioAggregateDeviceIsPrivateKey "private"
#define kAudioAggregateDeviceIsStackedKey "stacked"

// HAL property selectors absent from the iOS SDK. Playback does not read them.
#define kAudioAggregateDevicePropertyActiveSubDeviceList 0x1001
#define kAudioAggregateDevicePropertyFullSubDeviceList 0x1002
#define kAudioAggregateDevicePropertyMasterSubDevice 0x1003
#define kAudioDevicePropertyDataSource 'ssrc'
#define kAudioDevicePropertyScopeInput kAudioObjectPropertyScopeInput
#define kAudioDevicePropertyScopeOutput kAudioObjectPropertyScopeOutput
#define kAudioHardwarePropertyDefaultInputDevice 0x1007
#define kAudioHardwarePropertyDefaultOutputDevice 0x1008
#define kAudioHardwarePropertyDevices 0x1009
#define kAudioHardwarePropertyPlugInForBundleID 0x100a
#define kAudioPlugInCreateAggregateDevice 0x100b
#define kAudioSubDeviceClassID 0x100c
#define kAudioSubDevicePropertyDriftCompensation 0x100d
#define kAudioDevicePropertyBufferFrameSize 'fsiz'
#define kAudioDeviceUnknown 0
#define kAudioPlugInDestroyAggregateDevice 'dagg'
#define kAudioDevicePropertyBufferFrameSizeRange 'fsz#'
#define kAudioDevicePropertyDataSourceNameForIDCFString 'lscn'
#define kAudioDevicePropertyStreamConfiguration 'slay'
