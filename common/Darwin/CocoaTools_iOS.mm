// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#if ! __has_feature(objc_arc)
	#error "Compile this with -fobjc-arc"
#endif

#include "common/CocoaTools.h"
#include "common/Console.h"
#include "common/HostSys.h"
#include "common/WindowInfo.h"

#include <dlfcn.h>
#include <AudioToolbox/AudioToolbox.h>
#include <QuartzCore/QuartzCore.h>
#include <UIKit/UIKit.h>

/// Directory of the image (framework or app) this code was linked into.
static NSString* GetContainingImageDirectory()
{
	Dl_info info = {};
	if (dladdr(reinterpret_cast<const void*>(&GetContainingImageDirectory), &info) == 0 || !info.dli_fname)
		return [[NSBundle mainBundle] bundlePath];
	return [[NSString stringWithUTF8String:info.dli_fname] stringByDeletingLastPathComponent];
}

// MARK: - Metal Layers

// The host view's backing layer must already be a CAMetalLayer (+layerClass); iOS views cannot swap layers.
bool CocoaTools::CreateMetalLayer(WindowInfo* wi)
{
	if (![NSThread isMainThread])
	{
		bool ret;
		dispatch_sync(dispatch_get_main_queue(), [&ret, wi]{ ret = CreateMetalLayer(wi); });
		return ret;
	}

	UIView* view = (__bridge UIView*)wi->window_handle;
	if (![view.layer isKindOfClass:[CAMetalLayer class]])
	{
		Console.Error("Host view is not backed by a CAMetalLayer.");
		return false;
	}

	wi->surface_handle = (__bridge_retained void*)view.layer;
	return true;
}

void CocoaTools::DestroyMetalLayer(WindowInfo* wi)
{
	if (!wi->surface_handle)
		return;
	(void)(__bridge_transfer CAMetalLayer*)wi->surface_handle;
	wi->surface_handle = nullptr;
}

std::optional<float> CocoaTools::GetViewRefreshRate(const WindowInfo& wi)
{
	if (![NSThread isMainThread])
	{
		std::optional<float> ret;
		dispatch_sync(dispatch_get_main_queue(), [&ret, wi]{ ret = GetViewRefreshRate(wi); });
		return ret;
	}

	UIView* const view = (__bridge UIView*)wi.window_handle;
	UIScreen* screen = view.window.windowScene.screen ?: [UIScreen mainScreen];
	if (!screen || screen.maximumFramesPerSecond <= 0)
		return std::nullopt;
	return static_cast<float>(screen.maximumFramesPerSecond);
}

// MARK: - Desktop-only helpers

void CocoaTools::MarkHelpMenu(void* menu)
{
}

std::optional<std::string> CocoaTools::MoveToTrash(std::string_view file)
{
	return std::nullopt;
}

bool CocoaTools::DelayedLaunch(std::string_view file)
{
	return false;
}

bool CocoaTools::ShowInFinder(std::string_view file)
{
	return false;
}

// MARK: - Sound playback

bool Common::PlaySoundAsync(const char* path)
{
	NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
	SystemSoundID sound_id = 0;
	if (AudioServicesCreateSystemSoundID((__bridge CFURLRef)url, &sound_id) != kAudioServicesNoError)
		return false;
	AudioServicesPlaySystemSoundWithCompletion(sound_id, ^{
		AudioServicesDisposeSystemSoundID(sound_id);
	});
	return true;
}

// MARK: - Paths

std::optional<std::string> CocoaTools::GetBundlePath()
{
	@autoreleasepool {
		return std::string([GetContainingImageDirectory() fileSystemRepresentation]);
	}
}

std::optional<std::string> CocoaTools::GetNonTranslocatedBundlePath()
{
	return GetBundlePath();
}

// Bundle data lives in PCSX2Resources. A directory named "resources" is treated as the
// framework Resources directory on a case-insensitive volume, and codesign then refuses to seal Info.plist.
std::optional<std::string> CocoaTools::GetResourcePath()
{
	@autoreleasepool {
		NSString* rsrc = [GetContainingImageDirectory() stringByAppendingPathComponent:@"PCSX2Resources"];
		return std::string([rsrc fileSystemRepresentation]);
	}
}

// MARK: - GSRunner

void* CocoaTools::CreateWindow(std::string_view title, u32 width, u32 height)
{
	return nullptr;
}

void CocoaTools::DestroyWindow(void* window)
{
}

void CocoaTools::GetWindowInfoFromWindow(WindowInfo* wi, void* window)
{
	wi->type = WindowInfo::Type::Surfaceless;
}

void CocoaTools::RunCocoaEventLoop(bool forever)
{
}

void CocoaTools::StopMainThreadEventLoop()
{
}
