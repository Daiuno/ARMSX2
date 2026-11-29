// SPDX-FileCopyrightText: 2002-2026 PCSX2 Dev Team
// SPDX-License-Identifier: GPL-3.0+

#if ! __has_feature(objc_arc)
	#error "Compile this with -fobjc-arc"
#endif

#import "PCSX2/PCSX2Core.h"

#import <QuartzCore/QuartzCore.h>

#include "IOSAudioStream.h"

#include "common/Assertions.h"
#include "common/CocoaTools.h"
#include "common/Console.h"
#include "common/Error.h"
#include "common/FileSystem.h"
#include "common/HostSys.h"
#include "common/MemorySettingsInterface.h"
#include "common/Path.h"
#include "common/ProgressCallback.h"
#include "common/SmallString.h"
#include "common/StringUtil.h"
#include "common/Threading.h"
#include "common/WindowInfo.h"

#include "Achievements.h"
#include "Config.h"
#include "rc_client.h"
#include "GS.h"
#include "GS/GS.h"
#include "CDVD/CDVD.h"
#include "Elfheader.h"
#include "Host.h"
#include "ImGui/FullscreenUI.h"
#include "ImGui/ImGuiFullscreen.h"
#include "ImGui/ImGuiManager.h"
#include "Input/InputManager.h"
#include "MTGS.h"
#include "SIO/Pad/Pad.h"
#include "SIO/Pad/PadDualshock2.h"
#include "VMManager.h"

#include <pthread/qos.h>

#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

static NSString* const PCSX2ErrorDomain = @"PCSX2ErrorDomain";

static constexpr u32 PAD_PORTS = 2;
static constexpr u32 PAD_BINDS = PadDualshock2::Inputs::LENGTH;
static constexpr u64 CPU_THREAD_STACK_SIZE = 8 * 1024 * 1024;
static constexpr int64_t SAVE_STATE_TIMEOUT_NS = 20 * NSEC_PER_SEC;

// MARK: - Shared state

static MemorySettingsInterface s_settings;
static MemorySettingsInterface s_secrets;
static bool s_settings_initialized = false;

static std::mutex s_achievement_handler_mutex;
static void (^s_achievement_handler)(NSDictionary<NSString*, id>*) = nil;

static std::mutex s_task_mutex;
static std::condition_variable s_task_cv;
static std::deque<std::function<void()>> s_tasks;

static Threading::Thread s_cpu_thread;
static thread_local bool s_is_cpu_thread = false;

static std::mutex s_window_mutex;
static WindowInfo s_window_info;

static std::atomic<float> s_pad_state[PAD_PORTS][PAD_BINDS];
static std::atomic_bool s_pad_dirty{false};
// CPU thread only.
static float s_pad_applied[PAD_PORTS][PAD_BINDS];

static std::atomic<int> s_state{PCSX2StateStopped};
static std::atomic_bool s_boot_error_reported{false};

@interface PCSX2Core ()
- (void)publishState:(PCSX2State)state;
- (void)publishError:(NSString*)message;
- (void)metalViewDidResize:(PCSX2MetalView*)view;
@end

static void PublishState(PCSX2State state)
{
	s_state.store(state, std::memory_order_release);
	[[PCSX2Core sharedInstance] publishState:state];
}

static void PublishError(std::string_view message)
{
	if (message.empty())
		return;
	NSString* text = [[NSString alloc] initWithBytes:message.data() length:message.size() encoding:NSUTF8StringEncoding];
	if (text)
		[[PCSX2Core sharedInstance] publishError:text];
}

// MARK: - CPU thread task queue

static void PushTask(std::function<void()> task)
{
	{
		std::lock_guard lock(s_task_mutex);
		s_tasks.push_back(std::move(task));
	}
	s_task_cv.notify_one();
}

/// Runs queued work on the CPU thread. Tasks may exit execution (fastjmp), so no lock is held while one runs.
static void ProcessTasks()
{
	for (;;)
	{
		std::function<void()> task;
		{
			std::lock_guard lock(s_task_mutex);
			if (s_tasks.empty())
				return;
			task = std::move(s_tasks.front());
			s_tasks.pop_front();
		}
		task();
	}
}

static void WaitForTasks()
{
	std::unique_lock lock(s_task_mutex);
	s_task_cv.wait(lock, []() { return !s_tasks.empty(); });
}

/// Pushes the latest virtual pad values into PCSX2 once per vsync.
static void ApplyPadState()
{
	if (!s_pad_dirty.exchange(false, std::memory_order_acq_rel))
		return;

	for (u32 port = 0; port < PAD_PORTS; port++)
	{
		for (u32 bind = 0; bind < PAD_BINDS; bind++)
		{
			const float value = s_pad_state[port][bind].load(std::memory_order_relaxed);
			if (value == s_pad_applied[port][bind])
				continue;
			s_pad_applied[port][bind] = value;
			Pad::SetControllerState(port, bind, value);
		}
	}
}

static void ResetPadState()
{
	for (u32 port = 0; port < PAD_PORTS; port++)
	{
		for (u32 bind = 0; bind < PAD_BINDS; bind++)
		{
			s_pad_state[port][bind].store(0.0f, std::memory_order_relaxed);
			s_pad_applied[port][bind] = 0.0f;
		}
	}
	s_pad_dirty.store(false, std::memory_order_release);
}

static void RunVMLoop()
{
	for (;;)
	{
		ProcessTasks();
		ApplyPadState();

		const VMState state = VMManager::GetState();
		if (state == VMState::Running)
			VMManager::Execute();
		else if (state == VMState::Paused)
			WaitForTasks();
		else if (state == VMState::Stopping || state == VMState::Shutdown)
			break;
	}
}

static void CPUThreadMain(std::string path)
{
	s_is_cpu_thread = true;
	pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

	if (VMManager::Internal::CPUThreadInitialize())
	{
		VMManager::ApplySettings();

		VMBootParameters params;
		params.filename = std::move(path);

		Error error;
		const VMBootResult result = VMManager::Initialize(params, &error);
		if (result == VMBootResult::StartupSuccess)
		{
			VMManager::SetState(VMState::Running);
			if (EmuConfig.EmulationSpeed.TurboScalar != 1.0f)
				VMManager::SetLimiterMode(LimiterModeType::Turbo);
			RunVMLoop();
			VMManager::Shutdown(false);
		}
		else if (!s_boot_error_reported.load(std::memory_order_acquire))
		{
			PublishError(error.IsValid() ? error.GetDescription() : std::string("Failed to boot the game."));
		}
	}
	else
	{
		PublishError("Failed to initialize the emulation thread.");
	}

	VMManager::Internal::CPUThreadShutdown();

	// Wake anyone still waiting on a task; each task checks HasValidVM() itself.
	ProcessTasks();

	s_is_cpu_thread = false;
	PublishState(PCSX2StateStopped);
}

// MARK: - Settings

static void SetBool(const char* section, const char* key, bool value)
{
	s_settings.SetBoolValue(section, key, value);
}

static void SetInt(const char* section, const char* key, int value)
{
	s_settings.SetIntValue(section, key, value);
}

static void SetString(const char* section, const char* key, const char* value)
{
	s_settings.SetStringValue(section, key, value);
}

// MARK: - PCSX2MetalView

@implementation PCSX2MetalView

+ (Class)layerClass
{
	return [CAMetalLayer class];
}

- (instancetype)initWithFrame:(CGRect)frame
{
	if ((self = [super initWithFrame:frame]))
		[self commonInit];
	return self;
}

- (instancetype)initWithCoder:(NSCoder*)coder
{
	if ((self = [super initWithCoder:coder]))
		[self commonInit];
	return self;
}

- (void)commonInit
{
	self.backgroundColor = [UIColor blackColor];
	self.opaque = YES;
	self.contentScaleFactor = [UIScreen mainScreen].nativeScale;
	CAMetalLayer* layer = (CAMetalLayer*)self.layer;
	layer.opaque = YES;
	layer.framebufferOnly = YES;
}

- (void)didMoveToWindow
{
	[super didMoveToWindow];
	if (UIScreen* screen = self.window.windowScene.screen)
		self.contentScaleFactor = screen.nativeScale;
}

- (void)layoutSubviews
{
	[super layoutSubviews];
	[[PCSX2Core sharedInstance] metalViewDidResize:self];
}

@end

// MARK: - PCSX2Core

@implementation PCSX2Core
{
	PCSX2MetalView* _view;
	std::map<std::pair<std::string, std::string>, std::string> _overrides;
	std::map<std::pair<std::string, std::string>, std::vector<std::string>> _stringLists;
	BOOL _muted;
	float _speedMultiplier;
}

+ (PCSX2Core*)sharedInstance
{
	static PCSX2Core* s_instance;
	static dispatch_once_t once;
	dispatch_once(&once, ^{
		s_instance = [[PCSX2Core alloc] init];
	});
	return s_instance;
}

- (instancetype)init
{
	if ((self = [super init]))
	{
		_dataDirectory = @"";
		_biosDirectory = @"";
		_biosFileName = @"";
		_fastInterpreter = YES;
		_eeCyclePercent = 100;
		_upscaleMultiplier = 1;
		_speedMultiplier = 1.0f;
	}
	return self;
}

- (void)setAchievementEventHandler:(void (^)(NSDictionary<NSString*, id>*))achievementEventHandler
{
	std::lock_guard lock(s_achievement_handler_mutex);
	s_achievement_handler = [achievementEventHandler copy];
}

- (void (^)(NSDictionary<NSString*, id>*))achievementEventHandler
{
	std::lock_guard lock(s_achievement_handler_mutex);
	return s_achievement_handler;
}

- (void)setSettingValue:(NSString*)value section:(NSString*)section key:(NSString*)key
{
	const auto entry = std::make_pair(std::string(section.UTF8String), std::string(key.UTF8String));
	std::string stored;
	const bool has_value = value != nil;
	if (has_value)
	{
		stored = value.UTF8String;
		_overrides[entry] = stored;
	}
	else
	{
		_overrides.erase(entry);
	}
	if (!self.isRunning)
		return;

	PushTask([entry, stored, has_value] {
		{
			auto lock = Host::GetSettingsLock();
			if (has_value)
				s_settings.SetStringValue(entry.first.c_str(), entry.second.c_str(), stored.c_str());
			else
				s_settings.DeleteValue(entry.first.c_str(), entry.second.c_str());
		}
		VMManager::ApplySettings();
	});
}

- (void)setSettingValues:(NSDictionary<NSString*, NSString*>*)values
{
	std::vector<std::tuple<std::string, std::string, std::string>> items;
	for (NSString* storeKey in values)
	{
		NSString* value = values[storeKey];
		NSArray<NSString*>* parts = [storeKey componentsSeparatedByString:@"|"];
		if (parts.count != 2 || value == nil)
			continue;
		const auto entry = std::make_pair(std::string(parts[0].UTF8String), std::string(parts[1].UTF8String));
		const std::string stored(value.UTF8String);
		_overrides[entry] = stored;
		items.emplace_back(entry.first, entry.second, stored);
	}
	if (!self.isRunning || items.empty())
		return;

	PushTask([items] {
		{
			auto lock = Host::GetSettingsLock();
			for (const auto& item : items)
				s_settings.SetStringValue(std::get<0>(item).c_str(), std::get<1>(item).c_str(), std::get<2>(item).c_str());
		}
		VMManager::ApplySettings();
	});
}

- (void)applyCheatsEnabled:(BOOL)enabled names:(NSArray<NSString*>*)names
{
	const auto enable_entry = std::make_pair(std::string("EmuCore"), std::string("EnableCheats"));
	const std::string flag = enabled ? "true" : "false";
	_overrides[enable_entry] = flag;

	std::vector<std::string> items;
	for (NSString* name in names)
	{
		if (name.length > 0)
			items.emplace_back(name.UTF8String);
	}
	const auto list_entry = std::make_pair(std::string("Cheats"), std::string("Enable"));
	_stringLists[list_entry] = items;

	if (!self.isRunning)
		return;

	PushTask([enable_entry, flag, list_entry, items] {
		{
			auto lock = Host::GetSettingsLock();
			s_settings.SetStringValue(enable_entry.first.c_str(), enable_entry.second.c_str(), flag.c_str());
			s_settings.SetStringList(list_entry.first.c_str(), list_entry.second.c_str(), items);
		}
		VMManager::ApplySettings();
		VMManager::ReloadPatches(true, true, false, false);
	});
}

- (uint32_t)gameCRCForPath:(NSString*)path
{
	if (path.length == 0)
		return 0;
	// Opening the disc replaces the live CDVD source, so a running VM only reports the ELF already booted.
	if (self.isRunning)
	{
		const std::string running = VMManager::GetDiscPath();
		const char* filesystem_path = path.fileSystemRepresentation;
		const bool same_game = running == path.UTF8String || (filesystem_path && running == filesystem_path);
		if (!same_game)
			return 0;
		return VMManager::GetCurrentCRC();
	}

	const char* filesystem_path = path.fileSystemRepresentation;
	if (!filesystem_path)
		return 0;
	const std::string cpp_path(filesystem_path);

	Error error;
	CDVD = &CDVDapi_Iso;
	if (CDVD->open(cpp_path, &error))
	{
		std::string serial;
		u32 crc = 0;
		DoCDVDdetectDiskType();
		cdvdGetDiscInfo(&serial, nullptr, nullptr, nullptr, &crc, nullptr);
		DoCDVDclose();
		if (crc != 0)
			return crc;
	}

	u32 elf_crc = 0;
	if (ElfObject::ReadAndGetCRC(cpp_path.c_str(), &elf_crc, nullptr))
		return elf_crc;
	return 0;
}

- (PCSX2State)state
{
	return static_cast<PCSX2State>(s_state.load(std::memory_order_acquire));
}

- (BOOL)isRunning
{
	const PCSX2State state = self.state;
	return state == PCSX2StateRunning || state == PCSX2StatePaused;
}

- (BOOL)isPaused
{
	return self.state == PCSX2StatePaused;
}

- (void)publishState:(PCSX2State)state
{
	dispatch_async(dispatch_get_main_queue(), ^{
		if (self.stateHandler)
			self.stateHandler(state);
	});
}

- (void)publishError:(NSString*)message
{
	dispatch_async(dispatch_get_main_queue(), ^{
		if (self.errorHandler)
			self.errorHandler(message);
	});
}

/// Snapshot of the view geometry in pixels; read by the GS thread when it acquires the window.
static void StoreWindowInfo(PCSX2MetalView* view)
{
	const CGFloat scale = view.contentScaleFactor;
	const CGSize size = view.bounds.size;
	UIScreen* screen = view.window.windowScene.screen ?: [UIScreen mainScreen];

	std::lock_guard lock(s_window_mutex);
	s_window_info.type = WindowInfo::Type::MacOS;
	s_window_info.window_handle = (__bridge void*)view;
	s_window_info.surface_width = static_cast<u32>(std::max<CGFloat>(1.0, std::round(size.width * scale)));
	s_window_info.surface_height = static_cast<u32>(std::max<CGFloat>(1.0, std::round(size.height * scale)));
	s_window_info.surface_scale = static_cast<float>(scale);
	s_window_info.surface_refresh_rate = static_cast<float>(screen.maximumFramesPerSecond);
}

- (void)metalViewDidResize:(PCSX2MetalView*)view
{
	if (view != _view)
		return;

	StoreWindowInfo(view);
	if (!self.isRunning)
		return;

	u32 width, height;
	float scale;
	{
		std::lock_guard lock(s_window_mutex);
		width = s_window_info.surface_width;
		height = s_window_info.surface_height;
		scale = s_window_info.surface_scale;
	}
	PushTask([width, height, scale]() {
		if (VMManager::HasValidVM())
			MTGS::ResizeDisplayWindow(width, height, scale);
	});
}

// MARK: Lifecycle

- (BOOL)prepareSettings:(NSError**)error
{
	NSFileManager* fm = [NSFileManager defaultManager];
	if (_dataDirectory.length == 0 || ![fm createDirectoryAtPath:_dataDirectory withIntermediateDirectories:YES attributes:nil error:error])
	{
		if (error && !*error)
			*error = [NSError errorWithDomain:PCSX2ErrorDomain code:1 userInfo:@{NSLocalizedDescriptionKey: @"The data directory is not set."}];
		return NO;
	}

	if (!s_settings_initialized)
	{
		if (const auto bundle = CocoaTools::GetBundlePath())
			EmuFolders::AppRoot = *bundle;
		if (!EmuFolders::SetResourcesDirectory())
		{
			if (error)
				*error = [NSError errorWithDomain:PCSX2ErrorDomain code:2 userInfo:@{NSLocalizedDescriptionKey: @"PCSX2 resources are missing."}];
			return NO;
		}

		const std::string font_path = EmuFolders::GetOverridableResourcePath("fonts" FS_OSPATH_SEPARATOR_STR "Roboto-Regular.ttf");
		const std::span<const u8> font_data = FileSystem::MapBinaryFileForRead(font_path.c_str());
		if (font_data.empty())
		{
			if (error)
				*error = [NSError errorWithDomain:PCSX2ErrorDomain code:3 userInfo:@{NSLocalizedDescriptionKey: @"PCSX2 fonts are missing."}];
			return NO;
		}

		ImGuiManager::FontInfo font = {};
		font.data = font_data;
		font.face_name = nullptr;
		font.is_emoji_font = false;
		ImGuiManager::SetFonts({font});

		Host::Internal::SetBaseSettingsLayer(&s_settings);
		// Login stores the API token here. Memory only; AchievementsUser remains the source of truth.
		Host::Internal::SetSecretsSettingsLayer(&s_secrets);
		VMManager::SetDefaultSettings(s_settings, true, true, true, true, true);
		s_settings_initialized = true;
	}

	EmuFolders::DataRoot = _dataDirectory.fileSystemRepresentation;
	EmuFolders::Settings = Path::Combine(EmuFolders::DataRoot, "inis");

	const bool jit = _jitAvailable;
	HostSys::SetJITAvailable(jit);

	auto lock = Host::GetSettingsLock();

	SetString("Folders", "Bios", _biosDirectory.length ? _biosDirectory.fileSystemRepresentation : "bios");
	SetString("Filenames", "BIOS", _biosFileName.UTF8String);

	// There are no arm64 EE/IOP/VU recompilers yet, and these flags still switch fastmem and
	// recompiler-only code paths. A future JIT backend hooks in here; JIT memory already gates VIF/GS JITs.
	SetBool("EmuCore/CPU/Recompiler", "EnableEE", false);
	SetBool("EmuCore/CPU/Recompiler", "EnableIOP", false);
	SetBool("EmuCore/CPU/Recompiler", "EnableVU0", false);
	SetBool("EmuCore/CPU/Recompiler", "EnableVU1", false);
	SetBool("EmuCore/CPU/Recompiler", "EnableFastmem", false);
	SetBool("EmuCore/CPU/Recompiler", "EnableEECache", false);
	SetBool("EmuCore/CPU/Recompiler", "EnableEEOpt", _fastInterpreter);

	SetInt("EmuCore/Speedhacks", "EECycleRate", static_cast<int>(_eeCycleRate));
	SetInt("EmuCore/Speedhacks", "EECycleSkip", static_cast<int>(_eeCycleSkip));
	SetInt("EmuCore/Speedhacks", "EECyclePercent",
		static_cast<int>(std::clamp<NSInteger>(_eeCyclePercent, Pcsx2Config::SpeedhackOptions::MIN_EE_CYCLE_PERCENT,
			Pcsx2Config::SpeedhackOptions::MAX_EE_CYCLE_PERCENT)));
	SetBool("EmuCore/Speedhacks", "vuThread", [NSProcessInfo processInfo].activeProcessorCount >= 4);

	SetBool("EmuCore", "EnableFastBoot", true);
	SetBool("EmuCore", "EnableWideScreenPatches", _widescreenPatches);
	SetBool("EmuCore", "EnableDiscordPresence", false);
	SetBool("EmuCore", "EnablePINE", false);
	SetBool("EmuCore", "InhibitScreensaver", false);
	SetBool("EmuCore", "SaveStateOnShutdown", false);
	SetBool("EmuCore", "WarnAboutUnsafeSettings", false);

	SetInt("EmuCore/GS", "Renderer", static_cast<int>(GSRendererType::Metal));
	SetInt("EmuCore/GS", "upscale_multiplier", static_cast<int>(std::max<NSInteger>(1, _upscaleMultiplier)));
	SetString("EmuCore/GS", "AspectRatio", Pcsx2Config::GSOptions::AspectRatioNames[static_cast<int>(AspectRatioType::Stretch)]);
	SetString("EmuCore/GS", "FMVAspectRatioSwitch", Pcsx2Config::GSOptions::FMVAspectRatioSwitchNames[static_cast<int>(FMVAspectRatioSwitchType::Off)]);
	SetBool("EmuCore/GS", "VsyncEnable", false);
	SetBool("EmuCore/GS", "OsdShowIndicators", false);
	SetBool("EmuCore/GS", "OsdShowSettings", false);
	SetBool("EmuCore/GS", "OsdShowInputs", false);
	SetInt("EmuCore/GS", "OsdMessagesPos", static_cast<int>(OsdOverlayPos::None));
	SetInt("EmuCore/GS", "OsdPerformancePos", static_cast<int>(OsdOverlayPos::None));

	SetString("SPU2/Output", "Backend", "Cubeb");

	SetString("Pad1", "Type", "DualShock2");
	SetString("Pad2", "Type", "DualShock2");
	SetBool("InputSources", "SDL", false);
	s_settings.ClearSection("Hotkeys");

	SetBool("Achievements", "Enabled", false);
	SetBool("Logging", "EnableSystemConsole", true);
	SetBool("Logging", "EnableFileLogging", false);

	s_settings.SetFloatValue("Framerate", "TurboScalar", _speedMultiplier);

	for (const auto& [entry, value] : _overrides)
		s_settings.SetStringValue(entry.first.c_str(), entry.second.c_str(), value.c_str());
	for (const auto& [entry, items] : _stringLists)
		s_settings.SetStringList(entry.first.c_str(), entry.second.c_str(), items);

	lock.unlock();

	VMManager::Internal::LoadStartupSettings();
	return YES;
}

- (BOOL)startWithGamePath:(NSString*)path view:(PCSX2MetalView*)view error:(NSError**)error
{
	pxAssertRel([NSThread isMainThread], "PCSX2Core must be started from the main thread");

	if (self.state != PCSX2StateStopped || s_cpu_thread.Joinable())
	{
		if (error)
			*error = [NSError errorWithDomain:PCSX2ErrorDomain code:4 userInfo:@{NSLocalizedDescriptionKey: @"A game is already running."}];
		return NO;
	}

	if (![[NSFileManager defaultManager] fileExistsAtPath:path])
	{
		if (error)
			*error = [NSError errorWithDomain:PCSX2ErrorDomain code:5 userInfo:@{NSLocalizedDescriptionKey: @"The game file does not exist."}];
		return NO;
	}

	if (![self prepareSettings:error])
		return NO;

	_view = view;
	StoreWindowInfo(view);
	ResetPadState();
	IOSAudio::SetMuted(_muted);
	s_boot_error_reported.store(false, std::memory_order_release);
	{
		std::lock_guard lock(s_task_mutex);
		s_tasks.clear();
	}

	PublishState(PCSX2StateStarting);

	s_cpu_thread.SetStackSize(CPU_THREAD_STACK_SIZE);
	if (!s_cpu_thread.Start([game = std::string(path.fileSystemRepresentation)]() { CPUThreadMain(game); }))
	{
		PublishState(PCSX2StateStopped);
		if (error)
			*error = [NSError errorWithDomain:PCSX2ErrorDomain code:6 userInfo:@{NSLocalizedDescriptionKey: @"Failed to create the emulation thread."}];
		return NO;
	}

	return YES;
}

- (void)stop
{
	if (!s_cpu_thread.Joinable())
		return;

	if (self.state != PCSX2StateStopped)
		s_state.store(PCSX2StateStopping, std::memory_order_release);

	PushTask([]() {
		if (VMManager::HasValidVM())
			VMManager::SetState(VMState::Stopping);
	});
	s_cpu_thread.Join();
	_view = nil;
}

- (void)pause
{
	if (!self.isRunning)
		return;
	PushTask([]() {
		if (VMManager::HasValidVM())
			VMManager::SetPaused(true);
	});
}

- (void)resume
{
	if (!self.isRunning)
		return;
	PushTask([]() {
		if (VMManager::HasValidVM())
			VMManager::SetPaused(false);
	});
}

- (void)reset
{
	if (!self.isRunning)
		return;
	PushTask([]() {
		if (VMManager::HasValidVM())
			VMManager::Reset();
	});
}

// MARK: Save states

/// Runs `body` on the CPU thread and waits for its result. Returns NO on timeout.
- (BOOL)runBlocking:(std::function<bool()>)body
{
	if (!self.isRunning)
		return NO;
	if (s_is_cpu_thread)
		return body();

	auto result = std::make_shared<std::atomic_bool>(false);
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	PushTask([body = std::move(body), result, done]() {
		result->store(body(), std::memory_order_release);
		dispatch_semaphore_signal(done);
	});

	if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, SAVE_STATE_TIMEOUT_NS)) != 0)
	{
		Console.Error("PCSX2Core: timed out waiting for the CPU thread.");
		return NO;
	}
	return result->load(std::memory_order_acquire);
}

- (BOOL)saveStateToPath:(NSString*)path
{
	std::string filename(path.fileSystemRepresentation);
	return [self runBlocking:[filename]() {
		if (!VMManager::HasValidVM())
			return false;
		// Load is already rejected while hardcore is active. Refuse the write too, so a later softcore session cannot restore it.
		if (Achievements::IsHardcoreModeActive())
			return false;

		bool success = true;
		VMManager::SaveState(filename.c_str(), false, false, [&success](const std::string& message) {
			Console.ErrorFmt("Save state failed: {}", message);
			success = false;
		});
		return success && FileSystem::FileExists(filename.c_str());
	}];
}

- (BOOL)loadStateFromPath:(NSString*)path
{
	std::string filename(path.fileSystemRepresentation);
	return [self runBlocking:[filename]() {
		if (!VMManager::HasValidVM())
			return false;

		Error error;
		if (!VMManager::LoadState(filename.c_str(), &error))
		{
			Console.ErrorFmt("Load state failed: {}", error.GetDescription());
			return false;
		}
		return true;
	}];
}

// MARK: Input

- (void)setButton:(PCSX2Button)button pressed:(BOOL)pressed port:(NSInteger)port
{
	if (port < 0 || port >= static_cast<NSInteger>(PAD_PORTS) || button < 0 || button > PCSX2ButtonAnalog)
		return;
	s_pad_state[port][button].store(pressed ? 1.0f : 0.0f, std::memory_order_relaxed);
	s_pad_dirty.store(true, std::memory_order_release);
}

static void StoreStick(NSInteger port, float x, float y, u32 up, u32 right, u32 down, u32 left)
{
	if (port < 0 || port >= static_cast<NSInteger>(PAD_PORTS))
		return;
	x = std::clamp(x, -1.0f, 1.0f);
	y = std::clamp(y, -1.0f, 1.0f);
	s_pad_state[port][up].store(std::max(y, 0.0f), std::memory_order_relaxed);
	s_pad_state[port][down].store(std::max(-y, 0.0f), std::memory_order_relaxed);
	s_pad_state[port][right].store(std::max(x, 0.0f), std::memory_order_relaxed);
	s_pad_state[port][left].store(std::max(-x, 0.0f), std::memory_order_relaxed);
	s_pad_dirty.store(true, std::memory_order_release);
}

- (void)setLeftStickX:(float)x y:(float)y port:(NSInteger)port
{
	StoreStick(port, x, y, PadDualshock2::Inputs::PAD_L_UP, PadDualshock2::Inputs::PAD_L_RIGHT,
		PadDualshock2::Inputs::PAD_L_DOWN, PadDualshock2::Inputs::PAD_L_LEFT);
}

- (void)setRightStickX:(float)x y:(float)y port:(NSInteger)port
{
	StoreStick(port, x, y, PadDualshock2::Inputs::PAD_R_UP, PadDualshock2::Inputs::PAD_R_RIGHT,
		PadDualshock2::Inputs::PAD_R_DOWN, PadDualshock2::Inputs::PAD_R_LEFT);
}

// MARK: Audio / speed

- (BOOL)isMuted
{
	return _muted;
}

- (void)setMuted:(BOOL)muted
{
	_muted = muted;
	IOSAudio::SetMuted(muted);
}

- (float)speedMultiplier
{
	return _speedMultiplier;
}

- (void)setSpeedMultiplier:(float)speedMultiplier
{
	const float scalar = std::clamp(speedMultiplier, 0.05f, 10.0f);
	_speedMultiplier = scalar;
	if (!self.isRunning)
		return;

	PushTask([scalar]() {
		if (!VMManager::HasValidVM())
			return;
		{
			auto lock = Host::GetSettingsLock();
			s_settings.SetFloatValue("Framerate", "TurboScalar", scalar);
		}
		EmuConfig.EmulationSpeed.TurboScalar = scalar;
		VMManager::SetLimiterMode(scalar == 1.0f ? LimiterModeType::Nominal : LimiterModeType::Turbo);
		VMManager::UpdateTargetSpeed();
	});
}

@end

// MARK: - Host interface

void Host::CommitBaseSettingChanges()
{
}

void Host::LoadSettings(SettingsInterface& si, std::unique_lock<std::mutex>& lock)
{
}

void Host::CheckForSettingsChanges(const Pcsx2Config& old_config)
{
}

bool Host::RequestResetSettings(bool folders, bool core, bool controllers, bool hotkeys, bool ui)
{
	return false;
}

void Host::SetDefaultUISettings(SettingsInterface& si)
{
}

bool Host::LocaleCircleConfirm()
{
	return false;
}

std::unique_ptr<ProgressCallback> Host::CreateHostProgressCallback()
{
	return ProgressCallback::CreateNullProgressCallback();
}

void Host::ReportInfoAsync(const std::string_view title, const std::string_view message)
{
	if (!message.empty())
		INFO_LOG("ReportInfoAsync: {}: {}", title, message);
}

void Host::ReportErrorAsync(const std::string_view title, const std::string_view message)
{
	if (message.empty())
		return;

	ERROR_LOG("ReportErrorAsync: {}: {}", title, message);
	if (s_state.load(std::memory_order_acquire) == PCSX2StateStarting)
		s_boot_error_reported.store(true, std::memory_order_release);
	PublishError(message);
}

void Host::OpenURL(const std::string_view url)
{
}

bool Host::CopyTextToClipboard(const std::string_view text)
{
	return false;
}

std::string Host::GetTextFromClipboard()
{
	return {};
}

void Host::BeginTextInput()
{
}

void Host::EndTextInput()
{
}

std::optional<WindowInfo> Host::GetTopLevelWindowInfo()
{
	std::lock_guard lock(s_window_mutex);
	return s_window_info;
}

void Host::OnInputDeviceConnected(const std::string_view identifier, const std::string_view device_name)
{
}

void Host::OnInputDeviceDisconnected(const InputBindingKey key, const std::string_view identifier)
{
}

void Host::SetMouseMode(bool relative_mode, bool hide_cursor)
{
}

void Host::SetMouseLock(bool state)
{
}

std::optional<WindowInfo> Host::AcquireRenderWindow(bool recreate_window)
{
	// Called on the GS thread when the device opens. Stay below the EE thread so the
	// saturated interpreter keeps a performance core.
	pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);

	std::lock_guard lock(s_window_mutex);
	if (!s_window_info.window_handle)
		return std::nullopt;
	return s_window_info;
}

void Host::ReleaseRenderWindow()
{
}

void Host::BeginPresentFrame()
{
}

void Host::RequestResizeHostDisplay(s32 width, s32 height)
{
}

void Host::OnVMStarting()
{
}

void Host::OnVMStarted()
{
	PublishState(PCSX2StateRunning);
}

void Host::OnVMDestroyed()
{
	s_state.store(PCSX2StateStopping, std::memory_order_release);
}

void Host::OnVMPaused()
{
	PublishState(PCSX2StatePaused);
}

void Host::OnVMResumed()
{
	PublishState(PCSX2StateRunning);
}

void Host::OnGameChanged(const std::string& title, const std::string& elf_override, const std::string& disc_path,
	const std::string& disc_serial, u32 disc_crc, u32 current_crc)
{
}

void Host::OnPerformanceMetricsUpdated()
{
}

void Host::OnSaveStateLoading(const std::string_view filename)
{
}

void Host::OnSaveStateLoaded(const std::string_view filename, bool was_successful)
{
}

void Host::OnSaveStateSaved(const std::string_view filename)
{
}

void Host::RunOnCPUThread(std::function<void()> function, bool block /* = false */)
{
	if (s_is_cpu_thread)
	{
		function();
		return;
	}

	if (!block)
	{
		PushTask(std::move(function));
		return;
	}

	auto done = std::make_shared<std::pair<std::mutex, std::condition_variable>>();
	auto finished = std::make_shared<bool>(false);
	PushTask([function = std::move(function), done, finished]() {
		function();
		std::lock_guard lock(done->first);
		*finished = true;
		done->second.notify_one();
	});

	std::unique_lock lock(done->first);
	done->second.wait(lock, [&finished]() { return *finished; });
}

void Host::RefreshGameListAsync(bool invalidate_cache)
{
}

void Host::CancelGameListRefresh()
{
}

void Host::OnGameListFavoriteChanged(const std::string& path)
{
}

void Host::OnGameSettingsChanged(const std::string& path)
{
}

bool Host::IsFullscreen()
{
	return false;
}

void Host::SetFullscreen(bool enabled)
{
}

void Host::OnCaptureStarted(const std::string& filename)
{
}

void Host::OnCaptureStopped()
{
}

void Host::RequestExitApplication(bool allow_confirm)
{
}

void Host::RequestExitBigPicture()
{
}

void Host::RequestVMShutdown(bool allow_confirm, bool allow_save_state, bool default_save_state)
{
	Host::RunOnCPUThread([]() {
		if (VMManager::HasValidVM())
			VMManager::SetState(VMState::Stopping);
	});
}

std::string Host::GetHTTPUserAgent()
{
	NSString* version = [[NSBundle mainBundle] objectForInfoDictionaryKey:@"CFBundleShortVersionString"];
	if (version.length == 0)
		version = @"0";
	const NSOperatingSystemVersion os = [[NSProcessInfo processInfo] operatingSystemVersion];
	NSString* agent = [NSString stringWithFormat:@"ManicEMU/%@ (iOS %ld.%ld)", version, (long)os.majorVersion, (long)os.minorVersion];
	return std::string(agent.UTF8String);
}

static NSString* AchievementUTF8(const char* text)
{
	if (!text)
		return nil;
	return [NSString stringWithUTF8String:text];
}

static void SetAchievementString(NSMutableDictionary* payload, NSString* key, const char* text)
{
	if (NSString* value = AchievementUTF8(text))
		payload[key] = value;
}

static BOOL AchievementBadgeIsPlaceholder(const rc_client_achievement_t* achievement)
{
	return achievement && std::strcmp(achievement->badge_name, "00000") == 0;
}

static void FillAchievementPayload(NSMutableDictionary* payload, const rc_client_achievement_t* achievement)
{
	if (!achievement)
		return;

	SetAchievementString(payload, @"title", achievement->title);
	SetAchievementString(payload, @"description", achievement->description);
	payload[@"badgeName"] = [NSString stringWithUTF8String:achievement->badge_name] ?: @"";
	payload[@"measuredProgress"] = [NSString stringWithUTF8String:achievement->measured_progress] ?: @"";
	payload[@"measuredPercent"] = @(achievement->measured_percent);
	payload[@"id"] = @(achievement->id);
	payload[@"points"] = @(achievement->points);
	if (achievement->unlock_time)
		payload[@"unlockTime"] = @(static_cast<double>(achievement->unlock_time));
	payload[@"state"] = @(achievement->state);
	payload[@"bucket"] = @(achievement->bucket);
	payload[@"unlocked"] = @(achievement->unlocked != 0);
	payload[@"rarity"] = @(achievement->rarity);
	payload[@"rarityHardcore"] = @(achievement->rarity_hardcore);
	payload[@"type"] = @(achievement->type);

	char url[256];
	if (rc_client_achievement_get_image_url(achievement, RC_CLIENT_ACHIEVEMENT_STATE_UNLOCKED, url, sizeof(url)) == RC_OK)
	{
		SetAchievementString(payload, @"unlockedBadgeUrl", url);
		SetAchievementString(payload, @"activeBadgeUrl", url);
	}
}

static void DeliverAchievementEvent(NSDictionary<NSString*, id>* event)
{
	if (!event)
		return;

	void (^handler)(NSDictionary<NSString*, id>*) = nil;
	{
		std::lock_guard lock(s_achievement_handler_mutex);
		handler = s_achievement_handler;
	}
	if (!handler)
		return;

	dispatch_async(dispatch_get_main_queue(), ^{
		handler(event);
	});
}

static NSDictionary<NSString*, id>* AchievementEventPayload(const rc_client_event_t* event)
{
	NSMutableDictionary* payload = [NSMutableDictionary dictionary];
	switch (event->type)
	{
		case RC_CLIENT_EVENT_ACHIEVEMENT_TRIGGERED:
			if (!event->achievement || AchievementBadgeIsPlaceholder(event->achievement))
				return nil;
			payload[@"kind"] = @"unlock";
			FillAchievementPayload(payload, event->achievement);
			break;

		case RC_CLIENT_EVENT_ACHIEVEMENT_PROGRESS_INDICATOR_SHOW:
		case RC_CLIENT_EVENT_ACHIEVEMENT_PROGRESS_INDICATOR_UPDATE:
			if (!event->achievement || AchievementBadgeIsPlaceholder(event->achievement))
				return nil;
			payload[@"kind"] = event->type == RC_CLIENT_EVENT_ACHIEVEMENT_PROGRESS_INDICATOR_SHOW ? @"progressShow" : @"progressUpdate";
			payload[@"show"] = @YES;
			FillAchievementPayload(payload, event->achievement);
			break;

		case RC_CLIENT_EVENT_ACHIEVEMENT_PROGRESS_INDICATOR_HIDE:
			payload[@"kind"] = @"progressHide";
			payload[@"show"] = @NO;
			break;

		case RC_CLIENT_EVENT_ACHIEVEMENT_CHALLENGE_INDICATOR_SHOW:
		case RC_CLIENT_EVENT_ACHIEVEMENT_CHALLENGE_INDICATOR_HIDE:
			if (!event->achievement || AchievementBadgeIsPlaceholder(event->achievement))
				return nil;
			payload[@"kind"] = event->type == RC_CLIENT_EVENT_ACHIEVEMENT_CHALLENGE_INDICATOR_SHOW ? @"challengeShow" : @"challengeHide";
			payload[@"show"] = @(event->type == RC_CLIENT_EVENT_ACHIEVEMENT_CHALLENGE_INDICATOR_SHOW);
			FillAchievementPayload(payload, event->achievement);
			break;

		case RC_CLIENT_EVENT_GAME_COMPLETED:
			payload[@"kind"] = @"completion";
			break;

		case RC_CLIENT_EVENT_SERVER_ERROR:
			payload[@"kind"] = @"serverError";
			payload[@"message"] = AchievementUTF8(event->server_error ? event->server_error->error_message : nullptr) ?: @"RetroAchievements Server Error";
			break;

		case RC_CLIENT_EVENT_LEADERBOARD_STARTED:
		case RC_CLIENT_EVENT_LEADERBOARD_FAILED:
		case RC_CLIENT_EVENT_LEADERBOARD_SUBMITTED:
			if (!event->leaderboard)
				return nil;
			payload[@"kind"] = @"leaderboard";
			// The app treats a missing phase as a new attempt, matching the libretro notification.
			if (event->type == RC_CLIENT_EVENT_LEADERBOARD_FAILED)
				payload[@"phase"] = @"failed";
			else if (event->type == RC_CLIENT_EVENT_LEADERBOARD_SUBMITTED)
				payload[@"phase"] = @"submitted";
			else
				payload[@"phase"] = @"started";
			SetAchievementString(payload, @"title", event->leaderboard->title);
			SetAchievementString(payload, @"description", event->leaderboard->description);
			if (event->type == RC_CLIENT_EVENT_LEADERBOARD_SUBMITTED)
				SetAchievementString(payload, @"trackerValue", event->leaderboard->tracker_value);
			break;

		case RC_CLIENT_EVENT_LEADERBOARD_TRACKER_SHOW:
		case RC_CLIENT_EVENT_LEADERBOARD_TRACKER_HIDE:
		case RC_CLIENT_EVENT_LEADERBOARD_TRACKER_UPDATE:
			if (!event->leaderboard_tracker)
				return nil;
			if (event->type == RC_CLIENT_EVENT_LEADERBOARD_TRACKER_HIDE)
				payload[@"kind"] = @"trackerHide";
			else if (event->type == RC_CLIENT_EVENT_LEADERBOARD_TRACKER_UPDATE)
				payload[@"kind"] = @"trackerUpdate";
			else
				payload[@"kind"] = @"trackerShow";
			payload[@"id"] = @(event->leaderboard_tracker->id);
			payload[@"show"] = @(event->type != RC_CLIENT_EVENT_LEADERBOARD_TRACKER_HIDE);
			SetAchievementString(payload, @"display", event->leaderboard_tracker->display);
			break;

		default:
			return nil;
	}
	return payload;
}

void Host::OnAchievementsLoginSuccess(const char* username, u32 points, u32 sc_points, u32 unread_messages)
{
}

void Host::OnAchievementsLoginRequested(Achievements::LoginRequestReason reason)
{
}

void Host::OnAchievementsHardcoreModeChanged(bool enabled)
{
	// Enabling hardcore still requires a reset. Only a live disable needs the app to drop its session flag.
	if (enabled)
		return;

	NSMutableDictionary* payload = [NSMutableDictionary dictionary];
	payload[@"kind"] = @"hardcoreDisabled";
	DeliverAchievementEvent(payload);
}

void Host::OnAchievementsRefreshed()
{
}

void Host::OnAchievementsClientEvent(const rc_client_event_t* event)
{
	if (!event)
		return;
	// Copy strings now. The rcheevos pointers are only valid for this call.
	DeliverAchievementEvent(AchievementEventPayload(event));
}

void Host::OnAchievementsGameLoaded(const std::string& title, const std::string& badge_url, const Achievements::GameSummary& summary)
{
	NSMutableDictionary* payload = [NSMutableDictionary dictionary];
	payload[@"kind"] = @"summary";
	if (!title.empty())
		payload[@"title"] = [NSString stringWithUTF8String:title.c_str()];
	if (!badge_url.empty())
		payload[@"badgeUrl"] = [NSString stringWithUTF8String:badge_url.c_str()];
	payload[@"coreAchievementsNum"] = @(summary.num_core_achievements);
	payload[@"unofficialAchievementsNum"] = @(summary.num_unofficial_achievements);
	payload[@"unlockedAchievementsNum"] = @(summary.num_unlocked_achievements);
	payload[@"unsupportedAchievementsNum"] = @(summary.num_unsupported_achievements);
	payload[@"corePoints"] = @(summary.points_core);
	payload[@"unlockedPoints"] = @(summary.points_unlocked);
	DeliverAchievementEvent(payload);
}

bool Host::InBatchMode()
{
	return false;
}

bool Host::InNoGUIMode()
{
	return true;
}

bool Host::ShouldPreferHostFileSelector()
{
	return false;
}

void Host::OpenHostFileSelectorAsync(std::string_view title, bool select_directory, FileSelectorCallback callback,
	FileSelectorFilters filters, std::string_view initial_directory)
{
	callback(std::string());
}

int Host::LocaleSensitiveCompare(std::string_view lhs, std::string_view rhs)
{
	const int res = std::strncmp(lhs.data(), rhs.data(), std::min(lhs.size(), rhs.size()));
	if (res != 0)
		return res;
	return lhs.size() > rhs.size() ? 1 : (lhs.size() < rhs.size() ? -1 : 0);
}

// Names match PCSX2's default pad bindings and the ImGui host keymap. There is no physical keyboard source on iOS;
// the codes only exist so those bindings parse instead of aborting input setup.
static constexpr const char* kIOSKeyboardNames[] = {
	"Escape", "Tab", "Backspace", "Return", "Enter", "Insert", "Delete", "Pause",
	"Left", "Right", "Up", "Down", "Home", "End", "PageUp", "PageDown",
	"Space", "LeftCtrl", "Control", "LeftShift", "Shift", "LeftAlt", "Alt", "Meta", "Super_L",
	"RightCtrl", "RightShift", "RightAlt", "Super_R", "Menu",
	"0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
	"A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
	"N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
	"F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12",
};

std::optional<u32> InputManager::ConvertHostKeyboardStringToCode(const std::string_view str)
{
	for (u32 i = 0; i < std::size(kIOSKeyboardNames); i++)
	{
		if (str == kIOSKeyboardNames[i])
			return i;
	}
	return std::nullopt;
}

std::optional<std::string> InputManager::ConvertHostKeyboardCodeToString(u32 code)
{
	if (code >= std::size(kIOSKeyboardNames))
		return std::nullopt;
	return std::string(kIOSKeyboardNames[code]);
}

const char* InputManager::ConvertHostKeyboardCodeToIcon(u32 code)
{
	return nullptr;
}

BEGIN_HOTKEY_LIST(g_host_hotkeys)
END_HOTKEY_LIST()

void Host::PumpMessagesOnCPUThread()
{
	ProcessTasks();
	ApplyPadState();
}

s32 Host::Internal::GetTranslatedStringImpl(
	const std::string_view context, const std::string_view msg, char* tbuf, size_t tbuf_space)
{
	if (msg.size() > tbuf_space)
		return -1;
	else if (msg.empty())
		return 0;

	std::memcpy(tbuf, msg.data(), msg.size());
	return static_cast<s32>(msg.size());
}

std::string Host::TranslatePluralToString(const char* context, const char* msg, const char* disambiguation, int count)
{
	const TinyString count_str = TinyString::from_format("{}", count);

	std::string ret(msg);
	for (;;)
	{
		const std::string::size_type pos = ret.find("%n");
		if (pos == std::string::npos)
			break;
		ret.replace(pos, 2, count_str.view());
	}
	return ret;
}
