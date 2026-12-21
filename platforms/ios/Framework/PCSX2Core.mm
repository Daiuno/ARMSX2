// SPDX-License-Identifier: GPL-3.0+

// ARMSX2Core API on top of the ARMSX2 iOS runtime: the persistent VM thread in
// SceneDelegate+VMThread.mm, ARMSX2Bridge and HostImpls.mm. Nothing here runs the core itself.

#if !__has_feature(objc_arc)
#error "Compile this file with -fobjc-arc"
#endif

#import "ARMSX2/PCSX2Core.h"

#import <AVFoundation/AVFoundation.h>
#import <QuartzCore/CAMetalLayer.h>

#include "common/Console.h"
#include "common/Darwin/DarwinMisc.h"
#include "common/Error.h"
#include "common/FileSystem.h"
#include "common/Path.h"
#include "common/MemorySettingsInterface.h"
#include "rc_client.h"
#include "common/WindowInfo.h"

#include "pcsx2/Achievements.h"
#include "pcsx2/Config.h"
#include "pcsx2/GameList.h"
#include "pcsx2/Host.h"
#include "pcsx2/INISettingsInterface.h"
#include "pcsx2/SIO/Pad/Pad.h"
#include "pcsx2/SIO/Pad/PadDualshock2.h"
#include "pcsx2/SPU2/spu2.h"
#include "pcsx2/VMManager.h"

#include "IOSRuntime.h"
#import "ARMSX2Bridge.h"
#import "ARMSX2BridgeKeys.h"
#import "ARMSX2GameView.h"
#import "PCSX2SceneDelegate.h"
#import "SceneDelegateInternal.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

static NSString* const ARMSX2ErrorDomain = @"ARMSX2ErrorDomain";

static constexpr u32 PAD_PORTS = 2;
static constexpr u32 PAD_BINDS = PadDualshock2::Inputs::LENGTH;
static constexpr double STOP_TIMEOUT_SECONDS = 20.0;
static constexpr double SAVE_STATE_TIMEOUT_SECONDS = 20.0;

static std::atomic<int> s_state{ARMSX2StateStopped};
static std::atomic_bool s_muted{false};
static MemorySettingsInterface s_secrets;
static std::atomic<u64> s_achievement_generation{0};

static std::mutex s_window_mutex;
static WindowInfo s_window_info;

static std::atomic<float> s_pad_state[PAD_PORTS][PAD_BINDS];
static std::atomic_bool s_pad_dirty{false};
// CPU thread only.
static float s_pad_applied[PAD_PORTS][PAD_BINDS];

// Set when the VM thread reported a finished session, including boots it rejected before starting the VM.
static std::atomic_bool s_session_ended{false};

static bool s_runtime_initialized = false;
static PCSX2SceneDelegate* s_vm_thread_owner = nil;

// The scene delegate category hosts the VM thread; the framework has no scene, so the class is empty.
@implementation PCSX2SceneDelegate
@end

@interface ARMSX2MetalView ()
@property (nonatomic, readonly) ARMSX2GameView* gameView;
@end

std::atomic<bool> s_loadLastSaveStateOnBoot{false};

// MARK: - Helpers

static void PublishState(ARMSX2State state)
{
	s_state.store(state, std::memory_order_release);
	dispatch_async(dispatch_get_main_queue(), ^{
		ARMSX2Core* core = [ARMSX2Core sharedInstance];
		if (core.stateHandler)
			core.stateHandler(state);
	});
}

static void PublishError(NSString* message)
{
	if (message.length == 0)
		return;
	dispatch_async(dispatch_get_main_queue(), ^{
		ARMSX2Core* core = [ARMSX2Core sharedInstance];
		if (core.errorHandler)
			core.errorHandler(message);
	});
}

static ARMSX2State CurrentState()
{
	return static_cast<ARMSX2State>(s_state.load(std::memory_order_acquire));
}

/// True when the VM thread is parked between sessions, or does not exist.
static bool VMThreadIdle()
{
	std::lock_guard lock(s_vmMutex);
	if (!s_vmThreadCreated)
		return true;
	if (s_requestVMBoot.load() || s_vmThreadActive.load())
		return false;
	// The thread clears a stop request when the session ends; a boot it rejected leaves it set but reports the end.
	return !s_requestVMStop.load() || s_session_ended.load(std::memory_order_acquire);
}

/// Waits for `done`. On the main thread the run loop keeps turning, so GS work that hops to main can finish.
static bool WaitUntil(bool (^done)(void), double timeout_seconds)
{
	const CFAbsoluteTime deadline = CFAbsoluteTimeGetCurrent() + timeout_seconds;
	const bool main_thread = [NSThread isMainThread];
	while (!done())
	{
		if (CFAbsoluteTimeGetCurrent() >= deadline)
			return false;
		if (main_thread)
			CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.002, true);
		else
			std::this_thread::sleep_for(std::chrono::milliseconds(2));
	}
	return true;
}

static void FinishSession()
{
	if (CurrentState() == ARMSX2StateStopped)
		return;
	s_achievement_generation.fetch_add(1);
	{
		auto lock = Host::GetSecretsSettingsLock();
		s_secrets.Clear();
	}
	PublishState(ARMSX2StateStopped);
}

static void ResetPadState()
{
	for (u32 port = 0; port < PAD_PORTS; port++)
	{
		for (u32 bind = 0; bind < PAD_BINDS; bind++)
		{
			s_pad_state[port][bind].store(0.0f, std::memory_order_relaxed);
			s_pad_applied[port][bind] = -1.0f;
		}
	}
	s_pad_dirty.store(true, std::memory_order_release);
}

static void StoreWindowInfo(UIView* view)
{
	UIScreen* screen = view.window.windowScene.screen ?: [UIScreen mainScreen];
	CGFloat scale = screen.nativeScale > 0.0 ? screen.nativeScale : screen.scale;
	if (scale <= 0.0)
		scale = 1.0;
	const CGSize size = view.bounds.size;

	std::lock_guard lock(s_window_mutex);
	s_window_info = {};
	s_window_info.type = WindowInfo::Type::MacOS;
	s_window_info.window_handle = (__bridge void*)view;
	s_window_info.surface_width = static_cast<u32>(std::max<CGFloat>(1.0, std::round(size.width * scale)));
	s_window_info.surface_height = static_cast<u32>(std::max<CGFloat>(1.0, std::round(size.height * scale)));
	s_window_info.surface_scale = static_cast<float>(scale);
	s_window_info.surface_refresh_rate = static_cast<float>(screen.maximumFramesPerSecond);
}

static NSError* MakeError(NSInteger code, NSString* message)
{
	return [NSError errorWithDomain:ARMSX2ErrorDomain code:code userInfo:@{NSLocalizedDescriptionKey: message}];
}

/// Folder layout of the ARMSX2 app (AppDelegate.mm), rooted at the host's data directory.
static void SetupFolders(const std::string& data_root)
{
	EmuFolders::DataRoot = data_root;
	EmuFolders::Settings = Path::Combine(data_root, "inis");
	EmuFolders::Bios = Path::Combine(data_root, "bios");
	EmuFolders::Logs = Path::Combine(data_root, "logs");
	EmuFolders::Savestates = Path::Combine(data_root, "sstates");
	EmuFolders::MemoryCards = Path::Combine(data_root, "memcards");
	EmuFolders::Snapshots = Path::Combine(data_root, "snaps");
	EmuFolders::Cheats = Path::Combine(data_root, "cheats");
	EmuFolders::Patches = Path::Combine(data_root, "patches");
	EmuFolders::Cache = Path::Combine(data_root, "cache");
	EmuFolders::Covers = Path::Combine(data_root, "covers");
	EmuFolders::GameSettings = Path::Combine(data_root, "gamesettings");
	EmuFolders::Textures = Path::Combine(data_root, "textures");
	EmuFolders::InputProfiles = Path::Combine(data_root, "inputprofiles");
	EmuFolders::UserResources = Path::Combine(data_root, "resources");

	for (const std::string* dir : {&EmuFolders::Settings, &EmuFolders::Logs, &EmuFolders::Savestates,
			 &EmuFolders::MemoryCards, &EmuFolders::Snapshots, &EmuFolders::Cheats, &EmuFolders::Patches,
			 &EmuFolders::Cache, &EmuFolders::Covers, &EmuFolders::GameSettings, &EmuFolders::Textures,
			 &EmuFolders::InputProfiles, &EmuFolders::UserResources})
	{
		FileSystem::EnsureDirectoryExists(dir->c_str(), true);
	}
}

/// One-time process setup that the ARMSX2 app does in its app and scene delegates.
static bool InitializeRuntime(NSString* data_directory, NSError** error)
{
	NSFileManager* fm = [NSFileManager defaultManager];
	if (data_directory.length == 0 ||
		![fm createDirectoryAtPath:data_directory withIntermediateDirectories:YES attributes:nil error:error])
	{
		if (error && !*error)
			*error = MakeError(1, @"The data directory is not set.");
		return false;
	}

	SetupFolders(data_directory.fileSystemRepresentation);
	if (s_runtime_initialized)
		return true;

	NSString* resources = [[NSBundle bundleForClass:[ARMSX2Core class]].bundlePath
		stringByAppendingPathComponent:@"ARMSX2Resources"];
	if (![fm fileExistsAtPath:[resources stringByAppendingPathComponent:@"GameIndex.yaml"]])
	{
		if (error)
			*error = MakeError(2, @"ARMSX2 resources are missing.");
		return false;
	}
	EmuFolders::AppRoot = resources.fileSystemRepresentation;
	EmuFolders::Resources = resources.fileSystemRepresentation;

	const std::string font_path = EmuFolders::GetOverridableResourcePath("fonts/Roboto-Regular.ttf");
	if (!FileSystem::FileExists(font_path.c_str()))
	{
		if (error)
			*error = MakeError(3, @"ARMSX2 fonts are missing.");
		return false;
	}

	NSString* caches = NSSearchPathForDirectoriesInDomains(NSCachesDirectory, NSUserDomainMask, YES).firstObject;
	if (caches.length > 0)
		setenv("XDG_CACHE_HOME", caches.fileSystemRepresentation, 1);

	DarwinMisc::SetJITActivityQuery(&ARMSX2JITWorkerBusy);

	s_settings_interface = new INISettingsInterface(Path::Combine(EmuFolders::Settings, "ARMSX2Core.ini"));
	Host::Internal::SetBaseSettingsLayer(s_settings_interface);
	Host::Internal::SetSecretsSettingsLayer(&s_secrets);

	s_vm_thread_owner = [PCSX2SceneDelegate new];

	// Both arrive on the main queue. A late one from an earlier session must not end a newer boot.
	void (^session_ended)(NSNotification*) = ^(NSNotification* note) {
		if (s_vmThreadActive.load() || s_requestVMBoot.load())
			return;
		s_session_ended.store(true, std::memory_order_release);
		FinishSession();
	};
	[[NSNotificationCenter defaultCenter] addObserverForName:ARMSX2iOSVMDidShutdown object:nil queue:nil usingBlock:session_ended];
	[[NSNotificationCenter defaultCenter] addObserverForName:ARMSX2iOSReturnToMenu object:nil queue:nil usingBlock:session_ended];

	s_runtime_initialized = true;
	return true;
}

/// CPU thread: forwards the host's pad state.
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

// MARK: - Framework host hooks (IOSRuntime.h)

bool ARMSX2FrameworkGetWindowInfo(WindowInfo* wi)
{
	std::lock_guard lock(s_window_mutex);
	if (!s_window_info.window_handle)
		return false;
	*wi = s_window_info;
	return true;
}

void ARMSX2FrameworkOnVMStarted()
{
	// A fresh output stream takes its mute flag from the config, so the host's choice is reapplied each boot.
	SPU2::SetOutputMuted(s_muted.load(std::memory_order_acquire));
	if (CurrentState() == ARMSX2StateStarting)
		PublishState(ARMSX2StateRunning);
}

void ARMSX2FrameworkOnVMPaused()
{
	if (CurrentState() == ARMSX2StateRunning)
		PublishState(ARMSX2StatePaused);
}

void ARMSX2FrameworkOnVMResumed()
{
	const ARMSX2State state = CurrentState();
	if (state == ARMSX2StatePaused || state == ARMSX2StateStarting)
		PublishState(ARMSX2StateRunning);
}

void ARMSX2FrameworkReportError(std::string_view title, std::string_view message)
{
	const std::string_view text = message.empty() ? title : message;
	PublishError([[NSString alloc] initWithBytes:text.data() length:text.size() encoding:NSUTF8StringEncoding]);
}

void ARMSX2FrameworkApplyPadInput()
{
	ApplyPadState();
}

// MARK: - ARMSX2MetalView

@implementation ARMSX2MetalView
{
	ARMSX2GameView* _gameView;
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
	// ARMSX2GameView owns the CAMetalLayer and forwards its own size changes to the GS.
	_gameView = [[ARMSX2GameView alloc] initWithFrame:self.bounds];
	_gameView.autoresizingMask = UIViewAutoresizingFlexibleWidth | UIViewAutoresizingFlexibleHeight;
	_gameView.backgroundColor = [UIColor blackColor];
	_gameView.clipsToBounds = YES;
	((CAMetalLayer*)_gameView.layer).opaque = YES;
	[self addSubview:_gameView];
}

- (ARMSX2GameView*)gameView
{
	return _gameView;
}

- (void)layoutSubviews
{
	[super layoutSubviews];
	_gameView.frame = self.bounds;
	// A device recreated mid-game reacquires the window; keep its size current.
	if (g_gameRenderView == _gameView)
		StoreWindowInfo(_gameView);
}

@end

// MARK: - RetroAchievements

rc_client_t* ARMSX2CurrentAchievementClient();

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
	payload[@"hardcoreUnlocked"] = @((achievement->unlocked & RC_CLIENT_ACHIEVEMENT_UNLOCKED_HARDCORE) != 0);
	payload[@"softcoreUnlocked"] = @((achievement->unlocked & RC_CLIENT_ACHIEVEMENT_UNLOCKED_SOFTCORE) != 0);
	payload[@"isMissable"] = @(achievement->type == RC_CLIENT_ACHIEVEMENT_TYPE_MISSABLE);
	payload[@"isProgression"] = @(achievement->type == RC_CLIENT_ACHIEVEMENT_TYPE_PROGRESSION);
	payload[@"rarity"] = @(achievement->rarity);
	payload[@"rarityHardcore"] = @(achievement->rarity_hardcore);
	payload[@"type"] = @(achievement->type);

	char url[256];
	if (achievement->badge_url && *achievement->badge_url)
		SetAchievementString(payload, @"unlockedBadgeUrl", achievement->badge_url);
	else if (rc_client_achievement_get_image_url(achievement, RC_CLIENT_ACHIEVEMENT_STATE_UNLOCKED, url, sizeof(url)) == RC_OK)
		SetAchievementString(payload, @"unlockedBadgeUrl", url);
	if (achievement->badge_locked_url && *achievement->badge_locked_url)
		SetAchievementString(payload, @"activeBadgeUrl", achievement->badge_locked_url);
	else if (rc_client_achievement_get_image_url(achievement, RC_CLIENT_ACHIEVEMENT_STATE_ACTIVE, url, sizeof(url)) == RC_OK)
		SetAchievementString(payload, @"activeBadgeUrl", url);
}

static void DeliverAchievementEvent(NSDictionary<NSString*, id>* event)
{
	if (!event)
		return;

	const auto generation = s_achievement_generation.load();
	dispatch_async(dispatch_get_main_queue(), ^{
		if (generation != s_achievement_generation.load())
			return;
		auto handler = [ARMSX2Core sharedInstance].achievementEventHandler;
		if (handler)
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
			if (event->server_error)
				SetAchievementString(payload, @"message", event->server_error->error_message);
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

namespace ARMSX2
{
void OnHardcoreDisabled()
{
	DeliverAchievementEvent(@{@"kind": @"hardcoreDisabled"});
}

void OnLoginFailed()
{
	DeliverAchievementEvent(@{@"kind": @"loginFailed"});
}

void OnClientEvent(const rc_client_event_t* event)
{
	// Copy strings before rcheevos releases its event pointers.
	@autoreleasepool {
		DeliverAchievementEvent(AchievementEventPayload(event));
	}
}

void OnGameLoaded(const std::string& title, const std::string& badge_url, const rc_client_user_game_summary_t& summary)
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

} // namespace ARMSX2

// MARK: - ARMSX2Core

@implementation ARMSX2Core
{
	ARMSX2MetalView* _view;
	std::map<std::pair<std::string, std::string>, std::string> _overrides;
	std::map<std::pair<std::string, std::string>, std::vector<std::string>> _stringLists;
	BOOL _muted;
	float _speedMultiplier;
}

+ (ARMSX2Core*)sharedInstance
{
	static ARMSX2Core* s_instance;
	static dispatch_once_t once;
	dispatch_once(&once, ^{
		s_instance = [[ARMSX2Core alloc] init];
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

- (NSDictionary<NSString*, id>*)achievementSnapshot
{
	if (!self.isRunning)
		return nil;
	auto lock = Achievements::GetLock();
	rc_client_t* client = ARMSX2CurrentAchievementClient();
	const auto* game = client ? rc_client_get_game_info(client) : nullptr;
	if (!game || !game->id)
		return nil;

	NSMutableDictionary* result = [NSMutableDictionary dictionary];
	result[@"id"] = @(game->id);
	result[@"console"] = @(game->console_id);
	SetAchievementString(result, @"title", game->title);
	SetAchievementString(result, @"hash", game->hash);
	SetAchievementString(result, @"badgeName", game->badge_name);
	SetAchievementString(result, @"badgeUrl", game->badge_url);

	NSMutableArray* subsets = [NSMutableArray array];
	if (auto* list = rc_client_create_subset_list(client))
	{
		for (u32 i = 0; i < list->num_subsets; ++i)
		{
			const auto* subset = list->subsets[i];
			if (!subset)
				continue;
			NSMutableDictionary* item = [NSMutableDictionary dictionary];
			item[@"id"] = @(subset->id);
			item[@"count"] = @(subset->num_achievements);
			SetAchievementString(item, @"title", subset->title);
			SetAchievementString(item, @"badgeName", subset->badge_name);
			SetAchievementString(item, @"badgeUrl", subset->badge_url);
			[subsets addObject:item];
		}
		rc_client_destroy_subset_list(list);
	}
	result[@"subsets"] = subsets;

	NSMutableArray* items = [NSMutableArray array];
	if (auto* list = rc_client_create_achievement_list(client, RC_CLIENT_ACHIEVEMENT_CATEGORY_CORE_AND_UNOFFICIAL,
			RC_CLIENT_ACHIEVEMENT_LIST_GROUPING_LOCK_STATE))
	{
		for (u32 b = 0; b < list->num_buckets; ++b)
		{
			const auto& bucket = list->buckets[b];
			for (u32 i = 0; i < bucket.num_achievements; ++i)
			{
				const auto* achievement = bucket.achievements[i];
				if (!achievement)
					continue;
				if (achievement->description && std::strstr(achievement->description, "Hardcore unlocks cannot be earned"))
				{
					result[@"notSupportHardcore"] = @YES;
					continue;
				}
				NSMutableDictionary* item = [NSMutableDictionary dictionary];
				item[@"subsetId"] = @(bucket.subset_id);
				FillAchievementPayload(item, achievement);
				[items addObject:item];
			}
		}
		rc_client_destroy_achievement_list(list);
	}
	result[@"achievements"] = items;
	return result;
}

// MARK: Settings

static bool SetAchievementCredential(NSString* section, NSString* key, NSString* value)
{
	if (![section isEqualToString:@"Achievements"] ||
		(![key isEqualToString:@"Token"] && ![key isEqualToString:@"Username"]))
		return false;

	auto lock = Host::GetSecretsSettingsLock();
	if (value.length)
		s_secrets.SetStringValue("Achievements", key.UTF8String, value.UTF8String);
	else
		s_secrets.DeleteValue("Achievements", key.UTF8String);
	return true;
}

/// Writes the base layer while a session exists; the CPU thread applies it when the VM runs.
- (void)writeLiveSettings:(const std::function<void(SettingsInterface&)>&)edit reloadPatches:(bool)reload_patches
{
	if (CurrentState() == ARMSX2StateStopped || !s_settings_interface)
		return;
	{
		auto lock = Host::GetSettingsLock();
		edit(*s_settings_interface);
	}
	if (!self.isRunning)
		return;
	Host::RunOnCPUThread([reload_patches]() {
		if (!VMManager::HasValidVM())
			return;
		VMManager::ApplySettings();
		if (reload_patches)
			VMManager::ReloadPatches(true, true, false, false);
	});
}

- (void)setSettingValue:(NSString*)value section:(NSString*)section key:(NSString*)key
{
	if (SetAchievementCredential(section, key, value))
		return;
	const auto entry = std::make_pair(std::string(section.UTF8String), std::string(key.UTF8String));
	const bool has_value = value != nil;
	const std::string stored = has_value ? std::string(value.UTF8String) : std::string();
	if (has_value)
		_overrides[entry] = stored;
	else
		_overrides.erase(entry);

	[self writeLiveSettings:[&](SettingsInterface& si) {
		if (has_value)
			si.SetStringValue(entry.first.c_str(), entry.second.c_str(), stored.c_str());
		else
			si.DeleteValue(entry.first.c_str(), entry.second.c_str());
	} reloadPatches:false];
}

- (void)setSettingValues:(NSDictionary<NSString*, NSString*>*)values
{
	std::vector<std::tuple<std::string, std::string, std::string>> items;
	for (NSString* store_key in values)
	{
		NSString* value = values[store_key];
		NSArray<NSString*>* parts = [store_key componentsSeparatedByString:@"|"];
		if (parts.count != 2 || value == nil || SetAchievementCredential(parts[0], parts[1], value))
			continue;
		const auto entry = std::make_pair(std::string(parts[0].UTF8String), std::string(parts[1].UTF8String));
		const std::string stored(value.UTF8String);
		_overrides[entry] = stored;
		items.emplace_back(entry.first, entry.second, stored);
	}
	if (items.empty())
		return;

	[self writeLiveSettings:[&](SettingsInterface& si) {
		for (const auto& item : items)
			si.SetStringValue(std::get<0>(item).c_str(), std::get<1>(item).c_str(), std::get<2>(item).c_str());
	} reloadPatches:false];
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

	[self writeLiveSettings:[&](SettingsInterface& si) {
		si.SetStringValue(enable_entry.first.c_str(), enable_entry.second.c_str(), flag.c_str());
		si.SetStringList(list_entry.first.c_str(), list_entry.second.c_str(), items);
	} reloadPatches:true];
}

- (uint32_t)gameCRCForPath:(NSString*)path
{
	if (path.length == 0)
		return 0;
	const char* filesystem_path = path.fileSystemRepresentation;
	if (!filesystem_path)
		return 0;

	// Scanning a disc replaces the live CDVD source, so a session only reports the ELF it booted.
	const ARMSX2State state = CurrentState();
	if (state != ARMSX2StateStopped)
	{
		if (!self.isRunning)
			return 0;
		const std::string running = VMManager::GetDiscPath();
		if (running != path.UTF8String && running != filesystem_path)
			return 0;
		return VMManager::GetCurrentCRC();
	}

	if (!VMThreadIdle() || !InitializeRuntime(_dataDirectory, nil))
		return 0;

	GameList::Entry entry;
	if (!GameList::PopulateEntryFromPath(filesystem_path, &entry))
		return 0;
	return entry.crc;
}

/// Rebuilds the base layer for one session. Main thread, VM thread idle.
- (BOOL)prepareSettingsForGame:(NSError**)error
{
	if (!InitializeRuntime(_dataDirectory, error))
		return NO;

	const std::string data_root = EmuFolders::DataRoot;
	const std::string bios_dir = _biosDirectory.length ? std::string(_biosDirectory.fileSystemRepresentation) : EmuFolders::Bios;
	const std::string bios_file = _biosFileName.length ? std::string(_biosFileName.UTF8String) : std::string();
	const float speed = ARMSX2SanitizedNominalScalar(_speedMultiplier);
	const auto has_override = [self](const char* section, const char* key) {
		return _overrides.find(std::make_pair(std::string(section), std::string(key))) != _overrides.end();
	};

	{
		auto lock = Host::GetSettingsLock();
		INISettingsInterface& si = *s_settings_interface;
		si.Clear();
		VMManager::SetDefaultSettings(si, true, true, false, false, false);

		// ARMSX2 iOS defaults (SceneDelegate.mm and RuntimeSettings.mm).
		si.SetIntValue("EmuCore/GS", "Renderer", static_cast<int>(GSRendererType::Metal));
		si.SetIntValue("EmuCore/GS", "VsyncQueueSize", 8);
		si.SetBoolValue("EmuCore/CPU", "EnableSparseMemory", true);
		si.SetBoolValue("EmuCore/CPU", "ExtraMemory", false);
		si.SetStringValue("SPU2/Output", "Backend", "Cubeb");
		si.SetBoolValue("EmuCore/Speedhacks", "WaitLoop", true);
		si.SetBoolValue("EmuCore/Speedhacks", "IntcStat", true);
		si.SetBoolValue("EmuCore/Speedhacks", "vuFlagHack", true);
		si.SetBoolValue("EmuCore/Speedhacks", "vu1Instant", true);
		si.SetBoolValue("Achievements", "Overlays", false);
		si.SetBoolValue("Achievements", "LBOverlays", false);
		si.SetBoolValue("Achievements", "Enabled", false);
		si.SetBoolValue("Achievements", "ChallengeMode", false);
		si.SetIntValue("ARMSX2iOS/Gamepad", "MultitapMode", 0);
		ARMSX2MigrateJITScriptProtocolForIOS(&si, "pcsx2core");

		// Host-facing defaults, matching PCSX2.framework.
		si.SetStringValue("Folders", "Bios", bios_dir.c_str());
		si.SetStringValue("Filenames", "BIOS", bios_file.c_str());
		si.SetIntValue("EmuCore/GS", "upscale_multiplier", static_cast<int>(std::max<NSInteger>(1, _upscaleMultiplier)));
		si.SetIntValue("EmuCore/Speedhacks", "EECycleRate", static_cast<int>(std::clamp<NSInteger>(_eeCycleRate, -3, 3)));
		si.SetIntValue("EmuCore/Speedhacks", "EECycleSkip", static_cast<int>(std::clamp<NSInteger>(_eeCycleSkip, 0, 3)));
		si.SetBoolValue("EmuCore", "EnableWideScreenPatches", _widescreenPatches);
		si.SetBoolValue("EmuCore", "EnableFastBoot", true);
		si.SetBoolValue("EmuCore", "EnableDiscordPresence", false);
		si.SetBoolValue("EmuCore", "EnablePINE", false);
		si.SetBoolValue("EmuCore", "InhibitScreensaver", false);
		si.SetBoolValue("EmuCore", "SaveStateOnShutdown", false);
		si.SetBoolValue("EmuCore", "WarnAboutUnsafeSettings", false);
		si.SetStringValue("EmuCore/GS", "AspectRatio",
			Pcsx2Config::GSOptions::AspectRatioNames[static_cast<int>(AspectRatioType::Stretch)]);
		si.SetStringValue("EmuCore/GS", "FMVAspectRatioSwitch",
			Pcsx2Config::GSOptions::FMVAspectRatioSwitchNames[static_cast<int>(FMVAspectRatioSwitchType::Off)]);
		si.SetBoolValue("EmuCore/GS", "VsyncEnable", false);
		si.SetBoolValue("EmuCore/GS", "OsdShowIndicators", false);
		si.SetBoolValue("EmuCore/GS", "OsdShowSettings", false);
		si.SetBoolValue("EmuCore/GS", "OsdShowInputs", false);
		si.SetIntValue("EmuCore/GS", "OsdMessagesPos", static_cast<int>(OsdOverlayPos::None));
		si.SetIntValue("EmuCore/GS", "OsdPerformancePos", static_cast<int>(OsdOverlayPos::None));
		si.SetFloatValue("Framerate", "NominalScalar", speed);
		si.SetStringValue("Pad1", "Type", "DualShock2");
		si.SetStringValue("Pad2", "Type", "DualShock2");
		si.SetBoolValue("InputSources", "SDL", false);
		si.SetBoolValue("Logging", "EnableSystemConsole", true);
		si.SetBoolValue("Logging", "EnableFileLogging", false);

		for (const auto& [entry, value] : _overrides)
			si.SetStringValue(entry.first.c_str(), entry.second.c_str(), value.c_str());
		for (const auto& [entry, items] : _stringLists)
			si.SetStringList(entry.first.c_str(), entry.second.c_str(), items);

		// The boot path reads fast boot from here, falling back to EmuCore.
		si.SetBoolValue("GameISO", "FastBoot", si.GetBoolValue("EmuCore", "EnableFastBoot", true));
		ARMSX2IOSSanitizeFolderSettings(&si, data_root, "pcsx2core");
	}

	// The JIT script protocol comes from the settings above, so the grant is checked after they are written.
	bool use_jit = false;
	if (_jitAvailable)
	{
		ARMSX2ApplyJITScriptProtocol("pcsx2core");
		use_jit = DarwinMisc::IsJITAvailable() && DarwinMisc::ValidateJITAlive();
		if (!use_jit)
			Console.Warning("ARMSX2Core: JIT was requested but is not available; using the interpreters.");
	}
	// Read by the VM thread at boot; it also tears down a thread built for the other backend.
	DarwinMisc::iPSX2_FORCE_EE_INTERP = use_jit ? 0 : 1;

	{
		auto lock = Host::GetSettingsLock();
		INISettingsInterface& si = *s_settings_interface;
		si.SetBoolValue("EmuCore/CPU/Recompiler", "EnableEE", use_jit);
		si.SetBoolValue("EmuCore/CPU/Recompiler", "EnableIOP", use_jit);
		si.SetBoolValue("EmuCore/CPU/Recompiler", "EnableVU0", use_jit);
		si.SetBoolValue("EmuCore/CPU/Recompiler", "EnableVU1", use_jit);
		si.SetBoolValue("EmuCore/CPU/Recompiler", "EnableFastmem", use_jit);
		if (use_jit)
		{
			si.SetIntValue("EmuCore/CPU", "CoreType", 2);
			si.SetBoolValue("EmuCore/CPU", "UseArm64Dynarec", true);
			// The fast interpreter is never entered while the recompilers run.
			si.SetBoolValue("EmuCore/CPU/Recompiler", "EnableFastInterp", false);
		}
		else if (!has_override("EmuCore/CPU/Recompiler", "EnableFastInterp"))
		{
			si.SetBoolValue("EmuCore/CPU/Recompiler", "EnableFastInterp", _fastInterpreter);
		}
		if (!has_override("EmuCore/Speedhacks", "VU1ThreadChoice"))
			si.SetIntValue("EmuCore/Speedhacks", "VU1ThreadChoice", static_cast<int>(ThreadSetting::Auto));
		if (!has_override("EmuCore/Speedhacks", "IOPThreadChoice"))
			si.SetIntValue("EmuCore/Speedhacks", "IOPThreadChoice", static_cast<int>(ThreadSetting::Off));
		si.Save();

		// The VM thread checks the BIOS before it reloads the settings.
		EmuConfig.BaseFilenames.Bios = si.GetStringValue("Filenames", "BIOS", "");
		VMManager::Internal::LoadStartupSettings();
	}
	ARMSX2SanitizeFrameLimiterConfig("pcsx2core");
	ARMSX2ApplyIOSMultitapConfig("pcsx2core");
	return YES;
}

// MARK: State

- (ARMSX2State)state
{
	return CurrentState();
}

- (BOOL)isRunning
{
	const ARMSX2State state = CurrentState();
	return state == ARMSX2StateRunning || state == ARMSX2StatePaused;
}

- (BOOL)isPaused
{
	return CurrentState() == ARMSX2StatePaused;
}

// MARK: Lifecycle

- (BOOL)startWithGamePath:(NSString*)path view:(ARMSX2MetalView*)view error:(NSError**)error
{
	if (![NSThread isMainThread])
	{
		if (error)
			*error = MakeError(7, @"ARMSX2Core must be started from the main thread.");
		return NO;
	}

	if (CurrentState() != ARMSX2StateStopped || !VMThreadIdle())
	{
		if (error)
			*error = MakeError(4, @"A game is already running.");
		return NO;
	}

	if (![[NSFileManager defaultManager] fileExistsAtPath:path])
	{
		if (error)
			*error = MakeError(5, @"The game file does not exist.");
		return NO;
	}

	if (![self prepareSettingsForGame:error])
		return NO;

	_view = view;
	view.gameView.frame = view.bounds;
	g_gameRenderView = view.gameView;
	StoreWindowInfo(view.gameView);
	ResetPadState();
	s_muted.store(_muted, std::memory_order_release);
	s_session_ended.store(false, std::memory_order_release);
	s_loadLastSaveStateOnBoot.store(false);

	// Writes GameISO/BootISO and keeps any security-scoped access the path needs.
	[ARMSX2Bridge bootISO:path];

	PublishState(ARMSX2StateStarting);
	// RemoteIO needs an active playback session. Mixing keeps the host's other audio audible.
	NSError* session_error = nil;
	AVAudioSession* session = [AVAudioSession sharedInstance];
	[session setCategory:AVAudioSessionCategoryPlayback
		mode:AVAudioSessionModeDefault
		options:AVAudioSessionCategoryOptionMixWithOthers
		error:&session_error];
	if (![session setActive:YES error:&session_error])
		Console.Error("ARMSX2Core: AVAudioSession setActive failed: %s", session_error.localizedDescription.UTF8String);
	[s_vm_thread_owner startVMThread];
	[self watchBoot];
	return YES;
}

/// A VM thread that fails to initialize exits without a notification; catch that while starting.
- (void)watchBoot
{
	dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(0.25 * NSEC_PER_SEC)), dispatch_get_main_queue(), ^{
		if (CurrentState() != ARMSX2StateStarting)
			return;
		bool created;
		{
			std::lock_guard lock(s_vmMutex);
			created = s_vmThreadCreated;
		}
		if (!created)
		{
			PublishError(@"Failed to initialize the emulation thread.");
			FinishSession();
			return;
		}
		[self watchBoot];
	});
}

- (void)stop
{
	if (CurrentState() == ARMSX2StateStopped && VMThreadIdle())
		return;

	s_state.store(ARMSX2StateStopping, std::memory_order_release);
	[ARMSX2Bridge requestVMStop];
	if (!WaitUntil(^{ return VMThreadIdle(); }, STOP_TIMEOUT_SECONDS))
		Console.Error("ARMSX2Core: timed out waiting for the VM to shut down.");

	FinishSession();
	{
		std::lock_guard lock(s_window_mutex);
		s_window_info = {};
	}
	_view = nil;
}

- (void)pause
{
	if (CurrentState() == ARMSX2StateRunning)
		[ARMSX2Bridge setVMPaused:YES];
}

- (void)resume
{
	if (CurrentState() == ARMSX2StatePaused)
		[ARMSX2Bridge setVMPaused:NO];
}

- (void)reset
{
	if (!self.isRunning)
		return;
	Host::RunOnCPUThread([]() {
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
	if (std::this_thread::get_id() == s_cpuThreadId)
		return body();

	struct Result
	{
		std::atomic_bool done{false};
		std::atomic_bool value{false};
	};
	auto result = std::make_shared<Result>();
	std::fprintf(stderr, "@@CPU_BLOCK@@ queued state=%d\n", static_cast<int>(VMManager::GetState()));
	std::fflush(stderr);
	Host::RunOnCPUThread([body = std::move(body), result]() {
		std::fprintf(stderr, "@@CPU_BLOCK@@ run\n");
		std::fflush(stderr);
		result->value.store(body(), std::memory_order_release);
		result->done.store(true, std::memory_order_release);
		std::fprintf(stderr, "@@CPU_BLOCK@@ done\n");
		std::fflush(stderr);
	});

	if (!WaitUntil(^{ return result->done.load(std::memory_order_acquire); }, SAVE_STATE_TIMEOUT_SECONDS))
	{
		Console.Error("ARMSX2Core: timed out waiting for the CPU thread.");
		return NO;
	}
	return result->value.load(std::memory_order_acquire);
}

- (BOOL)saveStateToPath:(NSString*)path
{
	std::string filename(path.fileSystemRepresentation);
	return [self runBlocking:[filename]() {
		if (!VMManager::HasValidVM())
			return false;

		bool success = true;
		VMManager::SaveState(filename.c_str(), false, false, [&success](const std::string& message) {
			Console.Error("Save state failed: %s", message.c_str());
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
			Console.Error("Load state failed: %s", error.GetDescription().c_str());
			return false;
		}
		return true;
	}];
}

// MARK: Input

- (void)setButton:(ARMSX2Button)button pressed:(BOOL)pressed port:(NSInteger)port
{
	if (port < 0 || port >= static_cast<NSInteger>(PAD_PORTS) || button < 0 || button > ARMSX2ButtonAnalog)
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
	s_muted.store(muted, std::memory_order_release);
	if (!self.isRunning)
		return;
	Host::RunOnCPUThread([muted]() {
		if (VMManager::HasValidVM())
			SPU2::SetOutputMuted(muted);
	});
}

- (float)speedMultiplier
{
	return _speedMultiplier;
}

- (void)setSpeedMultiplier:(float)speedMultiplier
{
	const float scalar = ARMSX2SanitizedNominalScalar(speedMultiplier);
	_speedMultiplier = scalar;
	if (!self.isRunning)
		return;
	// Session only, like the bridge's runtime speed control; the next start writes the value again.
	Host::RunOnCPUThread([scalar]() {
		if (!VMManager::HasValidVM())
			return;
		EmuConfig.EmulationSpeed.NominalScalar = scalar;
		VMManager::UpdateTargetSpeed();
	});
}

@end
