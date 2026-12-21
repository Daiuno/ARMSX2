# ARMSX2.framework: the iOS runtime (VM thread, host callbacks, bridge) without the SwiftUI app,
# with separate Objective-C class names so both PS2 frameworks can coexist.

set(ARMSX2_FW_PUBLIC_HEADERS
	${CMAKE_CURRENT_SOURCE_DIR}/include/ARMSX2/ARMSX2.h
	${CMAKE_CURRENT_SOURCE_DIR}/include/ARMSX2/PCSX2Core.h
)

file(GLOB ARMSX2_FW_RUNTIME_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/Runtime/*.mm)
# App entry points: the app and scene delegates own the window and attach the SwiftUI menu.
# Gamepad files talk to SDL. The framework host forwards its own pad state.
list(REMOVE_ITEM ARMSX2_FW_RUNTIME_SOURCES
	${CMAKE_SOURCE_DIR}/Runtime/AppDelegate.mm
	${CMAKE_SOURCE_DIR}/Runtime/SceneDelegate.mm
	${CMAKE_SOURCE_DIR}/Runtime/ARMSX2ExternalDisplaySceneDelegate.mm
	${CMAKE_SOURCE_DIR}/Runtime/GamepadInput.mm
	${CMAKE_SOURCE_DIR}/Runtime/GamepadRefresh.mm
	${CMAKE_SOURCE_DIR}/Runtime/GamepadRumble.mm
	${CMAKE_SOURCE_DIR}/Runtime/GamepadRumblePulse.mm
)
file(GLOB ARMSX2_FW_BRIDGE_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/Bridge/*.mm)

add_library(ARMSX2 SHARED
	PCSX2Core.mm
	${ARMSX2_FW_RUNTIME_SOURCES}
	${ARMSX2_FW_BRIDGE_SOURCES}
	${ARMSX2_FW_PUBLIC_HEADERS}
)
set_source_files_properties(PCSX2Core.mm ${ARMSX2_FW_RUNTIME_SOURCES} ${ARMSX2_FW_BRIDGE_SOURCES}
	PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

# The capture bridge reads the build revision even without the standalone app.
add_custom_target(armsx2_framework_git_hash
	BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/armsx2_git_hash.h"
	COMMAND ${CMAKE_COMMAND} -DGIT_WORKING_DIR=${CMAKE_SOURCE_DIR}
		-DOUTPUT_FILE=${CMAKE_CURRENT_BINARY_DIR}/armsx2_git_hash.h
		-P ${CMAKE_SOURCE_DIR}/cmake/WriteGitHash.cmake
	VERBATIM
)
add_dependencies(ARMSX2 armsx2_framework_git_hash)
target_include_directories(ARMSX2 PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

target_compile_definitions(ARMSX2 PRIVATE
	PCSX2_NO_PCAP=1
	ARMSX2_FRAMEWORK=1
	ARMSX2_VERSION_STR="${ARMSX2_VERSION}"
)

# Same search paths as the app target, with the core's binary dir in place of build/core-<platform>.
target_include_directories(ARMSX2 PRIVATE
	${CMAKE_CURRENT_SOURCE_DIR}/include
	${CMAKE_SOURCE_DIR}/Bridge
	${CMAKE_SOURCE_DIR}/Runtime
	${ARMSX2_ROOT}
	${ARMSX2_ROOT}/common
	${ARMSX2_ROOT}/pcsx2
	${ARMSX2_ROOT}/pcsx2/GS/Renderers/Metal
	${ARMSX2_ROOT}/3rdparty/fmt/include
	${ARMSX2_ROOT}/3rdparty/fast_float/include
	${ARMSX2_ROOT}/3rdparty/vixl/include
	${ARMSX2_ROOT}/3rdparty/include
	${CMAKE_BINARY_DIR}/common/include
	${CMAKE_BINARY_DIR}/pcsx2
	${ARMSX2_ROOT}/3rdparty/simpleini/include
	${ARMSX2_ROOT}/3rdparty/imgui/include
	${ARMSX2_ROOT}/3rdparty/cpuinfo/include
	${ARMSX2_ROOT}/3rdparty/libchdr/include
	${ARMSX2_ROOT}/3rdparty/libzip/lib
	${CMAKE_BINARY_DIR}/3rdparty/libzip
	${ARMSX2_ROOT}/3rdparty/cubeb/include
	${ARMSX2_ROOT}/3rdparty/rcheevos/include
	${ARMSX2_ROOT}/3rdparty/freesurround/include
	${ARMSX2_ROOT}/3rdparty/soundtouch/soundtouch
	${ARMSX2_ROOT}/3rdparty/lzma/include
	${ARMSX2_ANDROID_VENDORED}/zstd/lib
	${ARMSX2_ROOT}/3rdparty/demangler/include
	${ARMSX2_ROOT}/3rdparty/ccc/src
)

target_link_libraries(ARMSX2 PRIVATE
	PCSX2_FLAGS
	PCSX2
	"-framework Foundation"
	"-framework UIKit"
	"-framework AVFoundation"
	"-framework Metal"
	"-framework MetalKit"
	"-framework QuartzCore"
	"-framework CoreText"
	"-framework CoreGraphics"
	"-framework CoreMedia"
	"-framework CoreVideo"
	"-framework ImageIO"
	"-framework CoreHaptics"
)

if(CMAKE_SYSTEM_NAME STREQUAL "tvOS")
	set(ARMSX2_PLATFORM AppleTVOS)
	set(ARMSX2_DEVICE_FAMILY "<integer>3</integer>")
	set(ARMSX2_METAL_PLATFORM tvos)
else()
	set(ARMSX2_PLATFORM iPhoneOS)
	set(ARMSX2_DEVICE_FAMILY "<integer>1</integer>\n\t\t<integer>2</integer>")
	set(ARMSX2_METAL_PLATFORM ios)
endif()
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/Info.plist.in ${CMAKE_CURRENT_BINARY_DIR}/Info.plist @ONLY)
set_target_properties(ARMSX2 PROPERTIES
	FRAMEWORK TRUE
	OUTPUT_NAME ARMSX2
	MACOSX_FRAMEWORK_INFO_PLIST ${CMAKE_CURRENT_BINARY_DIR}/Info.plist
	PUBLIC_HEADER "${ARMSX2_FW_PUBLIC_HEADERS}"
	INSTALL_NAME_DIR "@rpath"
	BUILD_WITH_INSTALL_NAME_DIR TRUE
	# PCSX2_FLAGS carries the core's C++ precompiled header, which Objective-C++ sources cannot use.
	DISABLE_PRECOMPILE_HEADERS ON
)

# Only ARMSX2Core and ARMSX2MetalView are public, so everything else can be dead stripped.
target_link_options(ARMSX2 PRIVATE
	"LINKER:-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/ARMSX2.exp"
	"LINKER:-dead_strip"
)

# Keep ThinLTO objects available to dsymutil after the link.
if(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
	target_link_options(ARMSX2 PRIVATE "$<$<CONFIG:Release>:LINKER:-object_path_lto,${CMAKE_CURRENT_BINARY_DIR}/ARMSX2-lto>")
endif()

# The app lets Xcode compile these into default.metallib. The GS looks for Metal23.metallib in the
# host app bundle first, which never has one, then in EmuFolders::Resources.
file(GLOB ARMSX2_FW_METAL_SHADERS ${ARMSX2_ROOT}/pcsx2/GS/Renderers/Metal/*.metal)
set(ARMSX2_FW_METAL_AIR)
foreach(shader IN LISTS ARMSX2_FW_METAL_SHADERS)
	get_filename_component(shader_name ${shader} NAME_WE)
	set(shader_out ${CMAKE_CURRENT_BINARY_DIR}/metal/${shader_name}.air)
	add_custom_command(OUTPUT ${shader_out}
		COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/metal
		COMMAND xcrun -sdk ${ARMSX2_OSX_SDK} metal -ffast-math -target air64-apple-${ARMSX2_METAL_PLATFORM}${CMAKE_OSX_DEPLOYMENT_TARGET}
			-I ${ARMSX2_ROOT}/pcsx2/GS/Renderers/Metal -I ${ARMSX2_ROOT}/3rdparty/include
			-o ${shader_out} -c ${shader}
		DEPENDS ${shader}
			${ARMSX2_ROOT}/pcsx2/GS/Renderers/Metal/GSMTLSharedHeader.h
			${ARMSX2_ROOT}/pcsx2/GS/Renderers/Metal/GSMTLShaderCommon.h
	)
	list(APPEND ARMSX2_FW_METAL_AIR ${shader_out})
endforeach()
set(ARMSX2_FW_METALLIB ${CMAKE_CURRENT_BINARY_DIR}/Metal23.metallib)
add_custom_command(OUTPUT ${ARMSX2_FW_METALLIB}
	COMMAND xcrun -sdk ${ARMSX2_OSX_SDK} metallib -o ${ARMSX2_FW_METALLIB} ${ARMSX2_FW_METAL_AIR}
	DEPENDS ${ARMSX2_FW_METAL_AIR}
)
add_custom_target(armsx2_framework_metallib DEPENDS ${ARMSX2_FW_METALLIB})
add_dependencies(ARMSX2 armsx2_framework_metallib)

# Runtime data lives in ARMSX2.framework/ARMSX2Resources. A top-level "Resources" directory would
# be taken for the bundle's own Resources by codesign.
set(ARMSX2_FW_SHARED_RESOURCES ${ARMSX2_ROOT}/bin/resources)
set(ARMSX2_FW_RESOURCES_DIR $<TARGET_BUNDLE_DIR:ARMSX2>/ARMSX2Resources)
add_custom_command(TARGET ARMSX2 POST_BUILD
	COMMAND ${CMAKE_COMMAND} -E rm -rf ${ARMSX2_FW_RESOURCES_DIR}
	COMMAND ${CMAKE_COMMAND} -E make_directory ${ARMSX2_FW_RESOURCES_DIR}/fonts $<TARGET_BUNDLE_DIR:ARMSX2>/Modules
	COMMAND ${CMAKE_COMMAND} -E copy
		${ARMSX2_FW_SHARED_RESOURCES}/GameIndex.yaml
		${ARMSX2_FW_SHARED_RESOURCES}/RedumpDatabase.yaml
		${ARMSX2_ROOT}/bin/resources-overlay/armsx2_overrides.yaml
		${CMAKE_SOURCE_DIR}/assets/resources/patches.zip
		${ARMSX2_FW_METALLIB}
		${ARMSX2_FW_RESOURCES_DIR}/
	COMMAND ${CMAKE_COMMAND} -E copy
		${ARMSX2_FW_SHARED_RESOURCES}/fonts/Roboto-Regular.ttf
		${ARMSX2_FW_SHARED_RESOURCES}/fonts/RobotoMono-Medium.ttf
		${ARMSX2_FW_SHARED_RESOURCES}/fonts/Twemoji.Mozilla.ttf
		${ARMSX2_FW_SHARED_RESOURCES}/fonts/fa-solid-900.ttf
		${ARMSX2_FW_SHARED_RESOURCES}/fonts/promptfont.otf
		${ARMSX2_FW_RESOURCES_DIR}/fonts/
	COMMAND ${CMAKE_COMMAND} -E copy_directory ${ARMSX2_FW_SHARED_RESOURCES}/shaders ${ARMSX2_FW_RESOURCES_DIR}/shaders
	# Metal reads shaders/common (CAS/FSR). The GL, Vulkan and D3D sources belong to renderers this build does not compile.
	COMMAND ${CMAKE_COMMAND} -E rm -rf ${ARMSX2_FW_RESOURCES_DIR}/shaders/dx11 ${ARMSX2_FW_RESOURCES_DIR}/shaders/opengl ${ARMSX2_FW_RESOURCES_DIR}/shaders/vulkan
	COMMAND ${CMAKE_COMMAND} -E copy_directory ${ARMSX2_FW_SHARED_RESOURCES}/upscale ${ARMSX2_FW_RESOURCES_DIR}/upscale
	COMMAND ${CMAKE_COMMAND} -E copy ${CMAKE_CURRENT_SOURCE_DIR}/module.modulemap
		$<TARGET_BUNDLE_DIR:ARMSX2>/Modules/module.modulemap
	VERBATIM
)
