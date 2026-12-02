# PCSX2.framework: iOS host frontend around the PCSX2 core, exposing an Objective-C API.

set(PCSX2_IOS_PUBLIC_HEADERS
	${CMAKE_CURRENT_SOURCE_DIR}/include/PCSX2/PCSX2.h
	${CMAKE_CURRENT_SOURCE_DIR}/include/PCSX2/PCSX2Core.h
)

add_library(pcsx2-ios SHARED
	PCSX2Core.mm
	HTTPDownloaderNSURL.mm
	IOSAudioStream.cpp
	IOSAudioStream.h
	IOSStubs.cpp
	${PCSX2_IOS_PUBLIC_HEADERS}
)

target_include_directories(pcsx2-ios PRIVATE
	"${CMAKE_BINARY_DIR}/common/include"
	"${CMAKE_SOURCE_DIR}/pcsx2"
	"${CMAKE_SOURCE_DIR}/3rdparty/rcheevos/include"
	"${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(pcsx2-ios PRIVATE
	PCSX2_FLAGS
	PCSX2
	"-framework Foundation"
	"-framework UIKit"
	"-framework QuartzCore"
	"-framework AudioToolbox"
)

set_source_files_properties(PCSX2Core.mm HTTPDownloaderNSURL.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
fixup_file_properties(pcsx2-ios)

if(CMAKE_SYSTEM_NAME STREQUAL "tvOS")
	set(PCSX2_FRAMEWORK_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/Info-tvos.plist")
else()
	set(PCSX2_FRAMEWORK_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/Info.plist")
endif()

set_target_properties(pcsx2-ios PROPERTIES
	FRAMEWORK TRUE
	OUTPUT_NAME PCSX2
	MACOSX_FRAMEWORK_INFO_PLIST "${PCSX2_FRAMEWORK_PLIST}"
	PUBLIC_HEADER "${PCSX2_IOS_PUBLIC_HEADERS}"
	INSTALL_NAME_DIR "@rpath"
	BUILD_WITH_INSTALL_NAME_DIR TRUE
)

# Only the Objective-C classes are public; everything else stays internal so dead stripping works.
target_link_options(pcsx2-ios PRIVATE
	"LINKER:-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/PCSX2.exp"
)

# Metal shader library. Minimum OS is 15, so Metal 2.3 is always available.
# tvOS uses the same language version with an appletvos target.
if(CMAKE_SYSTEM_NAME STREQUAL "tvOS")
	set(PCSX2_METAL_SDK appletvos)
	set(PCSX2_METAL_TARGET air64-apple-tvos15.0)
else()
	set(PCSX2_METAL_SDK iphoneos)
	set(PCSX2_METAL_TARGET air64-apple-ios15.0)
endif()
get_property(PCSX2_METAL_SHADERS GLOBAL PROPERTY PCSX2_METAL_SHADERS)
set(PCSX2_IOS_METAL_AIR)
foreach(shader IN LISTS PCSX2_METAL_SHADERS)
	set(shader_out "${CMAKE_CURRENT_BINARY_DIR}/Metal23/${shader}.air")
	get_filename_component(shader_dir "${shader_out}" DIRECTORY)
	add_custom_command(OUTPUT "${shader_out}"
		COMMAND ${CMAKE_COMMAND} -E make_directory "${shader_dir}"
		COMMAND xcrun -sdk ${PCSX2_METAL_SDK} metal -ffast-math -std=ios-metal2.3 -target ${PCSX2_METAL_TARGET}
			-o "${shader_out}" -c "${CMAKE_SOURCE_DIR}/pcsx2/${shader}"
		DEPENDS "${CMAKE_SOURCE_DIR}/pcsx2/${shader}"
			"${CMAKE_SOURCE_DIR}/pcsx2/GS/Renderers/Metal/GSMTLSharedHeader.h"
			"${CMAKE_SOURCE_DIR}/pcsx2/GS/Renderers/Metal/GSMTLShaderCommon.h"
	)
	list(APPEND PCSX2_IOS_METAL_AIR "${shader_out}")
endforeach()

set(PCSX2_IOS_METALLIB "${CMAKE_CURRENT_BINARY_DIR}/Metal23.metallib")
add_custom_command(OUTPUT "${PCSX2_IOS_METALLIB}"
	COMMAND xcrun -sdk ${PCSX2_METAL_SDK} metallib -o "${PCSX2_IOS_METALLIB}" ${PCSX2_IOS_METAL_AIR}
	DEPENDS ${PCSX2_IOS_METAL_AIR}
)
add_custom_target(pcsx2-ios-metallib DEPENDS "${PCSX2_IOS_METALLIB}")
add_dependencies(pcsx2-ios pcsx2-ios-metallib)

# Runtime data lives in PCSX2.framework/PCSX2Resources (see CocoaTools::GetResourcePath).
# The directory must not be named "resources": codesign treats that as the bundle Resources dir.
set(PCSX2_IOS_RESOURCE_SRC "${CMAKE_SOURCE_DIR}/bin/resources")
set(PCSX2_IOS_BUNDLE_DIR "$<TARGET_BUNDLE_DIR:pcsx2-ios>")
set(PCSX2_IOS_COPY_COMMANDS
	COMMAND ${CMAKE_COMMAND} -E rm -rf "${PCSX2_IOS_BUNDLE_DIR}/resources"
	COMMAND ${CMAKE_COMMAND} -E make_directory "${PCSX2_IOS_BUNDLE_DIR}/PCSX2Resources/fonts" "${PCSX2_IOS_BUNDLE_DIR}/Modules"
	COMMAND ${CMAKE_COMMAND} -E copy_if_different "${PCSX2_IOS_RESOURCE_SRC}/GameIndex.yaml" "${PCSX2_IOS_METALLIB}"
		"${PCSX2_IOS_BUNDLE_DIR}/PCSX2Resources/"
	COMMAND ${CMAKE_COMMAND} -E copy_if_different
		"${PCSX2_IOS_RESOURCE_SRC}/fonts/Roboto-Regular.ttf"
		"${PCSX2_IOS_RESOURCE_SRC}/fonts/RobotoMono-Medium.ttf"
		"${PCSX2_IOS_RESOURCE_SRC}/fonts/fa-solid-900.ttf"
		"${PCSX2_IOS_RESOURCE_SRC}/fonts/promptfont.otf"
		"${PCSX2_IOS_BUNDLE_DIR}/PCSX2Resources/fonts/"
	COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CMAKE_CURRENT_SOURCE_DIR}/module.modulemap"
		"${PCSX2_IOS_BUNDLE_DIR}/Modules/module.modulemap"
)
# Widescreen and game-fix patches; fetched by the build script when available.
if(EXISTS "${PCSX2_IOS_RESOURCE_SRC}/patches.zip")
	list(APPEND PCSX2_IOS_COPY_COMMANDS
		COMMAND ${CMAKE_COMMAND} -E copy_if_different "${PCSX2_IOS_RESOURCE_SRC}/patches.zip" "${PCSX2_IOS_BUNDLE_DIR}/PCSX2Resources/"
	)
endif()
add_custom_command(TARGET pcsx2-ios POST_BUILD ${PCSX2_IOS_COPY_COMMANDS} VERBATIM)
