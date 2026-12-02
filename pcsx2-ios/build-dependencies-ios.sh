#!/bin/bash
# Builds the third-party libraries the PCSX2 core needs as static arm64
# archives. Versions and checksums track .github/workflows/scripts/macos/
# build-dependencies-universal.sh so the core links what upstream tests.
# SDL3, FFmpeg, Qt, MoltenVK and shaderc are intentionally absent: the mobile
# frontend supplies input, uses Metal only, and stubs video capture.
# Defaults target iOS. tvOS sets DEPS_CMAKE_SYSTEM_NAME, DEPS_CMAKE_OSX_SYSROOT,
# DEPS_DEPLOYMENT_TARGET and DEPS_BUILD_DIR before calling this script.

set -e

if [ "$#" -ne 1 ]; then
	echo "Syntax: $0 <output directory>"
	exit 1
fi

NPROCS="$(getconf _NPROCESSORS_ONLN)"
SCRIPTDIR=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
INSTALLDIR="$1"
if [ "${INSTALLDIR:0:1}" != "/" ]; then
	INSTALLDIR="$PWD/$INSTALLDIR"
fi

: "${IOS_DEPLOYMENT_TARGET:=15.0}"
: "${DEPS_CMAKE_SYSTEM_NAME:=iOS}"
: "${DEPS_CMAKE_OSX_SYSROOT:=iphoneos}"
: "${DEPS_DEPLOYMENT_TARGET:=$IOS_DEPLOYMENT_TARGET}"
: "${DEPS_BUILD_DIR:=$SCRIPTDIR/../deps-build-ios}"

FREETYPE=2.14.3
ZSTD=1.5.7
LZ4=1.10.0
LIBPNG=1.6.58
LIBJPEGTURBO=3.2.0
LIBWEBP=1.6.0
PLUTOVG=1.3.3
PLUTOSVG=0.0.8
RAPIDYAML=0.12.1

mkdir -p "$DEPS_BUILD_DIR" "$INSTALLDIR"
cd "$DEPS_BUILD_DIR"

# Keep host packages (Homebrew, pkg-config) out of the cross build.
export PKG_CONFIG_LIBDIR="$INSTALLDIR/lib/pkgconfig"
export PKG_CONFIG_PATH="$INSTALLDIR/lib/pkgconfig"

CMAKE_COMMON=(
	-G Ninja
	-DCMAKE_BUILD_TYPE=Release
	-DCMAKE_SYSTEM_NAME="$DEPS_CMAKE_SYSTEM_NAME"
	-DCMAKE_SYSTEM_PROCESSOR=aarch64
	-DCMAKE_OSX_ARCHITECTURES=arm64
	-DCMAKE_OSX_SYSROOT="$DEPS_CMAKE_OSX_SYSROOT"
	-DCMAKE_OSX_DEPLOYMENT_TARGET="$DEPS_DEPLOYMENT_TARGET"
	-DCMAKE_POSITION_INDEPENDENT_CODE=ON
	-DCMAKE_C_FLAGS="-fvisibility=hidden"
	-DCMAKE_CXX_FLAGS="-fvisibility=hidden -fvisibility-inlines-hidden"
	-DBUILD_SHARED_LIBS=OFF
	-DCMAKE_PREFIX_PATH="$INSTALLDIR"
	-DCMAKE_FIND_ROOT_PATH="$INSTALLDIR"
	-DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH
	-DCMAKE_FIND_ROOT_PATH_MODE_LIBRARY=BOTH
	-DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=BOTH
	-DCMAKE_IGNORE_PREFIX_PATH="/opt/homebrew;/usr/local"
	-DCMAKE_INSTALL_PREFIX="$INSTALLDIR"
	-DCMAKE_OSX_CODE_SIGNING_ALLOWED=OFF
	-DCMAKE_POLICY_VERSION_MINIMUM=3.5
)

grep . > SHASUMS <<EOF
36bc4f1cc413335368ee656c42afca65c5a3987e8768cc28cf11ba775e785a5f  freetype-$FREETYPE.tar.xz
eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3  zstd-$ZSTD.tar.gz
537512904744b35e232912055ccf8ec66d768639ff3abe5788d90d792ec5f48b  lz4-$LZ4.tar.gz
28eb403f51f0f7405249132cecfe82ea5c0ef97f1b32c5a65828814ae0d34775  libpng-$LIBPNG.tar.xz
e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564  libwebp-$LIBWEBP.tar.gz
eee7dea22ed502868017971c86c63c4ed1e6085de0baebfdcc3d3322f00f3eb0  libpng-$LIBPNG-apng.patch.gz
6f30092cef9fb839779646608f4ee14ae3cbac989c47fa05e841b0841f09878e  libjpeg-turbo-$LIBJPEGTURBO.tar.gz
2b0d17a6e016f47b86f9c00e2cb82600041b1ea1f7d2a00c2d46ae542cbfed3c  plutovg-$PLUTOVG.tar.gz
49d5cfe772d3aa10cd4879f2f6e189f5083c08e4c8ea01bf3d5b87c97dfca7d2  plutosvg-$PLUTOSVG.tar.gz
e9efcdd17f86287748793cf21d106e461fcad8d103a3e5a23632afe93828660d  rapidyaml-$RAPIDYAML-src.tgz
EOF

if ! shasum -sa 256 --check SHASUMS 2> /dev/null; then
	curl -L --fail \
		-O "https://sourceforge.net/projects/freetype/files/freetype2/$FREETYPE/freetype-$FREETYPE.tar.xz" \
		-O "https://github.com/facebook/zstd/releases/download/v$ZSTD/zstd-$ZSTD.tar.gz" \
		-O "https://github.com/lz4/lz4/releases/download/v$LZ4/lz4-$LZ4.tar.gz" \
		-O "https://downloads.sourceforge.net/project/libpng/libpng16/$LIBPNG/libpng-$LIBPNG.tar.xz" \
		-O "https://download.sourceforge.net/libpng-apng/libpng-$LIBPNG-apng.patch.gz" \
		-O "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/$LIBJPEGTURBO/libjpeg-turbo-$LIBJPEGTURBO.tar.gz" \
		-O "https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-$LIBWEBP.tar.gz" \
		-O "https://github.com/sammycage/plutovg/archive/v$PLUTOVG/plutovg-$PLUTOVG.tar.gz" \
		-O "https://github.com/sammycage/plutosvg/archive/v$PLUTOSVG/plutosvg-$PLUTOSVG.tar.gz" \
		-O "https://github.com/biojppm/rapidyaml/releases/download/v$RAPIDYAML/rapidyaml-$RAPIDYAML-src.tgz"
fi

shasum -a 256 --check --strict SHASUMS

echo "Installing Zstd..."
rm -fr "zstd-$ZSTD"
tar xf "zstd-$ZSTD.tar.gz"
cd "zstd-$ZSTD"
cmake "${CMAKE_COMMON[@]}" -DZSTD_BUILD_PROGRAMS=OFF -DZSTD_BUILD_SHARED=OFF -DZSTD_BUILD_STATIC=ON -DZSTD_BUILD_TESTS=OFF -B build-dir build/cmake
cmake --build build-dir --parallel "$NPROCS"
cmake --install build-dir
cd ..

echo "Installing LZ4..."
rm -fr "lz4-$LZ4"
tar xf "lz4-$LZ4.tar.gz"
cd "lz4-$LZ4"
cmake "${CMAKE_COMMON[@]}" -DLZ4_BUILD_CLI=OFF -DLZ4_BUILD_LEGACY_LZ4C=OFF -DBUILD_STATIC_LIBS=ON -B build-dir build/cmake
cmake --build build-dir --parallel "$NPROCS"
cmake --install build-dir
cd ..

echo "Installing libpng..."
rm -fr "libpng-$LIBPNG"
tar xf "libpng-$LIBPNG.tar.xz"
gzip -kd -f "libpng-$LIBPNG-apng.patch.gz"
cd "libpng-$LIBPNG"
patch -p1 < "../libpng-$LIBPNG-apng.patch"
cmake "${CMAKE_COMMON[@]}" -DPNG_SHARED=OFF -DPNG_STATIC=ON -DPNG_TESTS=OFF -DPNG_TOOLS=OFF -DPNG_FRAMEWORK=OFF -DPNG_ARM_NEON=on -B build
cmake --build build --parallel "$NPROCS"
cmake --install build
cd ..

echo "Installing libjpegturbo..."
rm -fr "libjpeg-turbo-$LIBJPEGTURBO"
tar xf "libjpeg-turbo-$LIBJPEGTURBO.tar.gz"
cd "libjpeg-turbo-$LIBJPEGTURBO"
cmake "${CMAKE_COMMON[@]}" -DENABLE_STATIC=ON -DENABLE_SHARED=OFF -DWITH_TURBOJPEG=OFF -DWITH_TOOLS=OFF -DWITH_TESTS=OFF -B build
cmake --build build --parallel "$NPROCS"
cmake --install build
cd ..

echo "Installing WebP..."
rm -fr "libwebp-$LIBWEBP"
tar xf "libwebp-$LIBWEBP.tar.gz"
cd "libwebp-$LIBWEBP"
cmake "${CMAKE_COMMON[@]}" -B build \
	-DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF \
	-DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF
cmake --build build --parallel "$NPROCS"
cmake --install build
cd ..

echo "Building FreeType..."
rm -fr "freetype-$FREETYPE"
tar xf "freetype-$FREETYPE.tar.xz"
cd "freetype-$FREETYPE"
cmake "${CMAKE_COMMON[@]}" -DFT_REQUIRE_ZLIB=ON -DFT_REQUIRE_PNG=ON -DFT_DISABLE_BZIP2=TRUE -DFT_DISABLE_BROTLI=TRUE -DFT_DISABLE_HARFBUZZ=TRUE -B build
cmake --build build --parallel "$NPROCS"
cmake --install build
cd ..

echo "Building PlutoVG..."
rm -fr "plutovg-$PLUTOVG"
tar xf "plutovg-$PLUTOVG.tar.gz"
cd "plutovg-$PLUTOVG"
cmake "${CMAKE_COMMON[@]}" -DPLUTOVG_BUILD_EXAMPLES=OFF -B build
cmake --build build --parallel "$NPROCS"
cmake --install build
cd ..

echo "Building PlutoSVG..."
rm -fr "plutosvg-$PLUTOSVG"
tar xf "plutosvg-$PLUTOSVG.tar.gz"
cd "plutosvg-$PLUTOSVG"
cmake "${CMAKE_COMMON[@]}" -DPLUTOSVG_ENABLE_FREETYPE=ON -DPLUTOSVG_BUILD_EXAMPLES=OFF -B build
cmake --build build --parallel "$NPROCS"
cmake --install build
cd ..

echo "Building RapidYAML..."
rm -fr "rapidyaml-$RAPIDYAML-src"
tar xf "rapidyaml-$RAPIDYAML-src.tgz"
cd "rapidyaml-$RAPIDYAML-src"
cmake "${CMAKE_COMMON[@]}" -B build
cmake --build build --parallel "$NPROCS"
cmake --install build
cd ..

echo "Cleaning up..."
cd ..
rm -rf "$DEPS_BUILD_DIR"

echo "All done."
