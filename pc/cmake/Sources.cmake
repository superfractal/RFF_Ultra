# Modified by Opus 5.5 on 2026-11-22, 2026-11-23
# Modified by Gemini 4 Neon on 2026-11-23, 2026-11-30
# Modified by GPT-6 on 2026-12-18, 2026-12-21, 2026-12-23


if(NOT EXISTS ${CMAKE_SOURCE_DIR}/extern/imgui/imgui.h)
    message("${RFF_HELP_SUBMODULE_IMGUI}")
    message(FATAL_ERROR "Generation Aborted.")
endif()


set(RFF_PRESET_SOURCES
        ${CMAKE_SOURCE_DIR}/src/rff2/preset/DefaultSettings.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/preset/shader/palette/ShdPalettePresets.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/preset/shader/fog/ShdFogPresets.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/preset/shader/color/ShdColorPresets.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/preset/shader/surface/ShdSurfacePresets.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/preset/shader/stripe/ShdStripePresets.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/preset/shader/bloom/ShdBloomPresets.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/preset/resolution/ResolutionPresets.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/preset/render/compute/RndComputePresets.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/preset/render/display/RndDisplayPresets.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/preset/calc/sync/ClcSyncPresets.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/preset/calc/compress/ClcCompressPresets.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/preset/calc/approx/ClcApproxPresets.cpp
)

if (RFF_HEADLESS)
    add_executable(
            RFF-headless
            ${RFF_PRESET_SOURCES}
            ${CMAKE_SOURCE_DIR}/src/rff2/preset/PresetCatalog.cpp
            ${CMAKE_SOURCE_DIR}/src/rff2/headless/HeadlessMain.cpp
            ${CMAKE_SOURCE_DIR}/src/rff2/app/IOFileNames.cpp
            ${CMAKE_SOURCE_DIR}/src/rff2/io/RFFDynamicMapBinary.cpp
            ${CMAKE_SOURCE_DIR}/src/rff2/io/RFFLocationBinary.cpp
            ${CMAKE_SOURCE_DIR}/src/rff2/io/RFFReferenceBinary.cpp
            ${CMAKE_SOURCE_DIR}/src/rff2/io/RFFSettingsText.cpp
            ${CMAKE_SOURCE_DIR}/src/rff2/mrthy/MPAInfo.cpp
            ${CMAKE_SOURCE_DIR}/src/rff2/parallel/ParallelRenderState.cpp
    )
    return()
endif ()

add_executable(
        RFF
        ${CMAKE_SOURCE_DIR}/extern/stb/deprecated/stb_image.c
        ${CMAKE_SOURCE_DIR}/extern/imgui/misc/cpp/imgui_stdlib.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/app/Main.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/io/RFFDynamicMapBinary.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/parallel/ParallelRenderState.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/mrthy/MPAInfo.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/app/FnFile.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/app/FnFractal.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/app/FnRender.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/app/FnShader.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/app/FnExplore.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/app/JuliaNavigator.cpp
        ${RFF_PRESET_SOURCES}
        ${CMAKE_SOURCE_DIR}/src/rff2/app/FnVideo.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/app/IOUtilities.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/app/IOFileNames.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/io/RFFStaticMapBinary.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/io/RFFLocationBinary.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/io/RFFReferenceBinary.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/io/RFFSettingsText.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/io/KFRColorLoader.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/vulkan/GPCIterationPalette.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/app/RFF2.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/vulkan/GPCStripe.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/vulkan/GPCFractalSurface.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/vulkan/GPCColor.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/vulkan/GPCFog.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/vulkan/GPCDownsampleForBlur.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/vulkan/GPCBloomThreshold.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/vulkan/CPCBoxBlur.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/vulkan/GPCBloom.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/vulkan/GPCNoiseReduction.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/vulkan/GPCPresent.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/app/VideoWindow.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/app/VideoWindowRenderManager.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/vulkan/CPCCombine2Map.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/vulkan/GPCStaticImage2Map.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/vulkan/CPCImageRGBA2BGR.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/app/FnPreset.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/vulkan/GPC3DFractal.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/vulkan/GPCSmoothZoom.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/vulkan/GPCResample.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/mb/MB2Locator.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/mb/MB2FastLocator.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/mb/JuliaFFT.cpp
        ${CMAKE_SOURCE_DIR}/src/rff2/io/RFFShaderBinary.cpp
)

# Keep FFT instructions and rounding rules local to the dispatched kernel.
if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    set_source_files_properties(src/rff2/mb/JuliaFFT.cpp PROPERTIES
            COMPILE_OPTIONS "-mavx2;-mfma;-mavx512f;-mavx512dq;-mprefer-vector-width=512;-fno-fast-math;-ffp-contract=off")
    set_property(SOURCE src/rff2/mb/MB2FastLocator.cpp APPEND PROPERTY COMPILE_DEFINITIONS RFF_JULIA_FFT)
endif ()
