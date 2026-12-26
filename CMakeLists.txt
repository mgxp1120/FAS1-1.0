cmake_minimum_required(VERSION 3.22)

project(ARS1
    VERSION 0.2.0
    DESCRIPTION "ARS1 (AI Resolution 1) - External DirectX 11 Upscaler"
    LANGUAGES CXX
)


option(ARS1_ENABLE_ONNXRUNTIME "Build the native RLFN ONNX Runtime backend" OFF)
set(ORT_ROOT "" CACHE PATH "Root of the extracted Microsoft.ML.OnnxRuntime.DirectML NuGet package")
set(DML_ROOT "" CACHE PATH "Root of the extracted Microsoft.AI.DirectML NuGet package")

if(ARS1_ENABLE_ONNXRUNTIME)
    if(NOT WIN32 OR NOT ORT_ROOT OR NOT DML_ROOT)
        message(FATAL_ERROR "ARS1_ENABLE_ONNXRUNTIME requires Windows, ORT_ROOT, and DML_ROOT.")
    endif()
    find_path(ARS1_ORT_INCLUDE_DIR onnxruntime_cxx_api.h
        PATHS "${ORT_ROOT}/build/native/include"
        PATH_SUFFIXES onnxruntime/core/session NO_DEFAULT_PATH)
    find_path(ARS1_ORT_DML_INCLUDE_DIR dml_provider_factory.h
        PATHS "${ORT_ROOT}/build/native/include" "${DML_ROOT}/include"
        PATH_SUFFIXES onnxruntime/core/providers/dml NO_DEFAULT_PATH)
    find_path(ARS1_DML_INCLUDE_DIR DirectML.h
        PATHS "${DML_ROOT}/include" NO_DEFAULT_PATH)
    find_library(ARS1_DML_LIBRARY DirectML
        PATHS "${DML_ROOT}/lib/x64" "${DML_ROOT}/lib/x64-win" NO_DEFAULT_PATH)
    find_library(ARS1_ORT_LIBRARY onnxruntime
        PATHS "${ORT_ROOT}/runtimes/win-x64/native" NO_DEFAULT_PATH)
    set(ARS1_ORT_RUNTIME_DIR "${ORT_ROOT}/runtimes/win-x64/native")
    set(ARS1_DML_RUNTIME "${DML_ROOT}/bin/x64-win/DirectML.dll")
    message(STATUS "RLFN ORT include: ${ARS1_ORT_INCLUDE_DIR}")
    message(STATUS "RLFN ORT DML include: ${ARS1_ORT_DML_INCLUDE_DIR}")
    message(STATUS "RLFN DirectML include: ${ARS1_DML_INCLUDE_DIR}")
    message(STATUS "RLFN DirectML import library: ${ARS1_DML_LIBRARY}")
    message(STATUS "RLFN ONNX Runtime import library: ${ARS1_ORT_LIBRARY}")
    if(NOT ARS1_ORT_INCLUDE_DIR OR NOT ARS1_ORT_DML_INCLUDE_DIR OR
       NOT ARS1_DML_INCLUDE_DIR OR NOT ARS1_DML_LIBRARY OR NOT ARS1_ORT_LIBRARY OR
       NOT EXISTS "${ARS1_ORT_RUNTIME_DIR}/onnxruntime.dll" OR
       NOT EXISTS "${ARS1_DML_RUNTIME}")
        message(FATAL_ERROR "Could not locate ONNX Runtime / DirectML headers, libraries, or runtime DLLs. Check ORT_ROOT and DML_ROOT.")
    endif()
    file(GLOB ARS1_ORT_RUNTIME_DLLS "${ARS1_ORT_RUNTIME_DIR}/*.dll")
endif()

if(NOT WIN32)
    message(FATAL_ERROR "ARS1 requires Windows 10/11 (DirectX 11 + Windows.Graphics.Capture).")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Paths containing spaces must always be quoted.
set(ARS1_FSR1_DIR "${CMAKE_CURRENT_SOURCE_DIR}/FSR 1")
set(ARS1_SMAA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/codigo-fonte do SMAA")
set(ARS1_SMAA_TEX_DIR "${ARS1_SMAA_DIR}/textura")
set(ARS1_SHADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(ARS1_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")

file(MAKE_DIRECTORY "${ARS1_GEN_DIR}")

# Helper to embed a file into a generated C++ header at build time.
function(ars1_embed_file out_var input_file output_header symbol_name)
    add_custom_command(
        OUTPUT "${output_header}"
        COMMAND "${CMAKE_COMMAND}"
            "-DINPUT_FILE=${input_file}"
            "-DOUTPUT_FILE=${output_header}"
            "-DSYMBOL_NAME=${symbol_name}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedFile.cmake"
        DEPENDS "${input_file}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedFile.cmake"
        COMMENT "Embedding \"${input_file}\""
        VERBATIM
    )
    set(${out_var} "${output_header}" PARENT_SCOPE)
endfunction()

ars1_embed_file(ARS1_EMBED_PRESENT
    "${ARS1_SHADERS_DIR}/Present.hlsl"
    "${ARS1_GEN_DIR}/EmbeddedPresentHlsl.h"
    "PRESENT_HLSL"
)

ars1_embed_file(ARS1_EMBED_FSR_EASU
    "${ARS1_SHADERS_DIR}/FsrEasu.hlsl"
    "${ARS1_GEN_DIR}/EmbeddedFsrEasuHlsl.h"
    "FSR_EASU_HLSL"
)

ars1_embed_file(ARS1_EMBED_FSR_RCAS
    "${ARS1_SHADERS_DIR}/FsrRcas.hlsl"
    "${ARS1_GEN_DIR}/EmbeddedFsrRcasHlsl.h"
    "FSR_RCAS_HLSL"
)

ars1_embed_file(ARS1_EMBED_BILINEAR
    "${ARS1_SHADERS_DIR}/Bilinear.hlsl"
    "${ARS1_GEN_DIR}/EmbeddedBilinearHlsl.h"
    "BILINEAR_HLSL"
)

ars1_embed_file(ARS1_EMBED_FFX_A
    "${ARS1_FSR1_DIR}/ffx_a.h"
    "${ARS1_GEN_DIR}/EmbeddedFfxAH.h"
    "FFX_A_H"
)

ars1_embed_file(ARS1_EMBED_FFX_FSR1
    "${ARS1_FSR1_DIR}/ffx_fsr1.h"
    "${ARS1_GEN_DIR}/EmbeddedFfxFsr1H.h"
    "FFX_FSR1_H"
)

ars1_embed_file(ARS1_EMBED_SMAA
    "${ARS1_SMAA_DIR}/SMAA.hlsl"
    "${ARS1_GEN_DIR}/EmbeddedSmaaHlsl.h"
    "SMAA_HLSL"
)

set(ARS1_GENERATED_HEADERS
    "${ARS1_EMBED_PRESENT}"
    "${ARS1_EMBED_FSR_EASU}"
    "${ARS1_EMBED_FSR_RCAS}"
    "${ARS1_EMBED_BILINEAR}"
    "${ARS1_EMBED_FFX_A}"
    "${ARS1_EMBED_FFX_FSR1}"
    "${ARS1_EMBED_SMAA}"
)

set(ARS1_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/WindowEnumerator.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/D3D11Context.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/OutputWindow.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/CaptureSession.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ShaderLibrary.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/GpuTimer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/UpscalerPipeline.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/RlfnRuntime.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/D3DInteropSelfTest.cpp"
)

set(ARS1_HEADERS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Common.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/WindowEnumerator.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/D3D11Context.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/OutputWindow.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/CaptureSession.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ShaderLibrary.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/GpuTimer.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/UpscalerPipeline.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/RlfnRuntime.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/D3DInteropSelfTest.h"
)

add_executable(ARS1
    ${ARS1_SOURCES}
    ${ARS1_HEADERS}
    ${ARS1_GENERATED_HEADERS}
)

target_include_directories(ARS1 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${ARS1_GEN_DIR}"
    "${ARS1_FSR1_DIR}"
    "${ARS1_SMAA_DIR}"
    "${ARS1_SMAA_TEX_DIR}"
)

target_compile_definitions(ARS1 PRIVATE
    UNICODE
    _UNICODE
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    _WIN32_WINNT=0x0A00
    ARS1_STAGE=2
)

if(MSVC)
    target_compile_options(ARS1 PRIVATE
        /utf-8
        /EHsc
        /W4
        /permissive-
        /Zc:__cplusplus
        $<$<CONFIG:Release>:/O2 /GL>
    )
    target_link_options(ARS1 PRIVATE
        $<$<CONFIG:Release>:/LTCG>
    )
    # Static MSVC runtime keeps ARS1.exe portable as a single binary.
    set_property(TARGET ARS1 PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
    )
endif()

target_link_libraries(ARS1 PRIVATE
    d3d11
    d3d12
    dxgi
    d3dcompiler
    magnification
    winmm
    dwmapi
    shcore
    user32
    gdi32
    windowsapp
)

if(ARS1_ENABLE_ONNXRUNTIME)
    target_compile_definitions(ARS1 PRIVATE ARS1_HAS_ONNXRUNTIME=1)
    target_include_directories(ARS1 PRIVATE
        "${ARS1_ORT_INCLUDE_DIR}"
        "${ARS1_ORT_DML_INCLUDE_DIR}"
        "${ARS1_DML_INCLUDE_DIR}")
    target_link_libraries(ARS1 PRIVATE "${ARS1_ORT_LIBRARY}" "${ARS1_DML_LIBRARY}")
    foreach(ort_dll IN LISTS ARS1_ORT_RUNTIME_DLLS)
        add_custom_command(TARGET ARS1 POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${ort_dll}" "$<TARGET_FILE_DIR:ARS1>"
            VERBATIM)
    endforeach()
    add_custom_command(TARGET ARS1 POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${ARS1_DML_RUNTIME}" "$<TARGET_FILE_DIR:ARS1>"
        VERBATIM)
endif()

set_target_properties(ARS1 PROPERTIES
    OUTPUT_NAME "ARS1"
)


# User-facing GUI launcher. The rendering engine remains a separate console-
# subsystem executable so --selftest and diagnostic CLI usage are preserved.
add_executable(FAS1 WIN32
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Launcher.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/WindowEnumerator.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/WindowEnumerator.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/Common.h"
)
target_include_directories(FAS1 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_definitions(FAS1 PRIVATE
    UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN _WIN32_WINNT=0x0A00
)
target_link_libraries(FAS1 PRIVATE user32 gdi32 comctl32 dwmapi)
set_target_properties(FAS1 PROPERTIES OUTPUT_NAME "FAS1")

if(MSVC)
    target_compile_options(FAS1 PRIVATE /utf-8 /EHsc /W4 /permissive- /Zc:__cplusplus)
    set_property(TARGET FAS1 PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
    )
endif()
