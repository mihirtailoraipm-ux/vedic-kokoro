cmake_minimum_required(VERSION 3.16)
project("vedic-kokoro" C CXX)
include(CTest)

set(CMAKE_C_STANDARD   11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

option(VEDIC_KOKORO_BUILD_TESTS  "vedic-kokoro: build unit and duplex contract tests" ON)
option(VEDIC_KOKORO_BUILD_SERVER "vedic-kokoro: build full-duplex HTTP + WebSocket server" ON)

# ---------------------------------------------------------------------------
# Hard Execution Dependency: vedic-llama.cpp (vedic/main)
# ---------------------------------------------------------------------------
set(VEDIC_LLAMA_DIR "" CACHE PATH "Path to a local vedic-llama.cpp checkout (auto-fetched if empty)")
set(VEDIC_LLAMA_GIT_REPO "https://github.com/mihirtailoraipm-ux/vedic-llama.cpp.git" CACHE STRING "vedic-llama.cpp repository URL")
set(VEDIC_LLAMA_GIT_TAG  "vedic/main" CACHE STRING "vedic-llama.cpp branch or release tag")

if (NOT VEDIC_LLAMA_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../vedic-llama.cpp/ggml/include/ggml-vedic.h")
    get_filename_component(_SIBLING_VEDIC_LLAMA "${CMAKE_CURRENT_SOURCE_DIR}/../vedic-llama.cpp" ABSOLUTE)
    set(VEDIC_LLAMA_DIR "${_SIBLING_VEDIC_LLAMA}")
    message(STATUS "vedic-kokoro: using sibling vedic-llama.cpp at ${VEDIC_LLAMA_DIR}")
endif()

if (NOT VEDIC_LLAMA_DIR)
    include(FetchContent)
    message(STATUS "vedic-kokoro: fetching required runtime dependency ${VEDIC_LLAMA_GIT_REPO} (${VEDIC_LLAMA_GIT_TAG})")
    FetchContent_Declare(
        vedic_llama
        GIT_REPOSITORY "${VEDIC_LLAMA_GIT_REPO}"
        GIT_TAG        "${VEDIC_LLAMA_GIT_TAG}"
        GIT_SHALLOW    TRUE
    )
    FetchContent_Populate(vedic_llama)
    set(VEDIC_LLAMA_DIR "${vedic_llama_SOURCE_DIR}")
endif()

# Enforce that VEDIC_LLAMA_DIR is genuine vedic-llama.cpp (not stock llama.cpp)
if (NOT EXISTS "${VEDIC_LLAMA_DIR}/ggml/include/ggml-vedic.h")
    message(FATAL_ERROR
        "Vedic-Kokoro requires vedic-llama.cpp (https://github.com/mihirtailoraipm-ux/vedic-llama.cpp) "
        "for VQ3_H, VQ2_H, KV_NQ4_H, and ggml-vedic execution kernels.\n"
        "The path '${VEDIC_LLAMA_DIR}' does not contain ggml/include/ggml-vedic.h (stock llama.cpp cannot execute Vedic-Kokoro).")
endif()

file(READ "${VEDIC_LLAMA_DIR}/ggml/include/ggml.h" _VEDIC_GGML_H)
if (NOT _VEDIC_GGML_H MATCHES "GGML_TYPE_VQ3_H")
    message(FATAL_ERROR
        "Vedic-Kokoro requires vedic-llama.cpp with GGML_TYPE_VQ3_H and GGML_TYPE_KV_NQ4_H support.\n"
        "Please update '${VEDIC_LLAMA_DIR}' to vedic/main.")
endif()

# Configure vedic-llama.cpp libraries only (skip its own tools/tests/examples)
set(GGML_VEDIC           ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON   ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP      OFF CACHE BOOL "" FORCE)

add_subdirectory("${VEDIC_LLAMA_DIR}" "${CMAKE_BINARY_DIR}/vedic-llama")

set(LLAMA_VERSION_BASE  "1.0.0")
set(LLAMA_VERSION_MAJOR "1")

find_package(Threads REQUIRED)

# 1. Zero-dependency C11 Vedic Audio DSP & Duplex Spinal Reflex library
add_library(vedic-audio
    src/vedic-audio.c
    include/vedic-audio.h
)
if (BUILD_SHARED_LIBS)
    set_target_properties(vedic-audio PROPERTIES POSITION_INDEPENDENT_CODE ON WINDOWS_EXPORT_ALL_SYMBOLS ON)
    target_compile_definitions(vedic-audio PRIVATE GGML_BUILD)
    target_compile_definitions(vedic-audio PUBLIC  GGML_SHARED)
endif()
target_compile_definitions(vedic-audio PUBLIC GGML_USE_VEDIC _USE_MATH_DEFINES)
target_include_directories(vedic-audio PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${VEDIC_LLAMA_DIR}/ggml/include
)
target_link_libraries(vedic-audio PUBLIC ggml-base ggml)

# 2. Vedic-Kokoro Multimodal TTS & Voice Manifold Engine (mtmd)
add_subdirectory(tools/mtmd)
target_include_directories(mtmd PRIVATE ${VEDIC_LLAMA_DIR}/src)

# 3. CLI Speech Synthesizer: vedic-kokoro-tts
add_executable(vedic-kokoro-tts tools/tts/tts.cpp)
target_include_directories(vedic-kokoro-tts PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/tools/mtmd)
target_link_libraries(vedic-kokoro-tts PRIVATE llama-common mtmd vedic-audio Threads::Threads)

# 4. Standalone --vedic-preset tts-edge Quantizer: vedic-kokoro-quantize
add_executable(vedic-kokoro-quantize tools/quantize/vedic-kokoro-quantize.cpp)
target_include_directories(vedic-kokoro-quantize PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(vedic-kokoro-quantize PRIVATE ggml llama vedic-audio)

# 5. Full-Duplex /v1/realtime & OpenAI /v1/audio/speech Server: vedic-kokoro-server
if (VEDIC_KOKORO_BUILD_SERVER)
    set(_VEDIC_UI_DIR "${CMAKE_BINARY_DIR}/ui-stub")
    file(MAKE_DIRECTORY "${_VEDIC_UI_DIR}")
    file(WRITE "${_VEDIC_UI_DIR}/ui.h"
"#pragma once\n"
"#include <array>\n"
"#include <string>\n"
"struct llama_ui_asset {\n"
"    std::string name;\n"
"    const unsigned char * data;\n"
"    std::size_t size;\n"
"    std::string etag;\n"
"    std::string type;\n"
"};\n"
"const llama_ui_asset * llama_ui_find_asset(const std::string & name);\n"
"bool llama_ui_use_gzip();\n"
"const std::array<llama_ui_asset, 0> & llama_ui_get_assets();\n")
    file(WRITE "${_VEDIC_UI_DIR}/ui.cpp"
"#include \"ui.h\"\n"
"const llama_ui_asset * llama_ui_find_asset(const std::string & name) { (void)name; return nullptr; }\n"
"const std::array<llama_ui_asset, 0> & llama_ui_get_assets() { static const std::array<llama_ui_asset, 0> empty{}; return empty; }\n"
"bool llama_ui_use_gzip() { return false; }\n")
    add_custom_target(llama-ui-assets)
    add_library(llama-ui STATIC "${_VEDIC_UI_DIR}/ui.cpp" "${_VEDIC_UI_DIR}/ui.h")
    target_compile_features(llama-ui PRIVATE cxx_std_17)
    if (BUILD_SHARED_LIBS)
        set_target_properties(llama-ui PROPERTIES POSITION_INDEPENDENT_CODE ON)
    endif()
    target_include_directories(llama-ui PUBLIC "${_VEDIC_UI_DIR}")
    add_subdirectory(tools/server)
endif()

# 6. Verification & Contract Tests
if (VEDIC_KOKORO_BUILD_TESTS)
    add_executable(test-vedic-audio tests/test-vedic-audio.cpp)
    target_link_libraries(test-vedic-audio PRIVATE vedic-audio ggml)
    add_test(NAME test-vedic-audio COMMAND test-vedic-audio)

    add_executable(test-vedic-tts-ssml tests/test-vedic-tts-ssml.cpp)
    target_link_libraries(test-vedic-tts-ssml PRIVATE mtmd vedic-audio)
    add_test(NAME test-vedic-tts-ssml COMMAND test-vedic-tts-ssml)

    if (VEDIC_KOKORO_BUILD_SERVER)
        add_executable(test-vedic-duplex tests/test-vedic-duplex.cpp)
        target_include_directories(test-vedic-duplex PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools/server ${CMAKE_CURRENT_SOURCE_DIR}/tools/mtmd)
        target_link_libraries(test-vedic-duplex PRIVATE server-context mtmd llama-common vedic-audio)
        add_test(NAME test-vedic-duplex COMMAND test-vedic-duplex)
    endif()
endif()
