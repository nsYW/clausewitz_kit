cmake_minimum_required(VERSION 3.22)
project(clausewitz_kit LANGUAGES C CXX)

set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
if(POLICY CMP0091)
    cmake_policy(SET CMP0091 NEW)
endif()

set(ALGO_CORE_DIR   "${CMAKE_CURRENT_SOURCE_DIR}/../algo_core"   CACHE PATH "Path to algo_core repo")
set(ENGINE_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../engine_core" CACHE PATH "Path to engine_core repo")
set(SIG_ENGINE_DIR  "${CMAKE_CURRENT_SOURCE_DIR}/../sig_engine"  CACHE PATH "Path to sig_engine repo")

if(NOT TARGET algo_core)
    add_subdirectory("${ALGO_CORE_DIR}" "${CMAKE_BINARY_DIR}/algo_core")
endif()
if(NOT TARGET sig_engine)
    add_subdirectory("${SIG_ENGINE_DIR}" "${CMAKE_BINARY_DIR}/sig_engine")
endif()
if(NOT TARGET engine_core)
    add_subdirectory("${ENGINE_CORE_DIR}" "${CMAKE_BINARY_DIR}/engine_core")
endif()

add_library(clausewitz_kit STATIC
    src/mod_detect.cpp
    src/jit_x64.cpp
    src/ctfi.cpp
    src/sig_solver.cpp
    src/frame_governor_core.cpp
    src/physfs_vfs_cache.cpp
    src/metascript_expander.cpp
    src/mp_transfer.cpp
    src/asset_meta_cache.cpp
    src/save_pipeline_bridge.cpp
    src/physfs_async_save_spool.cpp
    src/vfs_dir_index.cpp
    src/deferred_checksum.cpp
    src/merkle_crc_pclmul.cpp
)
if(TARGET zlibstatic)
    target_sources(clausewitz_kit PRIVATE src/zlib_ng_bridge.cpp)
    target_include_directories(clausewitz_kit PRIVATE "${CMAKE_BINARY_DIR}/zlib-ng")
    target_link_libraries(clausewitz_kit PRIVATE zlibstatic)
endif()
target_compile_features(clausewitz_kit PUBLIC cxx_std_20)
if(MSVC)
    target_compile_options(clausewitz_kit PUBLIC /nologo /O2 /W4 /wd4324 /utf-8 /EHsc /fp:precise)
endif()
target_include_directories(clausewitz_kit PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(clausewitz_kit PUBLIC algo_core engine_core sig_engine PRIVATE user32 advapi32)

if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
    if(BUILD_TESTING)
        add_executable(test_session_lifecycle tests/test_session_lifecycle.cpp)
        target_link_libraries(test_session_lifecycle PRIVATE clausewitz_kit)
        add_test(NAME session_lifecycle COMMAND test_session_lifecycle)
        set_tests_properties(session_lifecycle PROPERTIES TIMEOUT 90)
        add_executable(test_oos_history tests/test_oos_history.cpp)
        target_link_libraries(test_oos_history PRIVATE clausewitz_kit)
        add_test(NAME oos_history COMMAND test_oos_history)
        set_tests_properties(oos_history PROPERTIES TIMEOUT 90)
    endif()
endif()
