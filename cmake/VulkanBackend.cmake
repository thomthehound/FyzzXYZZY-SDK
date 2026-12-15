# SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
# SPDX-License-Identifier: Apache-2.0

if(FYZZXYZZY_BUILD_VULKAN)
  find_package(Vulkan 1.3 REQUIRED)

  # The Vulkan SDK DXC emits SPIR-V; another DXC in PATH may not.
  function(fyzzxyzzy_require_spirv_dxc)
    find_program(FYZZXYZZY_SPIRV_DXC NAMES dxc
      HINTS "$ENV{VULKAN_SDK}/Bin" REQUIRED)
    set(_probe_source "${CMAKE_CURRENT_BINARY_DIR}/fyzzxyzzy-spirv-compiler-check.hlsl")
    set(_probe_binary "${CMAKE_CURRENT_BINARY_DIR}/fyzzxyzzy-spirv-compiler-check.spv")
    file(WRITE "${_probe_source}"
      "RWByteAddressBuffer result : register(u0);\n"
      "[numthreads(1,1,1)] void main(uint3 tid : SV_DispatchThreadID) { result.Store(0, tid.x); }\n")
    execute_process(
      COMMAND "${FYZZXYZZY_SPIRV_DXC}" -spirv -fspv-target-env=vulkan1.1
        -T cs_6_0 -E main -Fo "${_probe_binary}" "${_probe_source}"
      RESULT_VARIABLE _probe_result
      OUTPUT_VARIABLE _probe_stdout
      ERROR_VARIABLE _probe_stderr)
    if(NOT _probe_result STREQUAL "0" OR NOT EXISTS "${_probe_binary}")
      message(FATAL_ERROR
        "Vulkan shaders require a DXC compiler with SPIR-V support. "
        "Selected: ${FYZZXYZZY_SPIRV_DXC}. "
        "Set FYZZXYZZY_SPIRV_DXC to the Vulkan SDK compiler "
        "(typically $ENV{VULKAN_SDK}/Bin/dxc.exe).\n"
        "${_probe_stdout}\n${_probe_stderr}")
    endif()
    file(READ "${_probe_binary}" _probe_magic LIMIT 4 HEX)
    if(NOT _probe_magic STREQUAL "03022307")
      message(FATAL_ERROR
        "The selected DXC did not emit SPIR-V: ${FYZZXYZZY_SPIRV_DXC}")
    endif()
  endfunction()

  add_library(fyzzxyzzy_compute STATIC src/compute_vulkan.cpp)
  add_library(FyzzXYZZY::Compute ALIAS fyzzxyzzy_compute)
  target_compile_features(fyzzxyzzy_compute PUBLIC cxx_std_23)
  target_include_directories(fyzzxyzzy_compute PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  )
  target_link_libraries(fyzzxyzzy_compute PRIVATE Vulkan::Vulkan)
  set_target_properties(fyzzxyzzy_compute PROPERTIES POSITION_INDEPENDENT_CODE ON)
  if(BUILD_TESTING)
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_compute_readback_ownership_vulkan
      SOURCES tests/compute_readback_ownership.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES FyzzXYZZY::Compute)
  endif()

  # These independent physics demonstrations are not translations of PhysX
  # GPU algorithms or orchestration. Do not link them into the SDK by default.
  option(FYZZXYZZY_ENABLE_GPU_PHYSICS_PROTOTYPES
    "Build non-PhysX experimental Vulkan physics demonstrations" OFF)
  if(FYZZXYZZY_ENABLE_GPU_PHYSICS_PROTOTYPES)
    target_sources(fyzzxyzzy_compute PRIVATE src/floor_contact.cpp)
    add_library(fyzzxyzzy_vulkan_world STATIC src/world_vulkan.cpp)
    add_library(FyzzXYZZY::VulkanWorld ALIAS fyzzxyzzy_vulkan_world)
    target_compile_features(fyzzxyzzy_vulkan_world PUBLIC cxx_std_23)
    target_include_directories(fyzzxyzzy_vulkan_world PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    )
    target_link_libraries(fyzzxyzzy_vulkan_world PUBLIC
      FyzzXYZZY::Core FyzzXYZZY::Compute
    )
  endif()

  fyzzxyzzy_add_native_gpu_libraries(
    fyzzxyzzy_source_gpu_primitives
    fyzzxyzzy_native_gpu_world FyzzXYZZY::NativeGpuWorld FyzzXYZZY::Compute)

  if(BUILD_TESTING AND NOT FYZZXYZZY_ENABLE_PHYSX_SOURCE
     AND FYZZXYZZY_BUILD_SOURCE_GPU_TESTS)
    fyzzxyzzy_require_spirv_dxc()
      # Verify a physically fixed 32-lane subgroup through actual shader execution.
      set(FYZZXYZZY_WAVE32_SPV
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/native_wave32_contract.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_WAVE32_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/native_wave32_contract.hlsl" cs_6_6 main)
      add_custom_target(fyzzxyzzy_wave32_spv DEPENDS "${FYZZXYZZY_WAVE32_SPV}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_wave32_contract
        SOURCES tests/native_wave32_contract.cpp
        LIBRARIES FyzzXYZZY::Compute
        DEPENDS fyzzxyzzy_wave32_spv
        ARGS "${FYZZXYZZY_WAVE32_SPV}")

    set(FYZZXYZZY_INDEPENDENT_D32_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_fill_d32_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_INDEPENDENT_D32_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_fill_d32_native.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_independent_source_d32_spv
      DEPENDS "${FYZZXYZZY_INDEPENDENT_D32_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_source_gpu_d32_independent
      SOURCES tests/physx_gpu_source_fill_d32_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_independent_source_d32_spv
      ARGS "${FYZZXYZZY_INDEPENDENT_D32_SPV}")
    set_tests_properties(fyzzxyzzy_source_gpu_d32_independent PROPERTIES
      SKIP_RETURN_CODE 77)
    set(FYZZXYZZY_INDEPENDENT_AABB_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_translate_aabbs.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_INDEPENDENT_AABB_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_translate_aabbs.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_independent_source_aabb_spv
      DEPENDS "${FYZZXYZZY_INDEPENDENT_AABB_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_source_gpu_aabb_independent
      SOURCES tests/physx_gpu_aabb_encoding.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_independent_source_aabb_spv
      ARGS "${FYZZXYZZY_INDEPENDENT_AABB_SPV}")
    # Original PxgBroadPhaseDesc is now SDK-owned, not an upstream fixture.
    set(FYZZXYZZY_OWNED_OVERLAP_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_overlap_work_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_OVERLAP_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_overlap_work_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_OWNED_SCAN_FIRST_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_overlap_prefix_first_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_SCAN_FIRST_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_overlap_prefix_first_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_OWNED_SCAN_SECOND_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_overlap_prefix_second_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_SCAN_SECOND_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_overlap_prefix_second_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_OWNED_PAIRS_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_newbounds_pairs_wave_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_PAIRS_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_newbounds_pairs_wave_native.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_owned_source_sap_shaders DEPENDS
      ${FYZZXYZZY_OWNED_OVERLAP_SPV}
      ${FYZZXYZZY_OWNED_SCAN_FIRST_SPV}
      ${FYZZXYZZY_OWNED_SCAN_SECOND_SPV}
      ${FYZZXYZZY_OWNED_PAIRS_SPV})
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_source_gpu_overlap_independent
      SOURCES tests/physx_gpu_source_overlap_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_source_sap_shaders
      ARGS "${FYZZXYZZY_OWNED_OVERLAP_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_source_gpu_scan_independent
      SOURCES tests/physx_gpu_source_overlap_prefix_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_source_sap_shaders
      ARGS "${FYZZXYZZY_OWNED_SCAN_FIRST_SPV}" "${FYZZXYZZY_OWNED_SCAN_SECOND_SPV}")
    set_tests_properties(fyzzxyzzy_source_gpu_scan_independent PROPERTIES
      SKIP_RETURN_CODE 77)
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_source_gpu_pairs_independent
      SOURCES tests/physx_gpu_source_newbounds_pairs_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_source_sap_shaders
      ARGS "${FYZZXYZZY_OWNED_PAIRS_SPV}")
    set_tests_properties(fyzzxyzzy_source_gpu_pairs_independent PROPERTIES
      SKIP_RETURN_CODE 77)
    # Source-owned SAP incremental/created GPU work uses the original
    # PxgBroadPhaseDesc and native backend, without a reference PhysX ABI.
    set(FYZZXYZZY_OWNED_CREATED_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_created_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_CREATED_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_created_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_OWNED_COUNT_FIRST_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_incremental_counts_first_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_COUNT_FIRST_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_incremental_counts_first_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_OWNED_COUNT_SECOND_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_incremental_counts_second_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_COUNT_SECOND_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_incremental_counts_second_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_OWNED_HIST_FIRST_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_endpoint_histograms_first_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_HIST_FIRST_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_endpoint_histograms_first_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_OWNED_HIST_SECOND_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_endpoint_histograms_second_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_HIST_SECOND_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_endpoint_histograms_second_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_OWNED_INCREMENTAL_PAIRS_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_incremental_pairs_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_INCREMENTAL_PAIRS_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_incremental_pairs_native.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_owned_sap_incremental_shaders DEPENDS
      ${FYZZXYZZY_OWNED_CREATED_SPV}
      ${FYZZXYZZY_OWNED_COUNT_FIRST_SPV}
      ${FYZZXYZZY_OWNED_COUNT_SECOND_SPV}
      ${FYZZXYZZY_OWNED_HIST_FIRST_SPV}
      ${FYZZXYZZY_OWNED_HIST_SECOND_SPV}
      ${FYZZXYZZY_OWNED_INCREMENTAL_PAIRS_SPV}
    )
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_sap_created
      SOURCES tests/physx_gpu_source_sap_created_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_sap_incremental_shaders
      ARGS "${FYZZXYZZY_OWNED_CREATED_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_sap_counts
      SOURCES tests/physx_gpu_source_sap_incremental_counts_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_sap_incremental_shaders
      ARGS "${FYZZXYZZY_OWNED_COUNT_FIRST_SPV}" "${FYZZXYZZY_OWNED_COUNT_SECOND_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_sap_hist
      SOURCES tests/physx_gpu_source_sap_endpoint_histograms_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_sap_incremental_shaders
      ARGS "${FYZZXYZZY_OWNED_HIST_FIRST_SPV}" "${FYZZXYZZY_OWNED_HIST_SECOND_SPV}")
    set_tests_properties(fyzzxyzzy_owned_sap_hist PROPERTIES
      SKIP_RETURN_CODE 77)
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_sap_incremental_pairs
      SOURCES tests/physx_gpu_source_sap_incremental_pairs_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_sap_incremental_shaders
      ARGS "${FYZZXYZZY_OWNED_INCREMENTAL_PAIRS_SPV}")
    set_tests_properties(fyzzxyzzy_owned_sap_incremental_pairs PROPERTIES
      SKIP_RETURN_CODE 77)
    # Original SAP rank, projection, changed and removed handle kernels.
    # All layout declarations and stage implementations belong to this SDK.
    set(FYZZXYZZY_OWNED_SAPBOX_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sapbox_indices_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_SAPBOX_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sapbox_indices_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_OWNED_REMOVED_MARK_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_mark_removed_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_REMOVED_MARK_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_mark_removed_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_OWNED_REMOVED_PROJ_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_remove_projections_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_REMOVED_PROJ_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_remove_projections_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_OWNED_UPDATED_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_updated_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_UPDATED_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_updated_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_OWNED_RADIX_INIT_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_init_ranks_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_RADIX_INIT_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_init_ranks_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_OWNED_RADIX_COUNT_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_radix_count_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_RADIX_COUNT_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_radix_count_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_OWNED_RADIX_SCATTER_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_radix_scatter_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_RADIX_SCATTER_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_radix_scatter_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_OWNED_RADIX_GATHER_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_gather_handles_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_RADIX_GATHER_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_gather_handles_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_OWNED_RADIX_COUNT_WAVE_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_radix_count_wave_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_RADIX_COUNT_WAVE_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_radix_count_wave_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_OWNED_RADIX_SCATTER_WAVE_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_radix_scatter_wave_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_RADIX_SCATTER_WAVE_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_radix_scatter_wave_native.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_owned_sap_sort_shaders DEPENDS
      ${FYZZXYZZY_OWNED_SAPBOX_SPV}
      ${FYZZXYZZY_OWNED_REMOVED_MARK_SPV}
      ${FYZZXYZZY_OWNED_REMOVED_PROJ_SPV}
      ${FYZZXYZZY_OWNED_UPDATED_SPV}
      ${FYZZXYZZY_OWNED_RADIX_INIT_SPV}
      ${FYZZXYZZY_OWNED_RADIX_COUNT_SPV}
      ${FYZZXYZZY_OWNED_RADIX_SCATTER_SPV}
      ${FYZZXYZZY_OWNED_RADIX_GATHER_SPV}
      ${FYZZXYZZY_OWNED_RADIX_COUNT_WAVE_SPV}
      ${FYZZXYZZY_OWNED_RADIX_SCATTER_WAVE_SPV}
    )
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_sap_sapbox
      SOURCES tests/physx_gpu_source_sapbox_indices_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_sap_sort_shaders
      ARGS "${FYZZXYZZY_OWNED_SAPBOX_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_sap_removed
      SOURCES tests/physx_gpu_source_sap_removed_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_sap_sort_shaders
      ARGS "${FYZZXYZZY_OWNED_REMOVED_MARK_SPV}" "${FYZZXYZZY_OWNED_REMOVED_PROJ_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_sap_updated
      SOURCES tests/physx_gpu_source_sap_updated_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_sap_sort_shaders
      ARGS "${FYZZXYZZY_OWNED_UPDATED_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_sap_radix
      SOURCES tests/physx_gpu_source_sap_radix_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_sap_sort_shaders
      ARGS "${FYZZXYZZY_OWNED_RADIX_INIT_SPV}" "${FYZZXYZZY_OWNED_RADIX_COUNT_SPV}" "${FYZZXYZZY_OWNED_RADIX_SCATTER_SPV}" "${FYZZXYZZY_OWNED_RADIX_GATHER_SPV}" "${FYZZXYZZY_OWNED_RADIX_COUNT_WAVE_SPV}" "${FYZZXYZZY_OWNED_RADIX_SCATTER_WAVE_SPV}")
    add_custom_target(fyzzxyzzy_owned_sap_radix_profile
      COMMAND "${CMAKE_COMMAND}" -E env FYZZXYZZY_VULKAN_REQUIRE_HARDWARE=1
        "$<TARGET_FILE:fyzzxyzzy_owned_sap_radix>"
        "${FYZZXYZZY_OWNED_RADIX_INIT_SPV}"
        "${FYZZXYZZY_OWNED_RADIX_COUNT_SPV}"
        "${FYZZXYZZY_OWNED_RADIX_SCATTER_SPV}"
        "${FYZZXYZZY_OWNED_RADIX_GATHER_SPV}"
        "${FYZZXYZZY_OWNED_RADIX_COUNT_WAVE_SPV}"
        "${FYZZXYZZY_OWNED_RADIX_SCATTER_WAVE_SPV}"
        --benchmark-alternating
      DEPENDS fyzzxyzzy_owned_sap_radix
      USES_TERMINAL VERBATIM)
    # Original source GPU region create and histogram kernels.
    set(FYZZXYZZY_OWNED_REGION_CREATE_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_region_create_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_REGION_CREATE_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_region_create_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_OWNED_REGION_HIST_FIRST_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_region_histogram_first_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_REGION_HIST_FIRST_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_region_histogram_first_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_OWNED_REGION_HIST_WAVE_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_region_histogram_wave_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_REGION_HIST_WAVE_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_region_histogram_wave_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_OWNED_REGION_HIST_SECOND_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_region_histogram_second_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_REGION_HIST_SECOND_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_region_histogram_second_native.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_owned_region_shaders DEPENDS
      "${FYZZXYZZY_OWNED_REGION_CREATE_SPV}"
      "${FYZZXYZZY_OWNED_REGION_HIST_FIRST_SPV}"
      "${FYZZXYZZY_OWNED_REGION_HIST_WAVE_SPV}"
      "${FYZZXYZZY_OWNED_REGION_HIST_SECOND_SPV}"
    )
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_region_histograms
      SOURCES tests/physx_gpu_source_region_histograms_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_region_shaders
      ARGS "${FYZZXYZZY_OWNED_REGION_HIST_FIRST_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_WAVE_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_SECOND_SPV}")
    set_tests_properties(fyzzxyzzy_owned_region_histograms PROPERTIES SKIP_RETURN_CODE 77)
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_region_create
      SOURCES tests/physx_gpu_source_region_create_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_region_shaders
      ARGS "${FYZZXYZZY_INDEPENDENT_D32_SPV}" "${FYZZXYZZY_OWNED_REGION_CREATE_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_FIRST_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_WAVE_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_SECOND_SPV}")
    set_tests_properties(fyzzxyzzy_owned_region_create PROPERTIES SKIP_RETURN_CODE 77)

    set(FYZZXYZZY_OWNED_CLEAR_NEW_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_clear_new_flags_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_CLEAR_NEW_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_clear_new_flags_native.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_owned_clear_new_shader
      DEPENDS "${FYZZXYZZY_OWNED_CLEAR_NEW_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_clear_new
      SOURCES tests/physx_gpu_source_clear_new_flags_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_clear_new_shader
      ARGS "${FYZZXYZZY_OWNED_CLEAR_NEW_SPV}")

    set(FYZZXYZZY_OWNED_REPORT_SPV_OUTPUTS "")
    foreach(_report_pass IN ITEMS first second copy first_wave second_wave)
      if(_report_pass MATCHES "wave")
        set(_report_model cs_6_6)
      else()
        set(_report_model cs_6_0)
      endif()
      set(_report_src "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_report_${_report_pass}_native.hlsl")
      set(_report_bin "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_report_${_report_pass}_native.spv")
      fyzzxyzzy_compile_hlsl("${_report_bin}" "${_report_src}" "${_report_model}" main
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_report_multi_root_common.hlsli")
      list(APPEND FYZZXYZZY_OWNED_REPORT_SPV_OUTPUTS "${_report_bin}")
    endforeach()
    add_custom_target(fyzzxyzzy_owned_report_shaders
      DEPENDS ${FYZZXYZZY_OWNED_REPORT_SPV_OUTPUTS})
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_reports
      SOURCES tests/physx_gpu_source_report_multi_root_independent.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_report_shaders
      ARGS ${FYZZXYZZY_OWNED_REPORT_SPV_OUTPUTS})

    set(FYZZXYZZY_OWNED_PAIR_PRODUCER_SPV_FILES "")
    foreach(_pair_shader IN ITEMS
      physx_sap_overlap_work_native
      physx_sap_overlap_prefix_first_native
      physx_sap_overlap_prefix_second_native
      physx_sap_newbounds_pairs_wave_native)
      set(_source "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/${_pair_shader}.hlsl")
      set(_output "${CMAKE_CURRENT_BINARY_DIR}/kernels/${_pair_shader}_owned.spv")
      fyzzxyzzy_compile_hlsl("${_output}" "${_source}" cs_6_0 main)
      list(APPEND FYZZXYZZY_OWNED_PAIR_PRODUCER_SPV_FILES "${_output}")
    endforeach()
    add_custom_target(fyzzxyzzy_owned_pair_producer_shaders
      DEPENDS ${FYZZXYZZY_OWNED_PAIR_PRODUCER_SPV_FILES})
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_pairs_to_sc
      SOURCES tests/physx_gpu_source_pairs_to_sc_independent.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_pair_producer_shaders fyzzxyzzy_owned_report_shaders
      ARGS ${FYZZXYZZY_OWNED_PAIR_PRODUCER_SPV_FILES} ${FYZZXYZZY_OWNED_REPORT_SPV_OUTPUTS})

    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_source_roots
      SOURCES tests/physx_gpu_source_roots_independent.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES fyzzxyzzy_source_gpu_primitives)

    fyzzxyzzy_add_gpu_test(fyzzxyzzy_original_gpu_heap_independent
      SOURCES tests/physx_original_gpu_heap_independent.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_port"
      LIBRARIES fyzzxyzzy_physx_original_gpu_heap fyzzxyzzy_source_gpu_primitives)

    fyzzxyzzy_add_gpu_test(fyzzxyzzy_sap_source_members_independent
      SOURCES tests/physx_gpu_sap_source_members_independent.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_port"
      LIBRARIES fyzzxyzzy_physx_original_gpu_heap fyzzxyzzy_source_gpu_primitives)

    fyzzxyzzy_add_gpu_test(fyzzxyzzy_sap_dma_up_independent
      SOURCES tests/physx_gpu_sap_dma_up_independent.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_port"
      LIBRARIES fyzzxyzzy_physx_original_gpu_heap fyzzxyzzy_source_gpu_primitives)

    set_tests_properties(fyzzxyzzy_owned_pairs_to_sc PROPERTIES SKIP_RETURN_CODE 77)


    set(FYZZXYZZY_OWNED_TRANSLATE_AABBS_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_translate_aabbs_owned.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_TRANSLATE_AABBS_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_translate_aabbs.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_owned_translate_aabbs_shader
      DEPENDS "${FYZZXYZZY_OWNED_TRANSLATE_AABBS_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_translate_aabbs
      SOURCES tests/physx_gpu_cuda_aabb_launch.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_translate_aabbs_shader
      ARGS "${FYZZXYZZY_OWNED_TRANSLATE_AABBS_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_sap_gpu_created_frame
      SOURCES tests/physx_gpu_sap_owned_created_frame_independent.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_port"
      LIBRARIES fyzzxyzzy_physx_original_gpu_heap fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_translate_aabbs_shader fyzzxyzzy_owned_sap_incremental_shaders
      ARGS "${FYZZXYZZY_OWNED_TRANSLATE_AABBS_SPV}" "${FYZZXYZZY_OWNED_CREATED_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_sap_gpu_endpoint_history
      SOURCES tests/physx_gpu_sap_owned_created_radix_independent.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_port"
      LIBRARIES fyzzxyzzy_physx_original_gpu_heap fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_translate_aabbs_shader fyzzxyzzy_owned_sap_incremental_shaders fyzzxyzzy_owned_sap_sort_shaders
      ARGS "${FYZZXYZZY_OWNED_TRANSLATE_AABBS_SPV}" "${FYZZXYZZY_OWNED_CREATED_SPV}" "${FYZZXYZZY_OWNED_RADIX_INIT_SPV}" "${FYZZXYZZY_OWNED_RADIX_COUNT_SPV}" "${FYZZXYZZY_OWNED_RADIX_SCATTER_SPV}" "${FYZZXYZZY_OWNED_RADIX_GATHER_SPV}" "${FYZZXYZZY_OWNED_SAPBOX_SPV}" "${FYZZXYZZY_OWNED_HIST_FIRST_SPV}" "${FYZZXYZZY_OWNED_HIST_SECOND_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_sap_gpu_region_prefix
      SOURCES tests/physx_gpu_sap_owned_region_prefix_independent.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_port"
      LIBRARIES fyzzxyzzy_physx_original_gpu_heap fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_translate_aabbs_shader fyzzxyzzy_owned_sap_incremental_shaders fyzzxyzzy_owned_sap_sort_shaders fyzzxyzzy_owned_region_shaders fyzzxyzzy_independent_source_d32_spv
      ARGS "${FYZZXYZZY_OWNED_TRANSLATE_AABBS_SPV}" "${FYZZXYZZY_OWNED_CREATED_SPV}" "${FYZZXYZZY_OWNED_RADIX_INIT_SPV}" "${FYZZXYZZY_OWNED_RADIX_COUNT_SPV}" "${FYZZXYZZY_OWNED_RADIX_SCATTER_SPV}" "${FYZZXYZZY_OWNED_RADIX_GATHER_SPV}" "${FYZZXYZZY_OWNED_SAPBOX_SPV}" "${FYZZXYZZY_OWNED_HIST_FIRST_SPV}" "${FYZZXYZZY_OWNED_HIST_SECOND_SPV}" "${FYZZXYZZY_INDEPENDENT_D32_SPV}" "${FYZZXYZZY_OWNED_REGION_CREATE_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_FIRST_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_WAVE_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_SECOND_SPV}")
    # Original source active-list compute variants, independent of PhysX source.
    foreach(_pass IN ITEMS writeout compute_wave compute_portable output)
      if(_pass STREQUAL "compute_wave")
        set(_source compute)
        set(_flag 1)
        set(_profile cs_6_6)
      elseif(_pass STREQUAL "compute_portable")
        set(_source compute)
        set(_flag 0)
        set(_profile cs_6_0)
      else()
        set(_source ${_pass})
        set(_flag 0)
        set(_profile cs_6_0)
      endif()
      set(FYZZXYZZY_OWNED_ACTIVE_${_pass}_SPV
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_active_${_pass}_owned.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OWNED_ACTIVE_${_pass}_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_active_${_source}_native.hlsl" ${_profile} main
        FLAGS -DFYZZXYZZY_ACTIVE_REGION_WAVE=${_flag})
    endforeach()
    add_custom_target(fyzzxyzzy_owned_active_shaders DEPENDS
      "${FYZZXYZZY_OWNED_ACTIVE_writeout_SPV}"
      "${FYZZXYZZY_OWNED_ACTIVE_compute_wave_SPV}"
      "${FYZZXYZZY_OWNED_ACTIVE_compute_portable_SPV}"
      "${FYZZXYZZY_OWNED_ACTIVE_output_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_sap_gpu_new_pairs
      SOURCES tests/physx_gpu_sap_owned_new_pairs_independent.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_port"
      LIBRARIES fyzzxyzzy_physx_original_gpu_heap fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_translate_aabbs_shader fyzzxyzzy_owned_sap_incremental_shaders fyzzxyzzy_owned_sap_sort_shaders fyzzxyzzy_owned_region_shaders fyzzxyzzy_independent_source_d32_spv fyzzxyzzy_owned_active_shaders fyzzxyzzy_owned_source_sap_shaders
      ARGS "${FYZZXYZZY_OWNED_TRANSLATE_AABBS_SPV}" "${FYZZXYZZY_OWNED_CREATED_SPV}" "${FYZZXYZZY_OWNED_RADIX_INIT_SPV}" "${FYZZXYZZY_OWNED_RADIX_COUNT_SPV}" "${FYZZXYZZY_OWNED_RADIX_SCATTER_SPV}" "${FYZZXYZZY_OWNED_RADIX_GATHER_SPV}" "${FYZZXYZZY_OWNED_SAPBOX_SPV}" "${FYZZXYZZY_OWNED_HIST_FIRST_SPV}" "${FYZZXYZZY_OWNED_HIST_SECOND_SPV}" "${FYZZXYZZY_INDEPENDENT_D32_SPV}" "${FYZZXYZZY_OWNED_REGION_CREATE_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_FIRST_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_WAVE_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_SECOND_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_writeout_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_compute_wave_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_compute_portable_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_output_SPV}" "${FYZZXYZZY_OWNED_OVERLAP_SPV}" "${FYZZXYZZY_OWNED_SCAN_FIRST_SPV}" "${FYZZXYZZY_OWNED_SCAN_SECOND_SPV}" "${FYZZXYZZY_OWNED_PAIRS_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_sap_gpu_report_fetch
      SOURCES tests/physx_gpu_sap_owned_report_fetch_independent.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_port"
      LIBRARIES fyzzxyzzy_physx_original_gpu_heap fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_translate_aabbs_shader fyzzxyzzy_owned_sap_incremental_shaders fyzzxyzzy_owned_sap_sort_shaders fyzzxyzzy_owned_region_shaders fyzzxyzzy_independent_source_d32_spv fyzzxyzzy_owned_active_shaders fyzzxyzzy_owned_source_sap_shaders fyzzxyzzy_owned_report_shaders
      ARGS "${FYZZXYZZY_OWNED_TRANSLATE_AABBS_SPV}" "${FYZZXYZZY_OWNED_CREATED_SPV}" "${FYZZXYZZY_OWNED_RADIX_INIT_SPV}" "${FYZZXYZZY_OWNED_RADIX_COUNT_SPV}" "${FYZZXYZZY_OWNED_RADIX_SCATTER_SPV}" "${FYZZXYZZY_OWNED_RADIX_GATHER_SPV}" "${FYZZXYZZY_OWNED_SAPBOX_SPV}" "${FYZZXYZZY_OWNED_HIST_FIRST_SPV}" "${FYZZXYZZY_OWNED_HIST_SECOND_SPV}" "${FYZZXYZZY_INDEPENDENT_D32_SPV}" "${FYZZXYZZY_OWNED_REGION_CREATE_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_FIRST_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_WAVE_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_SECOND_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_writeout_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_compute_wave_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_compute_portable_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_output_SPV}" "${FYZZXYZZY_OWNED_OVERLAP_SPV}" "${FYZZXYZZY_OWNED_SCAN_FIRST_SPV}" "${FYZZXYZZY_OWNED_SCAN_SECOND_SPV}" "${FYZZXYZZY_OWNED_PAIRS_SPV}" ${FYZZXYZZY_OWNED_REPORT_SPV_OUTPUTS})
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_sap_gpu_removed_history
      SOURCES tests/physx_gpu_sap_owned_removed_history_independent.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_port"
      LIBRARIES fyzzxyzzy_physx_original_gpu_heap fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_translate_aabbs_shader fyzzxyzzy_owned_sap_incremental_shaders fyzzxyzzy_owned_sap_sort_shaders fyzzxyzzy_owned_region_shaders fyzzxyzzy_independent_source_d32_spv fyzzxyzzy_owned_active_shaders fyzzxyzzy_owned_source_sap_shaders fyzzxyzzy_owned_report_shaders
      ARGS "${FYZZXYZZY_OWNED_TRANSLATE_AABBS_SPV}" "${FYZZXYZZY_OWNED_CREATED_SPV}" "${FYZZXYZZY_OWNED_RADIX_INIT_SPV}" "${FYZZXYZZY_OWNED_RADIX_COUNT_SPV}" "${FYZZXYZZY_OWNED_RADIX_SCATTER_SPV}" "${FYZZXYZZY_OWNED_RADIX_GATHER_SPV}" "${FYZZXYZZY_OWNED_SAPBOX_SPV}" "${FYZZXYZZY_OWNED_HIST_FIRST_SPV}" "${FYZZXYZZY_OWNED_HIST_SECOND_SPV}" "${FYZZXYZZY_INDEPENDENT_D32_SPV}" "${FYZZXYZZY_OWNED_REGION_CREATE_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_FIRST_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_WAVE_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_SECOND_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_writeout_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_compute_wave_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_compute_portable_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_output_SPV}" "${FYZZXYZZY_OWNED_OVERLAP_SPV}" "${FYZZXYZZY_OWNED_SCAN_FIRST_SPV}" "${FYZZXYZZY_OWNED_SCAN_SECOND_SPV}" "${FYZZXYZZY_OWNED_PAIRS_SPV}" ${FYZZXYZZY_OWNED_REPORT_SPV_OUTPUTS} "${FYZZXYZZY_OWNED_REMOVED_MARK_SPV}" "${FYZZXYZZY_OWNED_REMOVED_PROJ_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_sap_gpu_removal_compaction
      SOURCES tests/physx_gpu_sap_owned_removal_compaction_independent.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_port"
      LIBRARIES fyzzxyzzy_physx_original_gpu_heap fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_translate_aabbs_shader fyzzxyzzy_owned_sap_incremental_shaders fyzzxyzzy_owned_sap_sort_shaders fyzzxyzzy_owned_region_shaders fyzzxyzzy_independent_source_d32_spv fyzzxyzzy_owned_active_shaders fyzzxyzzy_owned_source_sap_shaders fyzzxyzzy_owned_report_shaders
      ARGS "${FYZZXYZZY_OWNED_TRANSLATE_AABBS_SPV}" "${FYZZXYZZY_OWNED_CREATED_SPV}" "${FYZZXYZZY_OWNED_RADIX_INIT_SPV}" "${FYZZXYZZY_OWNED_RADIX_COUNT_SPV}" "${FYZZXYZZY_OWNED_RADIX_SCATTER_SPV}" "${FYZZXYZZY_OWNED_RADIX_GATHER_SPV}" "${FYZZXYZZY_OWNED_SAPBOX_SPV}" "${FYZZXYZZY_OWNED_HIST_FIRST_SPV}" "${FYZZXYZZY_OWNED_HIST_SECOND_SPV}" "${FYZZXYZZY_INDEPENDENT_D32_SPV}" "${FYZZXYZZY_OWNED_REGION_CREATE_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_FIRST_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_WAVE_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_SECOND_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_writeout_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_compute_wave_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_compute_portable_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_output_SPV}" "${FYZZXYZZY_OWNED_OVERLAP_SPV}" "${FYZZXYZZY_OWNED_SCAN_FIRST_SPV}" "${FYZZXYZZY_OWNED_SCAN_SECOND_SPV}" "${FYZZXYZZY_OWNED_PAIRS_SPV}" ${FYZZXYZZY_OWNED_REPORT_SPV_OUTPUTS} "${FYZZXYZZY_OWNED_REMOVED_MARK_SPV}" "${FYZZXYZZY_OWNED_REMOVED_PROJ_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_sap_gpu_live_lost_fetch
      SOURCES tests/physx_gpu_sap_owned_live_lost_fetch_independent.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_port"
      LIBRARIES fyzzxyzzy_physx_original_gpu_heap fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_translate_aabbs_shader fyzzxyzzy_owned_sap_incremental_shaders fyzzxyzzy_owned_sap_sort_shaders fyzzxyzzy_owned_region_shaders fyzzxyzzy_independent_source_d32_spv fyzzxyzzy_owned_active_shaders fyzzxyzzy_owned_source_sap_shaders fyzzxyzzy_owned_report_shaders
      ARGS "${FYZZXYZZY_OWNED_TRANSLATE_AABBS_SPV}" "${FYZZXYZZY_OWNED_CREATED_SPV}" "${FYZZXYZZY_OWNED_RADIX_INIT_SPV}" "${FYZZXYZZY_OWNED_RADIX_COUNT_SPV}" "${FYZZXYZZY_OWNED_RADIX_SCATTER_SPV}" "${FYZZXYZZY_OWNED_RADIX_GATHER_SPV}" "${FYZZXYZZY_OWNED_SAPBOX_SPV}" "${FYZZXYZZY_OWNED_HIST_FIRST_SPV}" "${FYZZXYZZY_OWNED_HIST_SECOND_SPV}" "${FYZZXYZZY_INDEPENDENT_D32_SPV}" "${FYZZXYZZY_OWNED_REGION_CREATE_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_FIRST_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_WAVE_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_SECOND_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_writeout_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_compute_wave_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_compute_portable_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_output_SPV}" "${FYZZXYZZY_OWNED_OVERLAP_SPV}" "${FYZZXYZZY_OWNED_SCAN_FIRST_SPV}" "${FYZZXYZZY_OWNED_SCAN_SECOND_SPV}" "${FYZZXYZZY_OWNED_PAIRS_SPV}" ${FYZZXYZZY_OWNED_REPORT_SPV_OUTPUTS} "${FYZZXYZZY_OWNED_REMOVED_MARK_SPV}" "${FYZZXYZZY_OWNED_REMOVED_PROJ_SPV}" "${FYZZXYZZY_OWNED_UPDATED_SPV}" "${FYZZXYZZY_OWNED_COUNT_FIRST_SPV}" "${FYZZXYZZY_OWNED_COUNT_SECOND_SPV}" "${FYZZXYZZY_OWNED_INCREMENTAL_PAIRS_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_owned_sap_gpu_three_frame_retirement
      SOURCES tests/physx_gpu_sap_owned_three_frame_retirement_independent.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_port"
      LIBRARIES fyzzxyzzy_physx_original_gpu_heap fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_owned_translate_aabbs_shader fyzzxyzzy_owned_sap_incremental_shaders fyzzxyzzy_owned_sap_sort_shaders fyzzxyzzy_owned_region_shaders fyzzxyzzy_independent_source_d32_spv fyzzxyzzy_owned_active_shaders fyzzxyzzy_owned_source_sap_shaders fyzzxyzzy_owned_report_shaders
      ARGS "${FYZZXYZZY_OWNED_TRANSLATE_AABBS_SPV}" "${FYZZXYZZY_OWNED_CREATED_SPV}" "${FYZZXYZZY_OWNED_RADIX_INIT_SPV}" "${FYZZXYZZY_OWNED_RADIX_COUNT_SPV}" "${FYZZXYZZY_OWNED_RADIX_SCATTER_SPV}" "${FYZZXYZZY_OWNED_RADIX_GATHER_SPV}" "${FYZZXYZZY_OWNED_SAPBOX_SPV}" "${FYZZXYZZY_OWNED_HIST_FIRST_SPV}" "${FYZZXYZZY_OWNED_HIST_SECOND_SPV}" "${FYZZXYZZY_INDEPENDENT_D32_SPV}" "${FYZZXYZZY_OWNED_REGION_CREATE_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_FIRST_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_WAVE_SPV}" "${FYZZXYZZY_OWNED_REGION_HIST_SECOND_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_writeout_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_compute_wave_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_compute_portable_SPV}" "${FYZZXYZZY_OWNED_ACTIVE_output_SPV}" "${FYZZXYZZY_OWNED_OVERLAP_SPV}" "${FYZZXYZZY_OWNED_SCAN_FIRST_SPV}" "${FYZZXYZZY_OWNED_SCAN_SECOND_SPV}" "${FYZZXYZZY_OWNED_PAIRS_SPV}" ${FYZZXYZZY_OWNED_REPORT_SPV_OUTPUTS} "${FYZZXYZZY_OWNED_REMOVED_MARK_SPV}" "${FYZZXYZZY_OWNED_REMOVED_PROJ_SPV}" "${FYZZXYZZY_OWNED_UPDATED_SPV}" "${FYZZXYZZY_OWNED_COUNT_FIRST_SPV}" "${FYZZXYZZY_OWNED_COUNT_SECOND_SPV}" "${FYZZXYZZY_OWNED_INCREMENTAL_PAIRS_SPV}")
    # Source Sc box transform-cache and shared bounds update.
    set(FYZZXYZZY_SC_BOX_BOUNDS_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sc_box_transform_bounds_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SC_BOX_BOUNDS_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sc_box_transform_bounds_native.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_source_sc_box_bounds_shader
      DEPENDS "${FYZZXYZZY_SC_BOX_BOUNDS_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_source_sc_box_bounds
      SOURCES tests/physx_gpu_source_sc_box_transform_bounds_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES FyzzXYZZY::Compute fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_source_sc_box_bounds_shader
      ARGS "${FYZZXYZZY_SC_BOX_BOUNDS_SPV}")


    set(FYZZXYZZY_GU_BOX_CONTACTS_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_gu_box_box_contacts_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_GU_BOX_CONTACTS_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_gu_box_box_contacts_native.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_source_gu_box_contacts_shader
      DEPENDS "${FYZZXYZZY_GU_BOX_CONTACTS_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_source_gu_box_contacts
      SOURCES tests/physx_gpu_source_gu_box_box_contacts_native.cpp src/native/GuContactBoxBox.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES FyzzXYZZY::Compute fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_source_sc_box_bounds_shader fyzzxyzzy_source_gu_box_contacts_shader
      ARGS "${FYZZXYZZY_SC_BOX_BOUNDS_SPV}" "${FYZZXYZZY_GU_BOX_CONTACTS_SPV}")


    set(FYZZXYZZY_SOURCE_PCM_BOX_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_pcm_box_candidates_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_PCM_BOX_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_box_candidates_native.hlsl" cs_6_0 main
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_box_gjk_native.hlsli"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_box_math_native.hlsli"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_sphere_native.hlsli"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_sc_contact_publish_native.hlsli")
    add_custom_target(fyzzxyzzy_source_pcm_box_candidates_shader
      DEPENDS "${FYZZXYZZY_SOURCE_PCM_BOX_SPV}")
    set(FYZZXYZZY_SOURCE_PCM_EPA_WORK_SPV_COMPACT
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_pcm_epa_compact_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_PCM_EPA_WORK_SPV_COMPACT}"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_epa_work_native.hlsl"
      cs_6_0 compact)
    set(FYZZXYZZY_SOURCE_PCM_EPA_ARGS_RESET_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_pcm_epa_args_reset_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_PCM_EPA_ARGS_RESET_SPV}"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_epa_work_native.hlsl"
      cs_6_0 reset)
    add_custom_target(fyzzxyzzy_source_pcm_epa_work_shader
      DEPENDS "${FYZZXYZZY_SOURCE_PCM_EPA_WORK_SPV_COMPACT}"
        "${FYZZXYZZY_SOURCE_PCM_EPA_ARGS_RESET_SPV}")
    set(FYZZXYZZY_SOURCE_PCM_GJK_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_pcm_box_gjk_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_PCM_GJK_SPV}"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_box_gjk_native.hlsl" cs_6_0 main
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_box_math_native.hlsli"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_box_gjk_native.hlsli"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_sc_contact_publish_native.hlsli")
    set(FYZZXYZZY_SOURCE_PCM_GJK_REDUCE_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_pcm_gjk_reduce_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_PCM_GJK_REDUCE_SPV}"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_gjk_reduce_native.hlsl" cs_6_0 main
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_box_math_native.hlsli"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_box_gjk_native.hlsli"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_gjk_state_native.hlsli")
    set(FYZZXYZZY_SOURCE_PCM_GJK_PUBLISH_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_pcm_gjk_publish_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_PCM_GJK_PUBLISH_SPV}"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_box_gjk_native.hlsl" cs_6_0 main
      FLAGS -DFYZZXYZZY_GJK_STAGED_ADVANCE=1 -DFYZZXYZZY_GJK_STAGED_PUBLISH=1
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_box_math_native.hlsli"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_box_gjk_native.hlsli"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_gjk_state_native.hlsli"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_sc_contact_publish_native.hlsli")
    add_custom_target(fyzzxyzzy_source_pcm_gjk_shader
      DEPENDS "${FYZZXYZZY_SOURCE_PCM_GJK_SPV}"
        "${FYZZXYZZY_SOURCE_PCM_GJK_REDUCE_SPV}"
        "${FYZZXYZZY_SOURCE_PCM_GJK_PUBLISH_SPV}")
    set(FYZZXYZZY_SOURCE_PCM_EPA_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_pcm_box_epa_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_PCM_EPA_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_box_epa_native.hlsl" cs_6_0 main
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_box_epa_native.hlsli"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_box_math_native.hlsli"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_box_gjk_native.hlsli"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_sc_contact_publish_native.hlsli")
    add_custom_target(fyzzxyzzy_source_pcm_epa_shader
      DEPENDS "${FYZZXYZZY_SOURCE_PCM_EPA_SPV}")
    set(FYZZXYZZY_SOURCE_PCM_FACE_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_pcm_convex_contacts_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_PCM_FACE_SPV}"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_convex_contacts_native.hlsl" cs_6_0 main
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_box_math_native.hlsli"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_box_gjk_native.hlsli"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_convex_face_native.hlsli"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_sc_contact_publish_native.hlsli")
    add_custom_target(fyzzxyzzy_source_pcm_convex_contacts_shader
      DEPENDS "${FYZZXYZZY_SOURCE_PCM_FACE_SPV}")
    set(_dy_shared_outputs)
    foreach(_dy_kind IN ITEMS distance convex)
      set(_dy_manifest "FYZZXYZZY_SOURCE_DY SPIRV\n")
      set(_dy_outputs)
      set(_dy_mode 0)
      foreach(_dy_stage IN ITEMS Fused PackedContact Wide Auxiliary Color TileSchedule PackedJoint Independent Prepare WideInitial PackedLocalContact PackedHostContact PackedLocalPoint PackedHostPoint PackedSinglePatch IndependentJoint)
        string(TOLOWER "${_dy_stage}" _dy_stage_name)
        if(_dy_stage MATCHES "^(PackedContact|PackedJoint|Auxiliary|PackedLocalContact|PackedHostContact|PackedLocalPoint|PackedHostPoint|PackedSinglePatch)$")
          set(_dy_asset_kind "${_dy_kind}")
        else()
          set(_dy_asset_kind "shared")
        endif()
        set(_dy_filename "physx_source_dy_${_dy_asset_kind}_${_dy_stage_name}.spv")
        set(_dy_output "${CMAKE_CURRENT_BINARY_DIR}/kernels/${_dy_filename}")
        if(NOT (_dy_asset_kind STREQUAL "shared" AND _dy_kind STREQUAL "convex"))
          set(_dy_flags -DFYZZXYZZY_DY_STAGE=${_dy_mode})
          if(_dy_asset_kind STREQUAL "convex")
            list(APPEND _dy_flags -DFYZZXYZZY_CONVEX=1)
          endif()
          fyzzxyzzy_compile_hlsl("${_dy_output}"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_dy_distance_pgs_native.hlsl"
            cs_6_6 main FLAGS ${_dy_flags}
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_dy_contact_pgs_native.hlsli")
          if(_dy_asset_kind STREQUAL "shared")
            list(APPEND _dy_shared_outputs "${_dy_output}")
          else()
            list(APPEND _dy_outputs "${_dy_output}")
          endif()
        endif()
        string(APPEND _dy_manifest "${_dy_stage} ${_dy_filename}\n")
        math(EXPR _dy_mode "${_dy_mode}+1")
      endforeach()
      set(_dy_manifest_path "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_dy_${_dy_kind}_spv.manifest")
      file(GENERATE OUTPUT "${_dy_manifest_path}" CONTENT "${_dy_manifest}")
      string(TOUPPER "${_dy_kind}" _dy_kind_upper)
      set(FYZZXYZZY_SOURCE_DY_${_dy_kind_upper}_SPV "${_dy_manifest_path}")
      add_custom_target(fyzzxyzzy_source_dy_${_dy_kind}_shader DEPENDS ${_dy_outputs})
    endforeach()
    add_custom_target(fyzzxyzzy_source_dy_shared_shader DEPENDS ${_dy_shared_outputs})
    add_dependencies(fyzzxyzzy_source_dy_distance_shader fyzzxyzzy_source_dy_shared_shader)
    add_dependencies(fyzzxyzzy_source_dy_convex_shader fyzzxyzzy_source_dy_shared_shader)
    set(FYZZXYZZY_SOURCE_SC_CONTACT_JOURNAL_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sc_contact_history_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_SC_CONTACT_JOURNAL_SPV}"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sc_contact_history_native.hlsl"
      cs_6_0 main)
    add_custom_target(fyzzxyzzy_source_sc_contact_history_shader
      DEPENDS "${FYZZXYZZY_SOURCE_SC_CONTACT_JOURNAL_SPV}")
    set(FYZZXYZZY_SOURCE_PCM_REFRESH_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_pcm_refresh_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_PCM_REFRESH_SPV}"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_pcm_refresh_native.hlsl"
      cs_6_0 main)
    add_custom_target(fyzzxyzzy_source_pcm_refresh_shader
      DEPENDS "${FYZZXYZZY_SOURCE_PCM_REFRESH_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_source_pcm_refresh
      SOURCES tests/physx_gpu_source_pcm_refresh_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES FyzzXYZZY::Compute fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_source_pcm_refresh_shader fyzzxyzzy_source_sc_contact_history_shader fyzzxyzzy_source_pcm_box_candidates_shader
      ARGS "${FYZZXYZZY_SOURCE_PCM_REFRESH_SPV}" "${FYZZXYZZY_SOURCE_SC_CONTACT_JOURNAL_SPV}")
    add_test(NAME fyzzxyzzy_source_pcm_refresh_geometry
      COMMAND $<TARGET_FILE:fyzzxyzzy_source_pcm_refresh>
        "${FYZZXYZZY_SOURCE_PCM_REFRESH_SPV}" "${FYZZXYZZY_SOURCE_SC_CONTACT_JOURNAL_SPV}"
        "${FYZZXYZZY_SOURCE_PCM_BOX_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_source_pcm_box_candidates
      SOURCES tests/physx_gpu_source_pcm_box_candidates_native.cpp src/native/GuPCMContactBoxBox.cpp src/native/GuPCMGjkEpa.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES FyzzXYZZY::Compute fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_source_sc_box_bounds_shader fyzzxyzzy_source_pcm_box_candidates_shader fyzzxyzzy_source_pcm_epa_work_shader fyzzxyzzy_source_pcm_gjk_shader fyzzxyzzy_source_pcm_epa_shader fyzzxyzzy_source_sc_contact_history_shader
      ARGS "${FYZZXYZZY_SC_BOX_BOUNDS_SPV}" "${FYZZXYZZY_SOURCE_PCM_BOX_SPV}" "${FYZZXYZZY_SOURCE_PCM_EPA_WORK_SPV_COMPACT}" "${FYZZXYZZY_SOURCE_PCM_GJK_SPV}" "${FYZZXYZZY_SOURCE_PCM_EPA_SPV}" "${FYZZXYZZY_SOURCE_PCM_GJK_REDUCE_SPV}" "${FYZZXYZZY_SOURCE_PCM_GJK_PUBLISH_SPV}" "${FYZZXYZZY_SOURCE_PCM_EPA_ARGS_RESET_SPV}" "${FYZZXYZZY_SOURCE_SC_CONTACT_JOURNAL_SPV}")


    # Source Sc device accurate-island graph and ordered Dy admission.
    set(FYZZXYZZY_SOURCE_SC_DEVICE_ISLAND_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sc_device_islands_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_SC_DEVICE_ISLAND_SPV}"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sc_device_islands_native.hlsl"
      cs_6_0 main)
    set(FYZZXYZZY_SOURCE_SC_COMPACT_ISLAND_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sc_compact_islands_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_SC_COMPACT_ISLAND_SPV}"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sc_device_islands_native.hlsl"
      cs_6_0 main FLAGS -DFYZZ_SC_COMPACT_ADMISSION=1)
    set(FYZZXYZZY_SOURCE_SC_TOPOLOGY_ISLAND_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sc_topology_islands_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_SC_TOPOLOGY_ISLAND_SPV}"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sc_device_islands_native.hlsl"
      cs_6_0 main FLAGS -DFYZZ_SC_TOPOLOGY_ADMISSION=1)
    set(FYZZXYZZY_SOURCE_SC_RADIX_ISLAND_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sc_radix_islands_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_SC_RADIX_ISLAND_SPV}"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sc_device_islands_native.hlsl"
      cs_6_0 main FLAGS -DFYZZ_SC_RADIX_ADMISSION=1)
    add_custom_target(fyzzxyzzy_source_sc_device_island_shader
      DEPENDS "${FYZZXYZZY_SOURCE_SC_DEVICE_ISLAND_SPV}" "${FYZZXYZZY_SOURCE_SC_COMPACT_ISLAND_SPV}" "${FYZZXYZZY_SOURCE_SC_TOPOLOGY_ISLAND_SPV}" "${FYZZXYZZY_SOURCE_SC_RADIX_ISLAND_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_source_sc_device_islands
      SOURCES tests/physx_gpu_source_sc_device_islands_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES FyzzXYZZY::Compute fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_source_sc_device_island_shader
      ARGS "${FYZZXYZZY_SOURCE_SC_DEVICE_ISLAND_SPV}" "${FYZZXYZZY_SOURCE_SC_COMPACT_ISLAND_SPV}" "${FYZZXYZZY_SOURCE_SC_TOPOLOGY_ISLAND_SPV}" "${FYZZXYZZY_SOURCE_SC_RADIX_ISLAND_SPV}")
    # Source aggregate.cu::updateAggregateBounds, original 32-lane
    # aggregate member reduction (4 warps per native workgroup).
    set(FYZZXYZZY_SOURCE_AGGREGATE_BOUNDS_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_aggregate_bounds_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_AGGREGATE_BOUNDS_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_aggregate_bounds_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_SOURCE_AGGREGATE_MARK_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_aggregate_mark_changed_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_AGGREGATE_MARK_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_aggregate_mark_changed_native.hlsl" cs_6_0 main)
    add_executable(fyzzxyzzy_source_gpu_aggregate_bounds
      tests/physx_gpu_source_aggregate_bounds_native.cpp)
    target_include_directories(fyzzxyzzy_source_gpu_aggregate_bounds PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(fyzzxyzzy_source_gpu_aggregate_bounds PRIVATE FyzzXYZZY::Compute fyzzxyzzy_source_gpu_primitives)
    add_custom_target(fyzzxyzzy_source_gpu_aggregate_bounds_shader
      DEPENDS "${FYZZXYZZY_SOURCE_AGGREGATE_BOUNDS_SPV}"
              "${FYZZXYZZY_SOURCE_AGGREGATE_MARK_SPV}")
    add_dependencies(fyzzxyzzy_source_gpu_aggregate_bounds fyzzxyzzy_source_gpu_aggregate_bounds_shader)
    add_test(NAME fyzzxyzzy_source_gpu_aggregate_bounds
      COMMAND fyzzxyzzy_source_gpu_aggregate_bounds "${FYZZXYZZY_SOURCE_AGGREGATE_BOUNDS_SPV}"
        "${FYZZXYZZY_SOURCE_AGGREGATE_MARK_SPV}")
    # Original aggregate.cu added/deleted member integer-AABB history.
    set(FYZZXYZZY_SOURCE_AGGREGATE_MEMBER_HISTORY_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_aggregate_mark_members_history_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_AGGREGATE_MEMBER_HISTORY_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_aggregate_mark_members_history_native.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_source_gpu_aggregate_member_history_shader
      DEPENDS "${FYZZXYZZY_SOURCE_AGGREGATE_MEMBER_HISTORY_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_source_gpu_aggregate_member_history
      SOURCES tests/physx_gpu_source_aggregate_member_history_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES FyzzXYZZY::Compute fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_source_gpu_aggregate_member_history_shader
      ARGS "${FYZZXYZZY_SOURCE_AGGREGATE_MEMBER_HISTORY_SPV}")
    # Source aggregate.cu::sortAndUpdateAggregateProjections.
    set(FYZZXYZZY_SOURCE_AGGREGATE_PROJECTION_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_aggregate_projection_sort_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_AGGREGATE_PROJECTION_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_aggregate_projection_sort_native.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_source_gpu_aggregate_projection_shader
      DEPENDS "${FYZZXYZZY_SOURCE_AGGREGATE_PROJECTION_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_source_gpu_aggregate_projections
      SOURCES tests/physx_gpu_source_aggregate_projection_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES FyzzXYZZY::Compute fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_source_gpu_aggregate_projection_shader
      ARGS "${FYZZXYZZY_SOURCE_AGGREGATE_PROJECTION_SPV}")
    # aggregate.cu::doSelfCollision, found/lost member history on GPU.
    set(FYZZXYZZY_SOURCE_AGGREGATE_SELF_COLLISION_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_aggregate_self_collision_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_AGGREGATE_SELF_COLLISION_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_aggregate_self_collision_native.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_source_gpu_aggregate_self_collision_shader
      DEPENDS "${FYZZXYZZY_SOURCE_AGGREGATE_SELF_COLLISION_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_source_gpu_aggregate_self_collision
      SOURCES tests/physx_gpu_source_aggregate_self_collision_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES FyzzXYZZY::Compute fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_source_gpu_aggregate_projection_shader fyzzxyzzy_source_gpu_aggregate_self_collision_shader
      ARGS "${FYZZXYZZY_SOURCE_AGGREGATE_PROJECTION_SPV}" "${FYZZXYZZY_SOURCE_AGGREGATE_SELF_COLLISION_SPV}")
    set(FYZZXYZZY_SOURCE_AGGREGATE_COPY_REPORT_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_aggregate_copy_reports_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_AGGREGATE_COPY_REPORT_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_aggregate_copy_reports_native.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_source_gpu_aggregate_copy_report_shader
      DEPENDS "${FYZZXYZZY_SOURCE_AGGREGATE_COPY_REPORT_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_source_gpu_aggregate_report_copy
      SOURCES tests/physx_gpu_source_aggregate_report_copy_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
      LIBRARIES FyzzXYZZY::Compute fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_source_gpu_aggregate_copy_report_shader
      ARGS "${FYZZXYZZY_SOURCE_AGGREGATE_COPY_REPORT_SPV}")
    # Original aggregate.cu::addAggPairsStage1 and addAggPairsStage2.
    set(FYZZXYZZY_SOURCE_AGG_PAIR_ADMIT_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_aggregate_pair_admit_native.spv")
    set(FYZZXYZZY_SOURCE_AGG_PAIR_PUBLISH_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_aggregate_pair_publish_native.spv")
    add_custom_command(OUTPUT
      "${FYZZXYZZY_SOURCE_AGG_PAIR_ADMIT_SPV}"
      "${FYZZXYZZY_SOURCE_AGG_PAIR_PUBLISH_SPV}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/kernels"
      COMMAND "${FYZZXYZZY_SPIRV_DXC}" -spirv -fspv-target-env=vulkan1.1 -T cs_6_0 -E admit
        -Fo "${FYZZXYZZY_SOURCE_AGG_PAIR_ADMIT_SPV}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_aggregate_pair_admission_native.hlsl"
      COMMAND "${FYZZXYZZY_SPIRV_DXC}" -spirv -fspv-target-env=vulkan1.1 -T cs_6_0 -E publish
        -Fo "${FYZZXYZZY_SOURCE_AGG_PAIR_PUBLISH_SPV}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_aggregate_pair_admission_native.hlsl"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_aggregate_pair_admission_native.hlsl"
      VERBATIM)
    add_custom_target(fyzzxyzzy_source_gpu_aggregate_pair_admission_shaders
      DEPENDS
        "${FYZZXYZZY_SOURCE_AGG_PAIR_ADMIT_SPV}"
        "${FYZZXYZZY_SOURCE_AGG_PAIR_PUBLISH_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_source_gpu_aggregate_pair_admission
      SOURCES tests/physx_gpu_source_aggregate_pair_admission_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_port"
      LIBRARIES FyzzXYZZY::Compute fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_source_gpu_aggregate_pair_admission_shaders
      ARGS "${FYZZXYZZY_SOURCE_AGG_PAIR_ADMIT_SPV}" "${FYZZXYZZY_SOURCE_AGG_PAIR_PUBLISH_SPV}")
    # aggregate.cu::removeAggPairsStage1/2/3 native GPU translations.
    set(FYZZXYZZY_SOURCE_AGG_PAIR_RETIRE_SPV_COUNT
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_aggregate_pair_retire_count_native.spv")
    set(FYZZXYZZY_SOURCE_AGG_PAIR_RETIRE_SPV_MARK
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_aggregate_pair_retire_mark_native.spv")
    set(FYZZXYZZY_SOURCE_AGG_PAIR_RETIRE_SPV_PUBLISH
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_aggregate_pair_retire_publish_native.spv")
    add_custom_command(OUTPUT
      "${FYZZXYZZY_SOURCE_AGG_PAIR_RETIRE_SPV_COUNT}"
      "${FYZZXYZZY_SOURCE_AGG_PAIR_RETIRE_SPV_MARK}"
      "${FYZZXYZZY_SOURCE_AGG_PAIR_RETIRE_SPV_PUBLISH}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/kernels"
      COMMAND "${FYZZXYZZY_SPIRV_DXC}" -spirv -fspv-target-env=vulkan1.1 -T cs_6_0 -E histogram
        -Fo "${FYZZXYZZY_SOURCE_AGG_PAIR_RETIRE_SPV_COUNT}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_aggregate_pair_retirement_native.hlsl"
      COMMAND "${FYZZXYZZY_SPIRV_DXC}" -spirv -fspv-target-env=vulkan1.1 -T cs_6_0 -E mark
        -Fo "${FYZZXYZZY_SOURCE_AGG_PAIR_RETIRE_SPV_MARK}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_aggregate_pair_retirement_native.hlsl"
      COMMAND "${FYZZXYZZY_SPIRV_DXC}" -spirv -fspv-target-env=vulkan1.1 -T cs_6_0 -E publish
        -Fo "${FYZZXYZZY_SOURCE_AGG_PAIR_RETIRE_SPV_PUBLISH}"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_aggregate_pair_retirement_native.hlsl"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_aggregate_pair_retirement_native.hlsl"
      VERBATIM)
    add_custom_target(fyzzxyzzy_source_gpu_aggregate_pair_retirement_shaders
      DEPENDS
        "${FYZZXYZZY_SOURCE_AGG_PAIR_RETIRE_SPV_COUNT}"
        "${FYZZXYZZY_SOURCE_AGG_PAIR_RETIRE_SPV_MARK}"
        "${FYZZXYZZY_SOURCE_AGG_PAIR_RETIRE_SPV_PUBLISH}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_source_gpu_aggregate_pair_retirement
      SOURCES tests/physx_gpu_source_aggregate_pair_retirement_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_port"
      LIBRARIES FyzzXYZZY::Compute fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_source_gpu_aggregate_pair_retirement_shaders fyzzxyzzy_source_gpu_aggregate_pair_admission_shaders
      ARGS "${FYZZXYZZY_SOURCE_AGG_PAIR_RETIRE_SPV_COUNT}" "${FYZZXYZZY_SOURCE_AGG_PAIR_RETIRE_SPV_MARK}" "${FYZZXYZZY_SOURCE_AGG_PAIR_RETIRE_SPV_PUBLISH}" "${FYZZXYZZY_SOURCE_AGG_PAIR_ADMIT_SPV}" "${FYZZXYZZY_SOURCE_AGG_PAIR_PUBLISH_SPV}")
    # aggregate.cu::doAggPairCollisions, original GPU root pair member sweep.
    set(FYZZXYZZY_SOURCE_AGG_PAIR_COLLISION_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_aggregate_persistent_collisions_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_AGG_PAIR_COLLISION_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_aggregate_persistent_collisions_native.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_source_gpu_aggregate_persistent_collisions_shader DEPENDS "${FYZZXYZZY_SOURCE_AGG_PAIR_COLLISION_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_source_gpu_aggregate_persistent_collisions
      SOURCES tests/physx_gpu_source_aggregate_persistent_collisions_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_port"
      LIBRARIES FyzzXYZZY::Compute fyzzxyzzy_source_gpu_primitives
      DEPENDS fyzzxyzzy_source_gpu_aggregate_persistent_collisions_shader fyzzxyzzy_source_gpu_aggregate_projection_shader fyzzxyzzy_source_gpu_aggregate_self_collision_shader fyzzxyzzy_source_gpu_aggregate_pair_retirement_shaders
      ARGS "${FYZZXYZZY_SOURCE_AGGREGATE_PROJECTION_SPV}" "${FYZZXYZZY_SOURCE_AGG_PAIR_COLLISION_SPV}" "${FYZZXYZZY_SOURCE_AGGREGATE_SELF_COLLISION_SPV}" "${FYZZXYZZY_SOURCE_AGG_PAIR_RETIRE_SPV_COUNT}" "${FYZZXYZZY_SOURCE_AGG_PAIR_RETIRE_SPV_MARK}" "${FYZZXYZZY_SOURCE_AGG_PAIR_RETIRE_SPV_PUBLISH}")
    # The production Sc owner requires the complete twelve-stage original
    # aggregate bundle in the same Context as the existing SAP manifest.
    set(FYZZXYZZY_NATIVE_GPU_AGGREGATE_SPV_BINARIES
      "${FYZZXYZZY_SOURCE_AGGREGATE_BOUNDS_SPV}"
      "${FYZZXYZZY_SOURCE_AGGREGATE_MARK_SPV}"
      "${FYZZXYZZY_SOURCE_AGGREGATE_MEMBER_HISTORY_SPV}"
      "${FYZZXYZZY_SOURCE_AGGREGATE_PROJECTION_SPV}"
      "${FYZZXYZZY_SOURCE_AGGREGATE_SELF_COLLISION_SPV}"
      "${FYZZXYZZY_SOURCE_AGG_PAIR_ADMIT_SPV}"
      "${FYZZXYZZY_SOURCE_AGG_PAIR_PUBLISH_SPV}"
      "${FYZZXYZZY_SOURCE_AGG_PAIR_COLLISION_SPV}"
      "${FYZZXYZZY_SOURCE_AGG_PAIR_RETIRE_SPV_COUNT}"
      "${FYZZXYZZY_SOURCE_AGG_PAIR_RETIRE_SPV_MARK}"
      "${FYZZXYZZY_SOURCE_AGG_PAIR_RETIRE_SPV_PUBLISH}"
      "${FYZZXYZZY_SOURCE_AGGREGATE_COPY_REPORT_SPV}")
    set(_aggregate_stage_names
      Bounds
      MarkBounds
      MemberHistory
      Projection
      SelfCollision
      PairAdmit
      PairPublish
      PersistentCollisions
      PairRetireHistogram
      PairRetireMark
      PairRetirePublish
      CopyReports)
    set(_aggregate_manifest "FYZZXYZZY_SOURCE_AGGREGATE SPIRV\n")
    foreach(_index RANGE 0 11)
      list(GET _aggregate_stage_names ${_index} _stage)
      list(GET FYZZXYZZY_NATIVE_GPU_AGGREGATE_SPV_BINARIES ${_index} _binary)
      get_filename_component(_filename "${_binary}" NAME)
      string(APPEND _aggregate_manifest "${_stage} ${_filename}\n")
    endforeach()
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_aggregate_spirv.manifest" CONTENT "${_aggregate_manifest}")
    add_custom_target(fyzzxyzzy_native_gpu_aggregate_shaders
      DEPENDS ${FYZZXYZZY_NATIVE_GPU_AGGREGATE_SPV_BINARIES})
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_source_gpu_aggregate_world_bundle
      SOURCES tests/physx_gpu_source_aggregate_world_bundle.cpp
      LIBRARIES FyzzXYZZY::NativeGpuWorld
      DEPENDS fyzzxyzzy_native_gpu_aggregate_shaders
      ARGS "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_sap_spirv.manifest" "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_aggregate_spirv.manifest")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_source_sc_aggregate_elements
      SOURCES tests/physx_gpu_source_sc_aggregate_elements.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_port"
      LIBRARIES FyzzXYZZY::NativeGpuWorld)
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_source_gpu_aggregate_aabb_owner_prepass
      SOURCES tests/physx_gpu_source_aggregate_aabb_owner_prepass.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_port"
      LIBRARIES FyzzXYZZY::NativeGpuWorld
      DEPENDS fyzzxyzzy_source_gpu_aggregate_bounds_shader fyzzxyzzy_source_gpu_aggregate_member_history_shader fyzzxyzzy_source_gpu_aggregate_projection_shader fyzzxyzzy_source_gpu_aggregate_self_collision_shader fyzzxyzzy_source_gpu_aggregate_copy_report_shader
      ARGS "${FYZZXYZZY_SOURCE_AGGREGATE_BOUNDS_SPV}" "${FYZZXYZZY_SOURCE_AGGREGATE_MARK_SPV}" "${FYZZXYZZY_SOURCE_AGGREGATE_MEMBER_HISTORY_SPV}" "${FYZZXYZZY_SOURCE_AGGREGATE_PROJECTION_SPV}" "${FYZZXYZZY_SOURCE_AGGREGATE_SELF_COLLISION_SPV}" "${FYZZXYZZY_SOURCE_AGGREGATE_COPY_REPORT_SPV}")
    add_executable(fyzzxyzzy_owned_sap_gpu_aabb_scene_lifecycle
      tests/physx_gpu_sap_owned_aabb_scene_lifecycle_independent.cpp)
    target_include_directories(fyzzxyzzy_owned_sap_gpu_aabb_scene_lifecycle PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/src"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_port")
    target_link_libraries(fyzzxyzzy_owned_sap_gpu_aabb_scene_lifecycle PRIVATE
      FyzzXYZZY::NativeGpuWorld)
    add_dependencies(fyzzxyzzy_owned_sap_gpu_aabb_scene_lifecycle
      fyzzxyzzy_owned_translate_aabbs_shader
      fyzzxyzzy_owned_sap_incremental_shaders
      fyzzxyzzy_owned_sap_sort_shaders
      fyzzxyzzy_owned_region_shaders
      fyzzxyzzy_independent_source_d32_spv
      fyzzxyzzy_owned_active_shaders
      fyzzxyzzy_owned_source_sap_shaders
      fyzzxyzzy_owned_report_shaders
      fyzzxyzzy_owned_clear_new_shader)
    set(FYZZXYZZY_SOURCE_FINITE_PAIRS_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_finite_pairs_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_FINITE_PAIRS_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_finite_pairs_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_SOURCE_CANDIDATE_ENVELOPE_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_candidate_envelope_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_CANDIDATE_ENVELOPE_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_candidate_envelope_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_NATIVE_GPU_SAP_SPIRV_BINARIES
      "${FYZZXYZZY_OWNED_TRANSLATE_AABBS_SPV}"
      "${FYZZXYZZY_OWNED_CREATED_SPV}"
      "${FYZZXYZZY_OWNED_RADIX_INIT_SPV}"
      "${FYZZXYZZY_OWNED_RADIX_COUNT_SPV}"
      "${FYZZXYZZY_OWNED_RADIX_SCATTER_SPV}"
      "${FYZZXYZZY_OWNED_RADIX_GATHER_SPV}"
      "${FYZZXYZZY_OWNED_SAPBOX_SPV}"
      "${FYZZXYZZY_OWNED_HIST_FIRST_SPV}"
      "${FYZZXYZZY_OWNED_HIST_SECOND_SPV}"
      "${FYZZXYZZY_INDEPENDENT_D32_SPV}"
      "${FYZZXYZZY_OWNED_REGION_CREATE_SPV}"
      "${FYZZXYZZY_OWNED_REGION_HIST_FIRST_SPV}"
      "${FYZZXYZZY_OWNED_REGION_HIST_WAVE_SPV}"
      "${FYZZXYZZY_OWNED_REGION_HIST_SECOND_SPV}"
      "${FYZZXYZZY_OWNED_ACTIVE_writeout_SPV}"
      "${FYZZXYZZY_OWNED_ACTIVE_compute_wave_SPV}"
      "${FYZZXYZZY_OWNED_ACTIVE_compute_portable_SPV}"
      "${FYZZXYZZY_OWNED_ACTIVE_output_SPV}"
      "${FYZZXYZZY_OWNED_OVERLAP_SPV}"
      "${FYZZXYZZY_OWNED_SCAN_FIRST_SPV}"
      "${FYZZXYZZY_OWNED_SCAN_SECOND_SPV}"
      "${FYZZXYZZY_OWNED_PAIRS_SPV}"
      ${FYZZXYZZY_OWNED_REPORT_SPV_OUTPUTS}
      "${FYZZXYZZY_OWNED_REMOVED_MARK_SPV}"
      "${FYZZXYZZY_OWNED_REMOVED_PROJ_SPV}"
      "${FYZZXYZZY_OWNED_UPDATED_SPV}"
      "${FYZZXYZZY_OWNED_COUNT_FIRST_SPV}"
      "${FYZZXYZZY_OWNED_COUNT_SECOND_SPV}"
      "${FYZZXYZZY_OWNED_INCREMENTAL_PAIRS_SPV}"
      "${FYZZXYZZY_OWNED_CLEAR_NEW_SPV}"
      "${FYZZXYZZY_SC_BOX_BOUNDS_SPV}"
      "${FYZZXYZZY_OWNED_RADIX_COUNT_WAVE_SPV}"
      "${FYZZXYZZY_OWNED_RADIX_SCATTER_WAVE_SPV}"
      "${FYZZXYZZY_SOURCE_FINITE_PAIRS_SPV}"
      "${FYZZXYZZY_SOURCE_CANDIDATE_ENVELOPE_SPV}")
    list(LENGTH FYZZXYZZY_NATIVE_GPU_SAP_SPIRV_BINARIES _sap_shader_count)
    if(NOT _sap_shader_count EQUAL 39)
      message(FATAL_ERROR "Native SPIRV SAP shader bundle does not contain 39 stages")
    endif()
    set(_sap_names
      TranslateAabbs
      CreatedPairs
      RadixInitialize
      RadixCount
      RadixScatter
      RadixGather
      SapBoxIndices
      EndpointHistogramFirst
      EndpointHistogramSecond
      FillD32
      RegionCreate
      RegionHistogramFirst
      RegionHistogramWave
      RegionHistogramSecond
      ActiveWriteout
      ActiveWave
      ActivePortable
      ActiveOutput
      OverlapWork
      OverlapScanFirst
      OverlapScanSecond
      NewBoundsPairs
      ReportFirst
      ReportSecond
      ReportCopy
      ReportWaveFirst
      ReportWaveSecond
      RemovedMark
      RemovedProjections
      UpdatedBounds
      IncrementalCountFirst
      IncrementalCountSecond
      IncrementalPairs
      ClearNewFlags
      BoxTransformBounds
      RadixCountWave
      RadixScatterWave
      FinitePairs
      CandidateEnvelope
    )
    set(_sap_manifest "FYZZXYZZY_SOURCE_SAP_1 SPIRV\n")
    foreach(_idx RANGE 0 38)
      list(GET _sap_names ${_idx} _stage)
      list(GET FYZZXYZZY_NATIVE_GPU_SAP_SPIRV_BINARIES ${_idx} _binary)
      get_filename_component(_filename "${_binary}" NAME)
      string(APPEND _sap_manifest "${_stage} ${_filename}\n")
    endforeach()
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_sap_spirv.manifest" CONTENT "${_sap_manifest}")
    add_custom_target(fyzzxyzzy_native_gpu_sap_shaders
      DEPENDS ${FYZZXYZZY_NATIVE_GPU_SAP_SPIRV_BINARIES})
    add_dependencies(fyzzxyzzy_source_gpu_aggregate_world_bundle
      fyzzxyzzy_native_gpu_sap_shaders)
    set(_pcm_binaries
      "${FYZZXYZZY_SOURCE_PCM_BOX_SPV}"
      "${FYZZXYZZY_SOURCE_PCM_EPA_WORK_SPV_COMPACT}"
      "${FYZZXYZZY_SOURCE_PCM_GJK_SPV}"
      "${FYZZXYZZY_SOURCE_PCM_EPA_SPV}"
      "${FYZZXYZZY_SOURCE_PCM_FACE_SPV}"
      "${FYZZXYZZY_SOURCE_PCM_GJK_REDUCE_SPV}"
      "${FYZZXYZZY_SOURCE_PCM_GJK_PUBLISH_SPV}"
      "${FYZZXYZZY_SOURCE_PCM_EPA_ARGS_RESET_SPV}"
      "${FYZZXYZZY_SOURCE_PCM_GJK_SPV}"
      "${FYZZXYZZY_SOURCE_SC_CONTACT_JOURNAL_SPV}"
      "${FYZZXYZZY_SOURCE_SC_DEVICE_ISLAND_SPV}"
      "${FYZZXYZZY_SOURCE_PCM_GJK_SPV}"
      "${FYZZXYZZY_SOURCE_SC_COMPACT_ISLAND_SPV}"
      "${FYZZXYZZY_SOURCE_SC_TOPOLOGY_ISLAND_SPV}"
      "${FYZZXYZZY_SOURCE_SC_RADIX_ISLAND_SPV}"
      "${FYZZXYZZY_SOURCE_PCM_REFRESH_SPV}")
    set(_pcm_stages Candidates EpaCompact GjkContact EpaContact FaceContacts GjkReduce GjkPublish EpaArgsReset GjkPrimitive ContactJournal DeviceIslands GjkFused CompactIslands TopologyIslands RadixIslands Refresh)
    set(_pcm_manifest "FYZZXYZZY_SOURCE_PCM_1 SPIRV\n")
    foreach(_idx RANGE 0 15)
      list(GET _pcm_stages ${_idx} _stage)
      list(GET _pcm_binaries ${_idx} _binary)
      get_filename_component(_name "${_binary}" NAME)
      string(APPEND _pcm_manifest "${_stage} ${_name}\n")
    endforeach()
    file(GENERATE
      OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_pcm_spv.manifest"
      CONTENT "${_pcm_manifest}")
    add_custom_target(fyzzxyzzy_native_gpu_pcm_shaders
      DEPENDS ${_pcm_binaries})
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_source_sc_gpu_pcm_scene
      SOURCES tests/physx_gpu_source_sc_pcm_scene_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_port"
      LIBRARIES FyzzXYZZY::NativeGpuWorld
      DEPENDS fyzzxyzzy_native_gpu_sap_shaders fyzzxyzzy_native_gpu_aggregate_shaders fyzzxyzzy_native_gpu_pcm_shaders fyzzxyzzy_source_dy_distance_shader fyzzxyzzy_source_dy_convex_shader
      ARGS "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_sap_spirv.manifest" "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_pcm_spv.manifest" "${FYZZXYZZY_SOURCE_DY_DISTANCE_SPV}" "${FYZZXYZZY_SOURCE_DY_CONVEX_SPV}" scene)
    foreach(_scene_case IN ITEMS
        compound_shapes sap_overlap compound_solver sphere_solver capsule_solver
        convex_plane convex_finite sparse_contacts coupled_stack
        coupled_solver legacy_gu_solver mixed_solver distance_solver
        host_packed free_integration wide_islands indirect_api hardware_dense_smoke)
      add_test(NAME fyzzxyzzy_source_sc_gpu_pcm_scene_${_scene_case}
        COMMAND fyzzxyzzy_source_sc_gpu_pcm_scene
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_sap_spirv.manifest"
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_pcm_spv.manifest"
          "${FYZZXYZZY_SOURCE_DY_DISTANCE_SPV}"
          "${FYZZXYZZY_SOURCE_DY_CONVEX_SPV}" "${_scene_case}")
    endforeach()
    add_test(NAME fyzzxyzzy_source_sc_gpu_pcm_scene_aggregate_coupled
      COMMAND fyzzxyzzy_source_sc_gpu_pcm_scene
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_sap_spirv.manifest"
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_pcm_spv.manifest"
        "${FYZZXYZZY_SOURCE_DY_DISTANCE_SPV}"
        "${FYZZXYZZY_SOURCE_DY_CONVEX_SPV}" aggregate_coupled
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_aggregate_spirv.manifest")
    add_test(NAME fyzzxyzzy_source_sc_gpu_pcm_scene_plane_only_pcm
      COMMAND fyzzxyzzy_source_sc_gpu_pcm_scene
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_sap_spirv.manifest"
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_pcm_spv.manifest"
        "${FYZZXYZZY_SOURCE_DY_DISTANCE_SPV}"
        "${FYZZXYZZY_SOURCE_DY_CONVEX_SPV}" plane_only_pcm)
    add_test(NAME fyzzxyzzy_source_sc_gpu_pcm_scene_dy_switch
      COMMAND fyzzxyzzy_source_sc_gpu_pcm_scene
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_sap_spirv.manifest"
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_pcm_spv.manifest"
        "${FYZZXYZZY_SOURCE_DY_DISTANCE_SPV}"
        "${FYZZXYZZY_SOURCE_DY_CONVEX_SPV}" dy_switch)
    add_test(NAME fyzzxyzzy_source_sc_gpu_pcm_scene_single_island
      COMMAND fyzzxyzzy_source_sc_gpu_pcm_scene
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_sap_spirv.manifest"
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_pcm_spv.manifest"
        "${FYZZXYZZY_SOURCE_DY_DISTANCE_SPV}"
        "${FYZZXYZZY_SOURCE_DY_CONVEX_SPV}" single_island)
    add_test(NAME fyzzxyzzy_source_sc_gpu_pcm_scene_friction_normal
      COMMAND fyzzxyzzy_source_sc_gpu_pcm_scene
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_sap_spirv.manifest"
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_pcm_spv.manifest"
        "${FYZZXYZZY_SOURCE_DY_DISTANCE_SPV}"
        "${FYZZXYZZY_SOURCE_DY_CONVEX_SPV}" friction_normal)
    set_tests_properties(fyzzxyzzy_source_sc_gpu_pcm_scene_friction_normal
      PROPERTIES TIMEOUT 180)
    add_test(NAME fyzzxyzzy_source_sc_gpu_pcm_scene_device_admission
      COMMAND fyzzxyzzy_source_sc_gpu_pcm_scene
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_sap_spirv.manifest"
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_pcm_spv.manifest"
        "${FYZZXYZZY_SOURCE_DY_DISTANCE_SPV}"
        "${FYZZXYZZY_SOURCE_DY_CONVEX_SPV}" device_admission)
    set_tests_properties(fyzzxyzzy_source_sc_gpu_pcm_scene_device_admission
      PROPERTIES TIMEOUT 180)
    add_test(NAME fyzzxyzzy_source_sc_gpu_pcm_scene_device_admission_scene
      COMMAND fyzzxyzzy_source_sc_gpu_pcm_scene
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_sap_spirv.manifest"
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_pcm_spv.manifest"
        "${FYZZXYZZY_SOURCE_DY_DISTANCE_SPV}"
        "${FYZZXYZZY_SOURCE_DY_CONVEX_SPV}" device_admission_scene)
    add_test(NAME fyzzxyzzy_source_sc_gpu_pcm_scene_device_admission_mixed_scene
      COMMAND fyzzxyzzy_source_sc_gpu_pcm_scene
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_sap_spirv.manifest"
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_pcm_spv.manifest"
        "${FYZZXYZZY_SOURCE_DY_DISTANCE_SPV}"
        "${FYZZXYZZY_SOURCE_DY_CONVEX_SPV}" device_admission_mixed_scene)
    add_test(NAME fyzzxyzzy_source_sc_gpu_pcm_scene_device_admission_joint_scene
      COMMAND fyzzxyzzy_source_sc_gpu_pcm_scene
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_sap_spirv.manifest"
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_pcm_spv.manifest"
        "${FYZZXYZZY_SOURCE_DY_DISTANCE_SPV}"
        "${FYZZXYZZY_SOURCE_DY_CONVEX_SPV}" device_admission_joint_scene)
    add_test(NAME fyzzxyzzy_source_sc_gpu_pcm_scene_dual_hub
      COMMAND fyzzxyzzy_source_sc_gpu_pcm_scene
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_sap_spirv.manifest"
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_pcm_spv.manifest"
        "${FYZZXYZZY_SOURCE_DY_DISTANCE_SPV}"
        "${FYZZXYZZY_SOURCE_DY_CONVEX_SPV}" dual_hub)
    set_tests_properties(fyzzxyzzy_source_sc_gpu_pcm_scene_dual_hub
      PROPERTIES TIMEOUT 180)
    add_test(NAME fyzzxyzzy_source_sc_gpu_pcm_scene_star_island_10k
      COMMAND fyzzxyzzy_source_sc_gpu_pcm_scene
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_sap_spirv.manifest"
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_pcm_spv.manifest"
        "${FYZZXYZZY_SOURCE_DY_DISTANCE_SPV}"
        "${FYZZXYZZY_SOURCE_DY_CONVEX_SPV}" star_island_10k)
    set_tests_properties(fyzzxyzzy_source_sc_gpu_pcm_scene_star_island_10k
      PROPERTIES TIMEOUT 240)
    add_test(NAME fyzzxyzzy_source_sc_gpu_pcm_scene_zero_response_wide
      COMMAND fyzzxyzzy_source_sc_gpu_pcm_scene
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_sap_spirv.manifest"
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_pcm_spv.manifest"
        "${FYZZXYZZY_SOURCE_DY_DISTANCE_SPV}"
        "${FYZZXYZZY_SOURCE_DY_CONVEX_SPV}" zero_response_wide)
    set_tests_properties(fyzzxyzzy_source_sc_gpu_pcm_scene_zero_response_wide
      PROPERTIES TIMEOUT 240)
    
    add_test(NAME fyzzxyzzy_owned_sap_gpu_aabb_scene_lifecycle
      COMMAND fyzzxyzzy_owned_sap_gpu_aabb_scene_lifecycle
        ${FYZZXYZZY_NATIVE_GPU_SAP_SPIRV_BINARIES}
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/fyzzxyzzy_native_sap_spirv.manifest")









  endif()

  if(FYZZXYZZY_ENABLE_PHYSX_SOURCE)
  fyzzxyzzy_add_gpu_source_stages(
    fyzzxyzzy_physx_gpu_stages FyzzXYZZY::Compute
    fyzzxyzzy_source_gpu_primitives)

  if(MSVC)
    target_compile_options(fyzzxyzzy_compute PRIVATE /W4)
  else()
    target_compile_options(fyzzxyzzy_compute PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  if(BUILD_TESTING)
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_vulkan_memory_smoke
      SOURCES tests/vulkan_memory_smoke.cpp
      LIBRARIES FyzzXYZZY::Compute)
    # Exercise CUdeviceptr+offset host lowering against a real Vulkan
    # device-local upload/copy and submission-safe buffer retirement.
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_cuda_host_transfer
      SOURCES tests/physx_gpu_cuda_host_transfer.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/simulationcontroller/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/lowlevelaabb/include" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/common/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpucommon/include" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/lowlevel/software/include"
      LIBRARIES FyzzXYZZY::Compute fyzzxyzzy_physx_cuda_host_address fyzzxyzzy_physx_original_gpu_heap physx_lib fyzzxyzzy_physx_gpu_stages)


    fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_sap_broadphase_descriptor_native
      SOURCES tests/physx_gpu_sap_broadphase_descriptor_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/lowlevelaabb/include" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/common/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpucommon/include" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/lowlevel/software/include"
      LIBRARIES FyzzXYZZY::Compute fyzzxyzzy_physx_cuda_host_address fyzzxyzzy_physx_original_gpu_heap physx_lib)

    find_program(FYZZXYZZY_GLSLANG_VALIDATOR NAMES glslangValidator REQUIRED)
    set(FYZZXYZZY_AFFINE_SHADER "${CMAKE_CURRENT_BINARY_DIR}/kernels/affine.comp.spv")
    add_custom_command(
      OUTPUT "${FYZZXYZZY_AFFINE_SHADER}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory
        "${CMAKE_CURRENT_BINARY_DIR}/kernels"
      COMMAND "${FYZZXYZZY_GLSLANG_VALIDATOR}" -V -S comp
        -o "${FYZZXYZZY_AFFINE_SHADER}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/kernels/affine.comp"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tests/kernels/affine.comp"
      VERBATIM
    )
    add_custom_target(fyzzxyzzy_dispatch_shader DEPENDS "${FYZZXYZZY_AFFINE_SHADER}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_vulkan_dispatch_smoke
      SOURCES tests/vulkan_dispatch_smoke.cpp
      LIBRARIES FyzzXYZZY::Compute
      DEPENDS fyzzxyzzy_dispatch_shader
      ARGS "${FYZZXYZZY_AFFINE_SHADER}")

    # Only this source-derived PhysX acceptance test requires DXC. Normal
    # Vulkan compute/memory/dispatch tests remain usable without it.
    option(FYZZXYZZY_BUILD_PHYSX_GPU_AABB_TEST
      "Enable PhysX GPU AABB HLSL/SPIR-V acceptance test (requires DXC)" OFF)
    if(FYZZXYZZY_BUILD_PHYSX_GPU_AABB_TEST OR FYZZXYZZY_BUILD_SOURCE_GPU_TESTS)
      fyzzxyzzy_require_spirv_dxc()
      # Verify a physically fixed 32-lane subgroup through actual shader execution.
      set(FYZZXYZZY_WAVE32_SPV
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/native_wave32_contract.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_WAVE32_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/native_wave32_contract.hlsl" cs_6_6 main)
      add_custom_target(fyzzxyzzy_wave32_spv DEPENDS "${FYZZXYZZY_WAVE32_SPV}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_wave32_contract
        SOURCES tests/native_wave32_contract.cpp
        LIBRARIES FyzzXYZZY::Compute
        DEPENDS fyzzxyzzy_wave32_spv
        ARGS "${FYZZXYZZY_WAVE32_SPV}")

    endif()
    if(FYZZXYZZY_BUILD_PHYSX_GPU_AABB_TEST)
      # PhysX broadphase.cu::translateAABBsLaunch is compiled from one HLSL
      # source for Vulkan SPIR-V and (in Windows CI) D3D12 DXIL.
      fyzzxyzzy_require_spirv_dxc()
      set(FYZZXYZZY_MULTI_RESOURCE_SPV
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/native_multi_resource_bindings.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_MULTI_RESOURCE_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/native_multi_resource_bindings.hlsl" cs_6_0 main)
      add_custom_target(fyzzxyzzy_native_multi_resource_spv
        DEPENDS "${FYZZXYZZY_MULTI_RESOURCE_SPV}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_native_multi_resource
        SOURCES tests/physx_gpu_native_multi_resource.cpp
        LIBRARIES FyzzXYZZY::Compute
        DEPENDS fyzzxyzzy_native_multi_resource_spv
        ARGS "${FYZZXYZZY_MULTI_RESOURCE_SPV}")
      set_tests_properties(fyzzxyzzy_native_multi_resource PROPERTIES SKIP_RETURN_CODE 77)
      set(FYZZXYZZY_PHYSX_AABB_SHADER
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_translate_aabbs.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_AABB_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_translate_aabbs.hlsl" cs_6_0 main)
      add_custom_target(fyzzxyzzy_physx_aabb_shader DEPENDS "${FYZZXYZZY_PHYSX_AABB_SHADER}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_aabb_encoding
        SOURCES tests/physx_gpu_aabb_encoding.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
        LIBRARIES fyzzxyzzy_source_gpu_primitives
        DEPENDS fyzzxyzzy_physx_aabb_shader
        ARGS "${FYZZXYZZY_PHYSX_AABB_SHADER}")
      # Original CUDA _launch ABI: 11 argument pointers, original 256-thread
      # block layout, CUdeviceptr interior offsets, native shader lowering.
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_cuda_aabb_launch
        SOURCES tests/physx_gpu_cuda_aabb_launch.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
        LIBRARIES fyzzxyzzy_source_gpu_primitives
        DEPENDS fyzzxyzzy_physx_aabb_shader
        ARGS "${FYZZXYZZY_PHYSX_AABB_SHADER}")

      # Execute the source PxgBroadPhaseDesc overlap-work producer with
      # independent native heap roots; retain original per-field ownership.
      set(FYZZXYZZY_SOURCE_OVERLAP_NATIVE_SPV
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_overlap_work_native.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_OVERLAP_NATIVE_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_overlap_work_native.hlsl" cs_6_0 main)
      add_custom_target(fyzzxyzzy_physx_source_overlap_native_spv
        DEPENDS "${FYZZXYZZY_SOURCE_OVERLAP_NATIVE_SPV}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_source_overlap_native
        SOURCES tests/physx_gpu_source_overlap_native.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include"
        LIBRARIES fyzzxyzzy_physx_gpu_stages fyzzxyzzy_physx_cuda_host_address
        DEPENDS fyzzxyzzy_physx_source_overlap_native_spv
        ARGS "${FYZZXYZZY_SOURCE_OVERLAP_NATIVE_SPV}")

      # Original 32x256 overlap histogram compute/output scans, source-owned
      # independent roots and GPU-resident descriptor counters.
      set(FYZZXYZZY_SOURCE_SCAN_SPV_FILES)
      foreach(_phase first second)
        set(_shader "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_overlap_prefix_${_phase}_native.hlsl")
        set(_spv "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_overlap_prefix_${_phase}_native.spv")
        fyzzxyzzy_compile_hlsl("${_spv}" "${_shader}" cs_6_0 main)
        list(APPEND FYZZXYZZY_SOURCE_SCAN_SPV_FILES "${_spv}")
      endforeach()
      add_custom_target(fyzzxyzzy_physx_source_scan_spv
        DEPENDS ${FYZZXYZZY_SOURCE_SCAN_SPV_FILES})
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_source_scan_native
        SOURCES tests/physx_gpu_source_overlap_prefix_native.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include"
        LIBRARIES fyzzxyzzy_physx_gpu_stages fyzzxyzzy_physx_cuda_host_address
        DEPENDS fyzzxyzzy_physx_source_scan_spv
        ARGS ${FYZZXYZZY_SOURCE_SCAN_SPV_FILES})
      set_tests_properties(fyzzxyzzy_physx_source_scan_native PROPERTIES SKIP_RETURN_CODE 77)

      # BP_GENERATE_FOUNDPAIR_NEWBOUNDS: original 64x256, GPU descriptor
      # counters and native source heap-root views without arena repacking.
      set(FYZZXYZZY_SOURCE_PAIRS_SPV
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_newbounds_pairs_wave_native.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_PAIRS_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_newbounds_pairs_wave_native.hlsl" cs_6_0 main)
      add_custom_target(fyzzxyzzy_physx_source_pairs_spv
        DEPENDS "${FYZZXYZZY_SOURCE_PAIRS_SPV}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_source_pairs_native
        SOURCES tests/physx_gpu_source_newbounds_pairs_native.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include"
        LIBRARIES fyzzxyzzy_physx_gpu_stages fyzzxyzzy_physx_cuda_host_address
        DEPENDS fyzzxyzzy_physx_source_pairs_spv
        ARGS "${FYZZXYZZY_SOURCE_PAIRS_SPV}")
      set_tests_properties(fyzzxyzzy_physx_source_pairs_native PROPERTIES SKIP_RETURN_CODE 77)

      # PxgCudaBroadPhaseSap::generateNewPairsKernel - four ordered source
      # dispatches, one GPU batch, no intermediate host data transfers.
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_source_sequence_native
        SOURCES tests/physx_gpu_source_newbounds_sequence_native.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include"
        LIBRARIES fyzzxyzzy_physx_gpu_stages fyzzxyzzy_physx_cuda_host_address
        DEPENDS fyzzxyzzy_physx_source_overlap_native_spv fyzzxyzzy_physx_source_scan_spv fyzzxyzzy_physx_source_pairs_spv
        ARGS "${FYZZXYZZY_SOURCE_OVERLAP_NATIVE_SPV}" ${FYZZXYZZY_SOURCE_SCAN_SPV_FILES} "${FYZZXYZZY_SOURCE_PAIRS_SPV}")
      set_tests_properties(fyzzxyzzy_physx_source_sequence_native PROPERTIES
        SKIP_RETURN_CODE 77)

      # Lower PhysX mStream memsetD32Async into an ordered native GPU
      # dispatch. Original CUdeviceptr slices remain source-owned.
      set(FYZZXYZZY_SOURCE_D32_FILL_SPV
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_fill_d32_native.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_D32_FILL_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_fill_d32_native.hlsl" cs_6_0 main)
      add_custom_target(fyzzxyzzy_physx_source_d32_fill_spv
        DEPENDS "${FYZZXYZZY_SOURCE_D32_FILL_SPV}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_source_d32_fill_native
        SOURCES tests/physx_gpu_source_fill_d32_native.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
        LIBRARIES fyzzxyzzy_source_gpu_primitives
        DEPENDS fyzzxyzzy_physx_source_d32_fill_spv
        ARGS "${FYZZXYZZY_SOURCE_D32_FILL_SPV}")
      set_tests_properties(fyzzxyzzy_physx_source_d32_fill_native PROPERTIES
        SKIP_RETURN_CODE 77)

      # First three operations of source computeRegionHistogramKernel:
      # two original D32 clears, then BP_CREATE_REGIONS over native source buffers.
      set(FYZZXYZZY_SOURCE_REGION_CREATE_SPV
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_region_create_native.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_REGION_CREATE_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_region_create_native.hlsl" cs_6_0 main)
      add_custom_target(fyzzxyzzy_physx_source_region_create_spv
        DEPENDS "${FYZZXYZZY_SOURCE_REGION_CREATE_SPV}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_source_region_create_native
        SOURCES tests/physx_gpu_source_region_create_native.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include"
        LIBRARIES fyzzxyzzy_physx_gpu_stages fyzzxyzzy_physx_cuda_host_address
        DEPENDS fyzzxyzzy_physx_source_d32_fill_spv fyzzxyzzy_physx_source_region_create_spv
        ARGS "${FYZZXYZZY_SOURCE_D32_FILL_SPV}" "${FYZZXYZZY_SOURCE_REGION_CREATE_SPV}" "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_region_histogram_first_native.spv" "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_region_histogram_wave_native.spv" "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_region_histogram_second_native.spv")
      set_tests_properties(fyzzxyzzy_physx_source_region_create_native PROPERTIES
        SKIP_RETURN_CODE 77)
      add_test(NAME fyzzxyzzy_physx_ten_operation_chain
        COMMAND fyzzxyzzy_physx_source_region_create_native
          "${FYZZXYZZY_SOURCE_D32_FILL_SPV}"
          "${FYZZXYZZY_SOURCE_REGION_CREATE_SPV}"
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_region_histogram_first_native.spv"
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_region_histogram_wave_native.spv"
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_region_histogram_second_native.spv"
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_active_writeout.spv"
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_active_compute_wave.spv"
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_active_compute_portable.spv"
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_active_output.spv")
      set_tests_properties(fyzzxyzzy_physx_ten_operation_chain PROPERTIES
        SKIP_RETURN_CODE 77)
      # Source native 7+3 region stages and four new-bounds kernels share
      # original PxgBroadPhaseDesc, CUDA allocations, and one submission.
      add_dependencies(fyzzxyzzy_physx_source_region_create_native
        fyzzxyzzy_physx_source_overlap_native_spv
        fyzzxyzzy_physx_source_scan_spv
        fyzzxyzzy_physx_source_pairs_spv)
      add_test(NAME fyzzxyzzy_physx_fourteen_operation_chain
        COMMAND fyzzxyzzy_physx_source_region_create_native
          "${FYZZXYZZY_SOURCE_D32_FILL_SPV}"
          "${FYZZXYZZY_SOURCE_REGION_CREATE_SPV}"
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_region_histogram_first_native.spv"
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_region_histogram_wave_native.spv"
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_region_histogram_second_native.spv"
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_active_writeout.spv"
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_active_compute_wave.spv"
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_active_compute_portable.spv"
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_active_output.spv"
          "${FYZZXYZZY_SOURCE_OVERLAP_NATIVE_SPV}"
          ${FYZZXYZZY_SOURCE_SCAN_SPV_FILES}
          "${FYZZXYZZY_SOURCE_PAIRS_SPV}")
      set_tests_properties(fyzzxyzzy_physx_fourteen_operation_chain PROPERTIES
        SKIP_RETURN_CODE 77)

      # Source-ordered four region histogram scans; scalar totals remain
      # within their original GPU-resident PxgBroadPhaseDesc fields.
      foreach(variant first wave second)
        set(FYZZXYZZY_SOURCE_REGION_HIST_${variant}_SPV
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_region_histogram_${variant}_native.spv")
        fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_REGION_HIST_${variant}_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_region_histogram_${variant}_native.hlsl" cs_6_0 main)
      endforeach()
      add_custom_target(fyzzxyzzy_physx_source_region_histograms_spv
        DEPENDS "${FYZZXYZZY_SOURCE_REGION_HIST_first_SPV}"
                "${FYZZXYZZY_SOURCE_REGION_HIST_wave_SPV}"
                "${FYZZXYZZY_SOURCE_REGION_HIST_second_SPV}")
      add_dependencies(fyzzxyzzy_physx_source_region_create_native
        fyzzxyzzy_physx_source_region_histograms_spv
        fyzzxyzzy_physx_source_active_writeout_shader
        fyzzxyzzy_physx_source_active_compute_wave_shader
        fyzzxyzzy_physx_source_active_compute_portable_shader
        fyzzxyzzy_physx_source_active_output_shader)
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_source_region_histograms_native
        SOURCES tests/physx_gpu_source_region_histograms_native.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include"
        LIBRARIES fyzzxyzzy_physx_gpu_stages fyzzxyzzy_physx_cuda_host_address
        DEPENDS fyzzxyzzy_physx_source_region_histograms_spv
        ARGS "${FYZZXYZZY_SOURCE_REGION_HIST_first_SPV}" "${FYZZXYZZY_SOURCE_REGION_HIST_wave_SPV}" "${FYZZXYZZY_SOURCE_REGION_HIST_second_SPV}")
      set_tests_properties(fyzzxyzzy_physx_source_region_histograms_native PROPERTIES
        SKIP_RETURN_CODE 77)

      # Original PxgBroadPhaseDesc fields and source CUDA virtual pointers,
      # native persistent backing growth and descriptor-only re-materialization.
      # Source pointer -> single-backing arena is a feasibility test,
      # not the production solution for PhysX's multiple heap roots.
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_source_descriptor
        SOURCES tests/physx_gpu_source_descriptor.cpp src/physx_gpu/source_newbounds_descriptor.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include"
        LIBRARIES fyzzxyzzy_physx_gpu_stages fyzzxyzzy_physx_cuda_host_address)



      # PhysX PxgAABBManager::postBroadPhase result-publication boundary:
      # GPU completion precedes found/lost-pair task reference release.
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_broadphase_completion
        SOURCES tests/physx_gpu_broadphase_completion.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpucommon/include" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/common/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/lowlevel/software/include"
        LIBRARIES fyzzxyzzy_physx_gpu_stages fyzzxyzzy_physx_original_gpu_heap)

      # Source-derived PxgBroadPhaseDesc subset and markRemovedPairsLaunch:
      # a single GPU arena, no per-pointer descriptors, exact SAP state oracle.
      set(FYZZXYZZY_PHYSX_REMOVED_ARENA_SHADER
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_mark_removed_pairs_arena.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_REMOVED_ARENA_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_mark_removed_pairs_arena.hlsl" cs_6_0 main)
      # Same source and dataflow: five offset fields are pre-resolved into
      # dispatch constants instead of loaded from the GPU descriptor.
      set(FYZZXYZZY_PHYSX_REMOVED_RESOLVED_SHADER
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_mark_removed_pairs_resolved.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_REMOVED_RESOLVED_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_mark_removed_pairs_arena.hlsl" cs_6_0 main
        FLAGS -D FYZZXYZZY_RESOLVED_SUBSET=1)
      add_custom_target(fyzzxyzzy_physx_removed_resolved_shader
        DEPENDS "${FYZZXYZZY_PHYSX_REMOVED_RESOLVED_SHADER}")
      add_custom_target(fyzzxyzzy_physx_removed_arena_shader
        DEPENDS "${FYZZXYZZY_PHYSX_REMOVED_ARENA_SHADER}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_mark_removed_arena
        SOURCES tests/physx_gpu_mark_removed_arena.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
        LIBRARIES fyzzxyzzy_physx_gpu_stages
        DEPENDS fyzzxyzzy_physx_removed_arena_shader fyzzxyzzy_physx_removed_resolved_shader
        ARGS "${FYZZXYZZY_PHYSX_REMOVED_ARENA_SHADER}" "${FYZZXYZZY_PHYSX_REMOVED_RESOLVED_SHADER}")

      # markRemovedPairsProjectionsLaunch, after the incremental SAP pass.
      set(FYZZXYZZY_PHYSX_REMOVED_PROJECTIONS_SHADER
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_removed_projections_arena.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_REMOVED_PROJECTIONS_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_removed_projections_arena.hlsl" cs_6_0 main)
      add_custom_target(fyzzxyzzy_physx_removed_projections_shader
        DEPENDS "${FYZZXYZZY_PHYSX_REMOVED_PROJECTIONS_SHADER}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_removed_projections
        SOURCES tests/physx_gpu_removed_projections.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
        LIBRARIES fyzzxyzzy_physx_gpu_stages
        DEPENDS fyzzxyzzy_physx_removed_arena_shader fyzzxyzzy_physx_removed_projections_shader
        ARGS "${FYZZXYZZY_PHYSX_REMOVED_ARENA_SHADER}" "${FYZZXYZZY_PHYSX_REMOVED_PROJECTIONS_SHADER}")
      # PhysX broadphase.cu::markCreatedPairsLaunch (32x256).
      set(FYZZXYZZY_PHYSX_CREATED_PAIRS_SHADER
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_created_pairs_arena.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_CREATED_PAIRS_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_created_pairs_arena.hlsl" cs_6_0 main)
      add_custom_target(fyzzxyzzy_physx_created_pairs_shader
        DEPENDS "${FYZZXYZZY_PHYSX_CREATED_PAIRS_SHADER}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_created_pairs
        SOURCES tests/physx_gpu_created_pairs.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
        LIBRARIES fyzzxyzzy_physx_gpu_stages
        DEPENDS fyzzxyzzy_physx_created_pairs_shader
        ARGS "${FYZZXYZZY_PHYSX_CREATED_PAIRS_SHADER}")

      # PhysX radixSortImpl.cu multi-block count stage (32x3x1024).
      set(FYZZXYZZY_PHYSX_RADIX_COUNT_SHADER
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_radix_count_arena.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_RADIX_COUNT_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_radix_count_arena.hlsl" cs_6_0 main)
      add_custom_target(fyzzxyzzy_physx_radix_count_shader
        DEPENDS "${FYZZXYZZY_PHYSX_RADIX_COUNT_SHADER}")
      set(FYZZXYZZY_PHYSX_RADIX_COUNT_WAVE_SHADER
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_radix_count_wave_arena.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_RADIX_COUNT_WAVE_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_radix_count_wave_arena.hlsl" cs_6_6 main)
      add_custom_target(fyzzxyzzy_physx_radix_count_wave_shader
        DEPENDS "${FYZZXYZZY_PHYSX_RADIX_COUNT_WAVE_SHADER}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_radix_count
        SOURCES tests/physx_gpu_radix_count.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
        LIBRARIES fyzzxyzzy_physx_gpu_stages
        DEPENDS fyzzxyzzy_physx_radix_count_shader fyzzxyzzy_physx_radix_count_wave_shader
        ARGS "${FYZZXYZZY_PHYSX_RADIX_COUNT_SHADER}" "${FYZZXYZZY_PHYSX_RADIX_COUNT_WAVE_SHADER}")

      # PhysX radixSortImpl.cu::radixSortMultiCalculateRanksLaunchWithCount.
      set(FYZZXYZZY_PHYSX_RADIX_SCATTER_SHADER
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_radix_scatter_arena.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_RADIX_SCATTER_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_radix_scatter_arena.hlsl" cs_6_0 main)
      add_custom_target(fyzzxyzzy_physx_radix_scatter_shader
        DEPENDS "${FYZZXYZZY_PHYSX_RADIX_SCATTER_SHADER}")

      # SM6.6 / Vulkan compute-subgroup fast path: 8 packed 2-digit scans
      # instead of 16 separate 1024-thread Hillis-Steele scans.
      set(FYZZXYZZY_PHYSX_RADIX_SCATTER_WAVE_SHADER
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_radix_scatter_wave_arena.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_RADIX_SCATTER_WAVE_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_radix_scatter_wave_arena.hlsl" cs_6_6 main)
      add_custom_target(fyzzxyzzy_physx_radix_scatter_wave_shader
        DEPENDS "${FYZZXYZZY_PHYSX_RADIX_SCATTER_WAVE_SHADER}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_radix_scatter
        SOURCES tests/physx_gpu_radix_scatter.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
        LIBRARIES fyzzxyzzy_physx_gpu_stages
        DEPENDS fyzzxyzzy_physx_radix_count_shader fyzzxyzzy_physx_radix_count_wave_shader fyzzxyzzy_physx_radix_scatter_shader fyzzxyzzy_physx_radix_scatter_wave_shader
        ARGS "${FYZZXYZZY_PHYSX_RADIX_COUNT_SHADER}" "${FYZZXYZZY_PHYSX_RADIX_SCATTER_SHADER}" "${FYZZXYZZY_PHYSX_RADIX_COUNT_WAVE_SHADER}" "${FYZZXYZZY_PHYSX_RADIX_SCATTER_WAVE_SHADER}")

      # broadphase.cu::initializeSapBox1DLaunch (ceil(2 * handles / 256)).
      set(FYZZXYZZY_PHYSX_SAP_BOX_INDICES_SHADER
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_box_indices_arena.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_SAP_BOX_INDICES_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_box_indices_arena.hlsl" cs_6_0 main)
      add_custom_target(fyzzxyzzy_physx_sap_box_indices_shader
        DEPENDS "${FYZZXYZZY_PHYSX_SAP_BOX_INDICES_SHADER}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_sap_box_indices
        SOURCES tests/physx_gpu_sap_box_indices.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
        LIBRARIES fyzzxyzzy_physx_gpu_stages
        DEPENDS fyzzxyzzy_physx_created_pairs_shader fyzzxyzzy_physx_radix_count_shader fyzzxyzzy_physx_radix_scatter_shader fyzzxyzzy_physx_sap_box_indices_shader fyzzxyzzy_physx_radix_count_wave_shader fyzzxyzzy_physx_radix_scatter_wave_shader
        ARGS "${FYZZXYZZY_PHYSX_CREATED_PAIRS_SHADER}" "${FYZZXYZZY_PHYSX_RADIX_COUNT_SHADER}" "${FYZZXYZZY_PHYSX_RADIX_SCATTER_SHADER}" "${FYZZXYZZY_PHYSX_SAP_BOX_INDICES_SHADER}" "${FYZZXYZZY_PHYSX_RADIX_COUNT_WAVE_SHADER}" "${FYZZXYZZY_PHYSX_RADIX_SCATTER_WAVE_SHADER}")

      # PhysX WR: initializeRadixRanks → eight radix passes → updateHandles.
      foreach(_sap_kernel IN ITEMS initialize_ranks update_handles)
        set(FYZZXYZZY_PHYSX_SAP_${_sap_kernel}_SHADER
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_${_sap_kernel}_arena.spv")
        fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_SAP_${_sap_kernel}_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_${_sap_kernel}_arena.hlsl" cs_6_0 main)
        add_custom_target(fyzzxyzzy_physx_sap_${_sap_kernel}_shader
          DEPENDS "${FYZZXYZZY_PHYSX_SAP_${_sap_kernel}_SHADER}")
      endforeach()
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_sap_ranked_sort
        SOURCES tests/physx_gpu_sap_ranked_sort.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
        LIBRARIES fyzzxyzzy_physx_gpu_stages
        DEPENDS fyzzxyzzy_physx_radix_count_shader fyzzxyzzy_physx_radix_scatter_shader fyzzxyzzy_physx_sap_initialize_ranks_shader fyzzxyzzy_physx_sap_update_handles_shader fyzzxyzzy_physx_radix_count_wave_shader fyzzxyzzy_physx_radix_scatter_wave_shader
        ARGS "${FYZZXYZZY_PHYSX_RADIX_COUNT_SHADER}" "${FYZZXYZZY_PHYSX_RADIX_SCATTER_SHADER}" "${FYZZXYZZY_PHYSX_SAP_initialize_ranks_SHADER}" "${FYZZXYZZY_PHYSX_SAP_update_handles_SHADER}" "${FYZZXYZZY_PHYSX_RADIX_COUNT_WAVE_SHADER}" "${FYZZXYZZY_PHYSX_RADIX_SCATTER_WAVE_SHADER}")

      # Original BP_COMPUTE_ENDPT_HISTOGRAM / BP_OUTPUT_ENDPT_HISTOGRAM.
      foreach(_hist_pass IN ITEMS first second)
        set(FYZZXYZZY_PHYSX_SAP_ENDPOINT_${_hist_pass}_SHADER
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_endpoint_histogram_${_hist_pass}_arena.spv")
        fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_SAP_ENDPOINT_${_hist_pass}_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_endpoint_histogram_${_hist_pass}_arena.hlsl" cs_6_0 main)
        add_custom_target(fyzzxyzzy_physx_sap_endpoint_${_hist_pass}_shader
          DEPENDS "${FYZZXYZZY_PHYSX_SAP_ENDPOINT_${_hist_pass}_SHADER}")
      endforeach()

      # Source's packed 10-bit triple-counter first pass, native SM6.6
      # wave prefix; the original first-pass shader stays as the oracle
      # fallback and the original second-pass output kernel is unchanged.
      set(FYZZXYZZY_PHYSX_SAP_ENDPOINT_WAVE_SHADER
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_endpoint_histogram_wave.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_SAP_ENDPOINT_WAVE_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_endpoint_histogram_wave_arena.hlsl" cs_6_6 main)
      add_custom_target(fyzzxyzzy_physx_sap_endpoint_wave_shader
        DEPENDS "${FYZZXYZZY_PHYSX_SAP_ENDPOINT_WAVE_SHADER}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_sap_endpoint_histogram
        SOURCES tests/physx_gpu_sap_endpoint_histogram.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
        LIBRARIES fyzzxyzzy_physx_gpu_stages
        DEPENDS fyzzxyzzy_physx_sap_endpoint_first_shader fyzzxyzzy_physx_sap_endpoint_second_shader fyzzxyzzy_physx_sap_endpoint_wave_shader
        ARGS "${FYZZXYZZY_PHYSX_SAP_ENDPOINT_first_SHADER}" "${FYZZXYZZY_PHYSX_SAP_ENDPOINT_second_SHADER}" "${FYZZXYZZY_PHYSX_SAP_ENDPOINT_WAVE_SHADER}")

      # PhysX BP_COMPUTE_INCREMENTAL_CMP_COUNTS1 / COUNTS2 (32x256).
      foreach(_comparison_pass IN ITEMS first second)
        set(FYZZXYZZY_PHYSX_SAP_COMPARISONS_${_comparison_pass}_SHADER
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_incremental_comparisons_${_comparison_pass}_arena.spv")
        fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_SAP_COMPARISONS_${_comparison_pass}_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_incremental_comparisons_${_comparison_pass}_arena.hlsl" cs_6_0 main)
        add_custom_target(fyzzxyzzy_physx_sap_comparisons_${_comparison_pass}_shader
          DEPENDS "${FYZZXYZZY_PHYSX_SAP_COMPARISONS_${_comparison_pass}_SHADER}")
      endforeach()

      # PhysX stage1 CUDA warp-first scan: 3 independent 32-bit counts,
      # one native wave prefix per axis and original 32x256 launch.
      set(FYZZXYZZY_PHYSX_SAP_COMPARISONS_WAVE_SHADER
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_incremental_comparisons_wave.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_SAP_COMPARISONS_WAVE_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_incremental_comparisons_wave_arena.hlsl" cs_6_6 main)
      add_custom_target(fyzzxyzzy_physx_sap_comparisons_wave_shader
        DEPENDS "${FYZZXYZZY_PHYSX_SAP_COMPARISONS_WAVE_SHADER}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_sap_incremental_comparisons
        SOURCES tests/physx_gpu_sap_incremental_comparisons.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
        LIBRARIES fyzzxyzzy_physx_gpu_stages
        DEPENDS fyzzxyzzy_physx_sap_endpoint_first_shader fyzzxyzzy_physx_sap_endpoint_second_shader fyzzxyzzy_physx_sap_comparisons_first_shader fyzzxyzzy_physx_sap_comparisons_second_shader fyzzxyzzy_physx_sap_endpoint_wave_shader fyzzxyzzy_physx_sap_comparisons_wave_shader
        ARGS "${FYZZXYZZY_PHYSX_SAP_ENDPOINT_first_SHADER}" "${FYZZXYZZY_PHYSX_SAP_ENDPOINT_second_SHADER}" "${FYZZXYZZY_PHYSX_SAP_COMPARISONS_first_SHADER}" "${FYZZXYZZY_PHYSX_SAP_COMPARISONS_second_SHADER}" "${FYZZXYZZY_PHYSX_SAP_ENDPOINT_WAVE_SHADER}" "${FYZZXYZZY_PHYSX_SAP_COMPARISONS_WAVE_SHADER}")

      # PhysX BP_INCREMENTAL_SAP: 256 x 3 x 256 source dispatch.
      set(FYZZXYZZY_PHYSX_SAP_INCREMENTAL_PAIRS_SHADER
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_incremental_pairs_arena.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_SAP_INCREMENTAL_PAIRS_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_incremental_pairs_arena.hlsl" cs_6_0 main)
      add_custom_target(fyzzxyzzy_physx_sap_incremental_pairs_shader
        DEPENDS "${FYZZXYZZY_PHYSX_SAP_INCREMENTAL_PAIRS_SHADER}")
            # Native packed found/lost wave scan, original 256x3x256 dispatch.
      set(FYZZXYZZY_PHYSX_SAP_INCREMENTAL_PAIRS_WAVE_SHADER "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_incremental_pairs_wave_arena.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_SAP_INCREMENTAL_PAIRS_WAVE_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_incremental_pairs_wave_arena.hlsl" cs_6_6 main)
      add_custom_target(fyzzxyzzy_physx_sap_incremental_pairs_wave_shader DEPENDS "${FYZZXYZZY_PHYSX_SAP_INCREMENTAL_PAIRS_WAVE_SHADER}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_sap_incremental_pairs
        SOURCES tests/physx_gpu_sap_incremental_pairs.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
        LIBRARIES fyzzxyzzy_physx_gpu_stages
        DEPENDS fyzzxyzzy_physx_sap_endpoint_first_shader fyzzxyzzy_physx_sap_endpoint_second_shader fyzzxyzzy_physx_sap_comparisons_first_shader fyzzxyzzy_physx_sap_comparisons_second_shader fyzzxyzzy_physx_sap_incremental_pairs_shader fyzzxyzzy_physx_sap_endpoint_wave_shader fyzzxyzzy_physx_sap_comparisons_wave_shader fyzzxyzzy_physx_sap_incremental_pairs_wave_shader
        ARGS "${FYZZXYZZY_PHYSX_SAP_ENDPOINT_first_SHADER}" "${FYZZXYZZY_PHYSX_SAP_ENDPOINT_second_SHADER}" "${FYZZXYZZY_PHYSX_SAP_COMPARISONS_first_SHADER}" "${FYZZXYZZY_PHYSX_SAP_COMPARISONS_second_SHADER}" "${FYZZXYZZY_PHYSX_SAP_INCREMENTAL_PAIRS_SHADER}" "${FYZZXYZZY_PHYSX_SAP_ENDPOINT_WAVE_SHADER}" "${FYZZXYZZY_PHYSX_SAP_COMPARISONS_WAVE_SHADER}" "${FYZZXYZZY_PHYSX_SAP_INCREMENTAL_PAIRS_WAVE_SHADER}")

    # Original PxgCudaBroadPhaseSap::initializeSapBoxKernel source allocations.
    set(FYZZXYZZY_SOURCE_SAPBOX_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sapbox_indices_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_SAPBOX_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sapbox_indices_native.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_source_sapbox_spv DEPENDS "${FYZZXYZZY_SOURCE_SAPBOX_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_source_sapbox_indices_native
      SOURCES tests/physx_gpu_source_sapbox_indices_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include"
      LIBRARIES fyzzxyzzy_physx_gpu_stages
      DEPENDS fyzzxyzzy_source_sapbox_spv
      ARGS "${FYZZXYZZY_SOURCE_SAPBOX_SPV}")

    # Original BP_MARK_DELETEDPAIRS and BP_UPDATE_DELETEDPAIRS on
    # PxgBroadPhaseDesc's separate source GPU allocations.
    set(FYZZXYZZY_SOURCE_SAP_REMOVED_MARK_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_mark_removed_native.spv")
    set(FYZZXYZZY_SOURCE_SAP_REMOVED_PROJ_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_remove_projections_native.spv")
    foreach(part IN ITEMS mark_removed remove_projections)
      set(shader_src "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_${part}_native.hlsl")
      set(shader_out "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_${part}_native.spv")
      fyzzxyzzy_compile_hlsl("${shader_out}" "${shader_src}" cs_6_0 main)
    endforeach()
    add_custom_target(fyzzxyzzy_source_sap_removed_spv
      DEPENDS "${FYZZXYZZY_SOURCE_SAP_REMOVED_MARK_SPV}" "${FYZZXYZZY_SOURCE_SAP_REMOVED_PROJ_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_source_sap_removed_native
      SOURCES tests/physx_gpu_source_sap_removed_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include"
      LIBRARIES fyzzxyzzy_physx_gpu_stages
      DEPENDS fyzzxyzzy_source_sap_removed_spv
      ARGS "${FYZZXYZZY_SOURCE_SAP_REMOVED_MARK_SPV}" "${FYZZXYZZY_SOURCE_SAP_REMOVED_PROJ_SPV}")

    # Original GPU AABB-manager changed/added/removed bitmap projection update.
    set(FYZZXYZZY_SOURCE_SAP_UPDATED_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_updated_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_SAP_UPDATED_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_updated_native.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_source_sap_updated_spv
      DEPENDS "${FYZZXYZZY_SOURCE_SAP_UPDATED_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_source_sap_updated_native
      SOURCES tests/physx_gpu_source_sap_updated_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include"
      LIBRARIES fyzzxyzzy_physx_gpu_stages
      DEPENDS fyzzxyzzy_source_sap_updated_spv
      ARGS "${FYZZXYZZY_SOURCE_SAP_UPDATED_SPV}")

    # Source BP_UPDATE_CREATEDPAIRS writes into source-owned projections,
    # current endpoint handles and old integer bounds before WOR sorting.
    set(FYZZXYZZY_SOURCE_SAP_CREATED_SPV
      "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_created_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_SAP_CREATED_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_created_native.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_source_sap_created_spv
      DEPENDS "${FYZZXYZZY_SOURCE_SAP_CREATED_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_source_sap_created_native
      SOURCES tests/physx_gpu_source_sap_created_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include"
      LIBRARIES fyzzxyzzy_physx_gpu_stages
      DEPENDS fyzzxyzzy_source_sap_created_spv
      ARGS "${FYZZXYZZY_SOURCE_SAP_CREATED_SPV}")

    # Original WR/WOR radix pointers, eight stable LSD passes, preserved handles.
    set(FYZZXYZZY_SOURCE_SAP_RADIX_INIT_RANKS_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_init_ranks_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_SAP_RADIX_INIT_RANKS_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_init_ranks_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_COUNT_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_radix_count_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_COUNT_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_radix_count_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_SCATTER_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_radix_scatter_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_SCATTER_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_radix_scatter_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_SOURCE_SAP_RADIX_GATHER_HANDLES_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_gather_handles_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_SAP_RADIX_GATHER_HANDLES_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_gather_handles_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_COUNT_WAVE_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_radix_count_wave_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_COUNT_WAVE_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_radix_count_wave_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_SCATTER_WAVE_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_radix_scatter_wave_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_SCATTER_WAVE_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_radix_scatter_wave_native.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_source_sap_radix_spv DEPENDS "${FYZZXYZZY_SOURCE_SAP_RADIX_INIT_RANKS_SPV}" "${FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_COUNT_SPV}" "${FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_SCATTER_SPV}" "${FYZZXYZZY_SOURCE_SAP_RADIX_GATHER_HANDLES_SPV}" "${FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_COUNT_WAVE_SPV}" "${FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_SCATTER_WAVE_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_source_sap_radix_native
      SOURCES tests/physx_gpu_source_sap_radix_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpucommon/include" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include"
      LIBRARIES fyzzxyzzy_physx_gpu_stages
      DEPENDS fyzzxyzzy_source_sap_radix_spv
      ARGS "${FYZZXYZZY_SOURCE_SAP_RADIX_INIT_RANKS_SPV}" "${FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_COUNT_SPV}" "${FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_SCATTER_SPV}" "${FYZZXYZZY_SOURCE_SAP_RADIX_GATHER_HANDLES_SPV}" "${FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_COUNT_WAVE_SPV}" "${FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_SCATTER_WAVE_SPV}")
    # Explicit, hardware-dependent profiling; never part of CTest or CI
    # pass/fail thresholds. Compile the real source WR radix shaders.
    add_custom_target(fyzzxyzzy_source_sap_radix_profile_vulkan
      COMMAND "$<TARGET_FILE:fyzzxyzzy_physx_source_sap_radix_native>"
        "${FYZZXYZZY_SOURCE_SAP_RADIX_INIT_RANKS_SPV}"
        "${FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_COUNT_SPV}"
        "${FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_SCATTER_SPV}"
        "${FYZZXYZZY_SOURCE_SAP_RADIX_GATHER_HANDLES_SPV}"
        "${FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_COUNT_WAVE_SPV}"
        "${FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_SCATTER_WAVE_SPV}"
        --benchmark
      DEPENDS fyzzxyzzy_physx_source_sap_radix_native
      USES_TERMINAL VERBATIM)
    add_custom_target(fyzzxyzzy_source_sap_radix_profile_alternating_vulkan
      COMMAND "$<TARGET_FILE:fyzzxyzzy_physx_source_sap_radix_native>"
        "${FYZZXYZZY_SOURCE_SAP_RADIX_INIT_RANKS_SPV}"
        "${FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_COUNT_SPV}"
        "${FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_SCATTER_SPV}"
        "${FYZZXYZZY_SOURCE_SAP_RADIX_GATHER_HANDLES_SPV}"
        "${FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_COUNT_WAVE_SPV}"
        "${FYZZXYZZY_SOURCE_SAP_RADIX_RADIX_SCATTER_WAVE_SPV}"
        --benchmark-alternating
      DEPENDS fyzzxyzzy_physx_source_sap_radix_native
      USES_TERMINAL VERBATIM)

    # Source incremental comparison prefixes publish into the original GPU descriptor.
    set(FYZZXYZZY_SOURCE_SAP_INCREMENTAL_FIRST_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_incremental_counts_first_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_SAP_INCREMENTAL_FIRST_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_incremental_counts_first_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_SOURCE_SAP_INCREMENTAL_SECOND_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_incremental_counts_second_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_SAP_INCREMENTAL_SECOND_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_incremental_counts_second_native.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_source_sap_incremental_counts_spv DEPENDS "${FYZZXYZZY_SOURCE_SAP_INCREMENTAL_FIRST_SPV}" "${FYZZXYZZY_SOURCE_SAP_INCREMENTAL_SECOND_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_source_sap_incremental_counts_native
      SOURCES tests/physx_gpu_source_sap_incremental_counts_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include"
      LIBRARIES fyzzxyzzy_physx_gpu_stages
      DEPENDS fyzzxyzzy_source_sap_incremental_counts_spv
      ARGS "${FYZZXYZZY_SOURCE_SAP_INCREMENTAL_FIRST_SPV}" "${FYZZXYZZY_SOURCE_SAP_INCREMENTAL_SECOND_SPV}")

    # Original two 32x3x256 SAP endpoint histogram launches (48 source views).
    set(FYZZXYZZY_SOURCE_SAP_HIST_FIRST_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_endpoint_histograms_first_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_SAP_HIST_FIRST_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_endpoint_histograms_first_native.hlsl" cs_6_0 main)
    set(FYZZXYZZY_SOURCE_SAP_HIST_SECOND_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_endpoint_histograms_second_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_SAP_HIST_SECOND_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_endpoint_histograms_second_native.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_source_sap_hist_spv DEPENDS "${FYZZXYZZY_SOURCE_SAP_HIST_FIRST_SPV}" "${FYZZXYZZY_SOURCE_SAP_HIST_SECOND_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_source_sap_endpoint_histograms_native
      SOURCES tests/physx_gpu_source_sap_endpoint_histograms_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include"
      LIBRARIES fyzzxyzzy_physx_gpu_stages
      DEPENDS fyzzxyzzy_source_sap_hist_spv
      ARGS "${FYZZXYZZY_SOURCE_SAP_HIST_FIRST_SPV}" "${FYZZXYZZY_SOURCE_SAP_HIST_SECOND_SPV}")

    # Source BP_INCREMENTAL_SAP consumes original per-axis comparisons
    # and writes original GPU PxgBroadPhaseDesc found/lost report indices.
    set(FYZZXYZZY_SOURCE_SAP_INCREMENTAL_PAIRS_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_incremental_pairs_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_SAP_INCREMENTAL_PAIRS_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_incremental_pairs_native.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_source_sap_incremental_pairs_spv DEPENDS "${FYZZXYZZY_SOURCE_SAP_INCREMENTAL_PAIRS_SPV}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_source_sap_incremental_pairs_native
      SOURCES tests/physx_gpu_source_sap_incremental_pairs_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include"
      LIBRARIES fyzzxyzzy_physx_gpu_stages
      DEPENDS fyzzxyzzy_source_sap_incremental_pairs_spv
      ARGS "${FYZZXYZZY_SOURCE_SAP_INCREMENTAL_PAIRS_SPV}")

    # Source AABB-manager handles and GPU reports must lower to Sc
    # without a second volume registry or partial late publication.
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_source_sap_scene_boundary
      SOURCES tests/physx_gpu_source_sap_scene_boundary.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpucommon/include" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/lowlevelaabb/include"
      LIBRARIES fyzzxyzzy_physx_gpu_stages)








    
    # PhysX BP_CLEAR_NEWFLAG on the original seven GPU allocations.
    set(FYZZXYZZY_SOURCE_CLEAR_NEW_VULKAN "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_clear_new_flags_native.spv")
    fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_CLEAR_NEW_VULKAN}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_clear_new_flags_native.hlsl" cs_6_0 main)
    add_custom_target(fyzzxyzzy_source_clear_new_flags_spv DEPENDS "${FYZZXYZZY_SOURCE_CLEAR_NEW_VULKAN}")
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_source_clear_new_flags_native
      SOURCES tests/physx_gpu_source_clear_new_flags_native.cpp
      INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include"
      LIBRARIES fyzzxyzzy_physx_gpu_stages
      DEPENDS fyzzxyzzy_source_clear_new_flags_spv
      ARGS "${FYZZXYZZY_SOURCE_CLEAR_NEW_VULKAN}")
    
      # PhysX clearNewFlagLaunch: 32 x 256, after new-pair generation.
      set(FYZZXYZZY_PHYSX_SAP_CLEAR_NEW_FLAGS_SHADER
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_clear_new_flags_arena.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_SAP_CLEAR_NEW_FLAGS_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_clear_new_flags_arena.hlsl" cs_6_0 main)
      add_custom_target(fyzzxyzzy_physx_sap_clear_new_flags_shader
        DEPENDS "${FYZZXYZZY_PHYSX_SAP_CLEAR_NEW_FLAGS_SHADER}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_sap_clear_new_flags
        SOURCES tests/physx_gpu_sap_clear_new_flags.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
        LIBRARIES fyzzxyzzy_physx_gpu_stages
        DEPENDS fyzzxyzzy_physx_created_pairs_shader fyzzxyzzy_physx_radix_count_shader fyzzxyzzy_physx_radix_scatter_shader fyzzxyzzy_physx_sap_box_indices_shader fyzzxyzzy_physx_sap_clear_new_flags_shader fyzzxyzzy_physx_radix_count_wave_shader fyzzxyzzy_physx_radix_scatter_wave_shader
        ARGS "${FYZZXYZZY_PHYSX_CREATED_PAIRS_SHADER}" "${FYZZXYZZY_PHYSX_RADIX_COUNT_SHADER}" "${FYZZXYZZY_PHYSX_RADIX_SCATTER_SHADER}" "${FYZZXYZZY_PHYSX_SAP_BOX_INDICES_SHADER}" "${FYZZXYZZY_PHYSX_SAP_CLEAR_NEW_FLAGS_SHADER}" "${FYZZXYZZY_PHYSX_RADIX_COUNT_WAVE_SHADER}" "${FYZZXYZZY_PHYSX_RADIX_SCATTER_WAVE_SHADER}")

      # PhysX broadphase.cu::copyReports: 64 x 256 publication stage.
      set(FYZZXYZZY_PHYSX_BP_COPY_REPORTS_SHADER
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_broadphase_copy_reports_arena.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_BP_COPY_REPORTS_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_broadphase_copy_reports_arena.hlsl" cs_6_0 main)
      add_custom_target(fyzzxyzzy_physx_bp_copy_reports_shader
        DEPENDS "${FYZZXYZZY_PHYSX_BP_COPY_REPORTS_SHADER}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_bp_copy_reports
        SOURCES tests/physx_gpu_broadphase_copy_reports.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
        LIBRARIES fyzzxyzzy_physx_gpu_stages
        DEPENDS fyzzxyzzy_physx_bp_copy_reports_shader
        ARGS "${FYZZXYZZY_PHYSX_BP_COPY_REPORTS_SHADER}")

      # Pinned PhysX accumulateReportsStage_1 / _2: 32 x 4 x 256 each.
      foreach(_report_pass IN ITEMS first second)
        set(FYZZXYZZY_PHYSX_BP_REPORT_CLASS_${_report_pass}_SHADER
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_broadphase_report_classification_${_report_pass}_arena.spv")
        fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_BP_REPORT_CLASS_${_report_pass}_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_broadphase_report_classification_${_report_pass}_arena.hlsl" cs_6_0 main)
        add_custom_target(fyzzxyzzy_physx_bp_report_class_${_report_pass}_shader
          DEPENDS "${FYZZXYZZY_PHYSX_BP_REPORT_CLASS_${_report_pass}_SHADER}")
      endforeach()
      # Native wave reductions and stable compaction for the original
      # 32 x 4 x 256 report-classification dispatches.
      foreach(_report_pass IN ITEMS first second)
        set(FYZZXYZZY_PHYSX_BP_REPORT_CLASS_${_report_pass}_WAVE_SHADER
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_broadphase_report_classification_${_report_pass}_wave.spv")
        fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_BP_REPORT_CLASS_${_report_pass}_WAVE_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_broadphase_report_classification_${_report_pass}_wave_arena.hlsl" cs_6_6 main)
        add_custom_target(fyzzxyzzy_physx_bp_report_class_${_report_pass}_wave_shader
          DEPENDS "${FYZZXYZZY_PHYSX_BP_REPORT_CLASS_${_report_pass}_WAVE_SHADER}")
      endforeach()
      # Existing source report kernels, now bound directly to PhysX heap roots.
      set(FYZZXYZZY_SOURCE_REPORT_NATIVE_SPV_OUTPUTS "")
      foreach(_native_report IN ITEMS first second copy first_wave second_wave)
        if(_native_report MATCHES "wave")
          set(_native_shader_model cs_6_6)
        else()
          set(_native_shader_model cs_6_0)
        endif()
        set(_native_source
          "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_report_${_native_report}_native.hlsl")
        set(_native_binary
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_sap_report_${_native_report}_native.spv")
        fyzzxyzzy_compile_hlsl("${_native_binary}" "${_native_source}" "${_native_shader_model}" main
          DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_sap_report_multi_root_common.hlsli")
        list(APPEND FYZZXYZZY_SOURCE_REPORT_NATIVE_SPV_OUTPUTS "${_native_binary}")
      endforeach()
      add_custom_target(fyzzxyzzy_physx_source_report_multi_root_spv
        DEPENDS ${FYZZXYZZY_SOURCE_REPORT_NATIVE_SPV_OUTPUTS})

      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_bp_report_classification
        SOURCES tests/physx_gpu_broadphase_report_classification.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/lowlevelaabb/include" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpucommon/include" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/common/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/lowlevel/software/include"
        LIBRARIES fyzzxyzzy_physx_gpu_stages fyzzxyzzy_physx_original_gpu_heap
        DEPENDS fyzzxyzzy_physx_bp_report_class_first_shader fyzzxyzzy_physx_bp_report_class_second_shader fyzzxyzzy_physx_bp_report_class_first_wave_shader fyzzxyzzy_physx_bp_report_class_second_wave_shader fyzzxyzzy_physx_bp_copy_reports_shader fyzzxyzzy_physx_source_report_multi_root_spv
        ARGS "${FYZZXYZZY_PHYSX_BP_REPORT_CLASS_first_SHADER}" "${FYZZXYZZY_PHYSX_BP_REPORT_CLASS_second_SHADER}" "${FYZZXYZZY_PHYSX_BP_COPY_REPORTS_SHADER}" "${FYZZXYZZY_PHYSX_BP_REPORT_CLASS_first_WAVE_SHADER}" "${FYZZXYZZY_PHYSX_BP_REPORT_CLASS_second_WAVE_SHADER}" ${FYZZXYZZY_SOURCE_REPORT_NATIVE_SPV_OUTPUTS})

      # PhysX BP_CREATE_REGIONS: original 32 x 256 region-range producer.
      set(FYZZXYZZY_PHYSX_SAP_REGION_PRODUCER_SHADER
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_region_producer_arena.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_SAP_REGION_PRODUCER_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_region_producer_arena.hlsl" cs_6_0 main)
      add_custom_target(fyzzxyzzy_physx_sap_region_producer_shader
        DEPENDS "${FYZZXYZZY_PHYSX_SAP_REGION_PRODUCER_SHADER}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_sap_region_producer
        SOURCES tests/physx_gpu_sap_region_producer.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
        LIBRARIES fyzzxyzzy_physx_gpu_stages
        DEPENDS fyzzxyzzy_physx_sap_region_producer_shader
        ARGS "${FYZZXYZZY_PHYSX_SAP_REGION_PRODUCER_SHADER}")

      # Four distinct PhysX region histogram kernels, in source order.
      foreach(_region_kind IN ITEMS start region)
        foreach(_region_pass IN ITEMS first second)
          if(_region_kind STREQUAL "start")
            set(_region_flag 1)
          else()
            set(_region_flag 0)
          endif()
          set(FYZZXYZZY_PHYSX_SAP_REGION_${_region_kind}_${_region_pass}_SHADER
            "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_region_${_region_kind}_histogram_${_region_pass}.spv")
          fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_SAP_REGION_${_region_kind}_${_region_pass}_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_region_histogram_${_region_pass}_arena.hlsl" cs_6_0 main
            FLAGS -DFYZZXYZZY_REGION_START=${_region_flag})
          add_custom_target(fyzzxyzzy_physx_sap_region_${_region_kind}_${_region_pass}_shader
            DEPENDS "${FYZZXYZZY_PHYSX_SAP_REGION_${_region_kind}_${_region_pass}_SHADER}")
        endforeach()
      endforeach()
      # Fast source-style warp-prefix lowering; source geometry stays
      # 32x256 and the four scan/offset dispatches remain separate.
      foreach(_region_kind IN ITEMS start region)
        if(_region_kind STREQUAL "start")
          set(_region_flag 1)
        else()
          set(_region_flag 0)
        endif()
        set(FYZZXYZZY_PHYSX_SAP_REGION_${_region_kind}_WAVE_SHADER
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_region_${_region_kind}_histogram_wave.spv")
        fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_SAP_REGION_${_region_kind}_WAVE_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_region_histogram_wave_arena.hlsl" cs_6_6 main
          FLAGS -DFYZZXYZZY_REGION_START=${_region_flag})
        add_custom_target(fyzzxyzzy_physx_sap_region_${_region_kind}_wave_shader
          DEPENDS "${FYZZXYZZY_PHYSX_SAP_REGION_${_region_kind}_WAVE_SHADER}")
      endforeach()
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_sap_region_histograms
        SOURCES tests/physx_gpu_sap_region_producer.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
        LIBRARIES fyzzxyzzy_physx_gpu_stages
        DEPENDS fyzzxyzzy_physx_sap_region_producer_shader fyzzxyzzy_physx_sap_region_start_first_shader fyzzxyzzy_physx_sap_region_start_second_shader fyzzxyzzy_physx_sap_region_region_first_shader fyzzxyzzy_physx_sap_region_region_second_shader fyzzxyzzy_physx_sap_region_start_wave_shader fyzzxyzzy_physx_sap_region_region_wave_shader
        ARGS "${FYZZXYZZY_PHYSX_SAP_REGION_PRODUCER_SHADER}" "${FYZZXYZZY_PHYSX_SAP_REGION_start_first_SHADER}" "${FYZZXYZZY_PHYSX_SAP_REGION_start_second_SHADER}" "${FYZZXYZZY_PHYSX_SAP_REGION_region_first_SHADER}" "${FYZZXYZZY_PHYSX_SAP_REGION_region_second_SHADER}" "${FYZZXYZZY_PHYSX_SAP_REGION_start_WAVE_SHADER}" "${FYZZXYZZY_PHYSX_SAP_REGION_region_WAVE_SHADER}")

      # Three PhysX start/active-region kernels: 32x256, 64x512, 64x256.
      foreach(_active_pass IN ITEMS writeout compute_wave compute_portable output)
        if(_active_pass STREQUAL "compute_wave")
          set(_active_source compute)
          set(_active_flag 1)
          set(_active_profile cs_6_6)
        elseif(_active_pass STREQUAL "compute_portable")
          set(_active_source compute)
          set(_active_flag 0)
          set(_active_profile cs_6_0)
        else()
          set(_active_source ${_active_pass})
          set(_active_flag 0)
          set(_active_profile cs_6_0)
        endif()
        set(FYZZXYZZY_PHYSX_SAP_ACTIVE_${_active_pass}_SHADER
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_active_region_${_active_pass}.spv")
        fyzzxyzzy_compile_hlsl("${FYZZXYZZY_PHYSX_SAP_ACTIVE_${_active_pass}_SHADER}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_active_region_${_active_source}_arena.hlsl" ${_active_profile} main
          FLAGS -DFYZZXYZZY_ACTIVE_REGION_WAVE=${_active_flag})
        add_custom_target(fyzzxyzzy_physx_sap_active_${_active_pass}_shader
          DEPENDS "${FYZZXYZZY_PHYSX_SAP_ACTIVE_${_active_pass}_SHADER}")
      endforeach()
      # Original PhysX active region allocations (separate from the
      # single-packed-arena diagnostic shaders above).
      foreach(_native_pass IN ITEMS writeout compute_wave compute_portable output)
        if(_native_pass STREQUAL "compute_wave")
          set(_native_source compute)
          set(_native_flag 1)
          set(_native_profile cs_6_6)
        elseif(_native_pass STREQUAL "compute_portable")
          set(_native_source compute)
          set(_native_flag 0)
          set(_native_profile cs_6_0)
        else()
          set(_native_source ${_native_pass})
          set(_native_flag 0)
          set(_native_profile cs_6_0)
        endif()
        set(FYZZXYZZY_SOURCE_ACTIVE_${_native_pass}_SPV
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_source_active_${_native_pass}.spv")
        fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SOURCE_ACTIVE_${_native_pass}_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_source_active_${_native_source}_native.hlsl" ${_native_profile} main
          FLAGS -DFYZZXYZZY_ACTIVE_REGION_WAVE=${_native_flag})
        add_custom_target(fyzzxyzzy_physx_source_active_${_native_pass}_shader
          DEPENDS "${FYZZXYZZY_SOURCE_ACTIVE_${_native_pass}_SPV}")
      endforeach()
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_physx_sap_active_region_lists
        SOURCES tests/physx_gpu_sap_active_region_lists.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src" "${fyzzxyzzy_physx_SOURCE_DIR}/physx/source/gpubroadphase/include"
        LIBRARIES fyzzxyzzy_physx_gpu_stages fyzzxyzzy_physx_cuda_host_address
        DEPENDS fyzzxyzzy_physx_sap_active_writeout_shader fyzzxyzzy_physx_sap_active_compute_wave_shader fyzzxyzzy_physx_sap_active_compute_portable_shader fyzzxyzzy_physx_sap_active_output_shader fyzzxyzzy_physx_source_active_writeout_shader fyzzxyzzy_physx_source_active_compute_wave_shader fyzzxyzzy_physx_source_active_compute_portable_shader fyzzxyzzy_physx_source_active_output_shader
        ARGS "${FYZZXYZZY_PHYSX_SAP_ACTIVE_writeout_SHADER}" "${FYZZXYZZY_PHYSX_SAP_ACTIVE_compute_wave_SHADER}" "${FYZZXYZZY_PHYSX_SAP_ACTIVE_compute_portable_SHADER}" "${FYZZXYZZY_PHYSX_SAP_ACTIVE_output_SHADER}" "${FYZZXYZZY_SOURCE_ACTIVE_writeout_SPV}" "${FYZZXYZZY_SOURCE_ACTIVE_compute_wave_SPV}" "${FYZZXYZZY_SOURCE_ACTIVE_compute_portable_SPV}" "${FYZZXYZZY_SOURCE_ACTIVE_output_SPV}")

      set(FYZZXYZZY_SAP_OVERLAP_SPV "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_overlap_work.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_SAP_OVERLAP_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_overlap_work_arena.hlsl" cs_6_0 main)
      add_custom_target(fyzzxyzzy_sap_overlap_shader DEPENDS "${FYZZXYZZY_SAP_OVERLAP_SPV}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_sap_overlap_work
        SOURCES tests/physx_gpu_sap_overlap_work.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
        LIBRARIES fyzzxyzzy_physx_gpu_stages
        DEPENDS fyzzxyzzy_sap_overlap_shader
        ARGS "${FYZZXYZZY_SAP_OVERLAP_SPV}")

      # Pinned PhysX compute/output overlap histogram pair. Both kernels
      # require 64-bit subgroup operations (Vulkan 1.2 extended types).
      foreach(_pass IN ITEMS first second)
        set(FYZZXYZZY_OVERLAP_PREFIX_${_pass}_SPV
          "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_overlap_prefix_${_pass}.spv")
        fyzzxyzzy_compile_hlsl("${FYZZXYZZY_OVERLAP_PREFIX_${_pass}_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_overlap_prefix_${_pass}_wave.hlsl" cs_6_6 main
          SPIRV_ENV vulkan1.2)
        add_custom_target(fyzzxyzzy_overlap_prefix_${_pass}_spv
          DEPENDS "${FYZZXYZZY_OVERLAP_PREFIX_${_pass}_SPV}")
      endforeach()
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_sap_overlap_prefix
        SOURCES tests/physx_gpu_sap_overlap_prefix.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
        LIBRARIES fyzzxyzzy_physx_gpu_stages
        DEPENDS fyzzxyzzy_overlap_prefix_first_spv fyzzxyzzy_overlap_prefix_second_spv
        ARGS "${FYZZXYZZY_OVERLAP_PREFIX_first_SPV}" "${FYZZXYZZY_OVERLAP_PREFIX_second_SPV}")
      set_tests_properties(fyzzxyzzy_sap_overlap_prefix PROPERTIES
        SKIP_RETURN_CODE 77)
      # PhysX BP_GENERATE_FOUNDPAIR_NEWBOUNDS, fixed 64x256 native-wave scan.
      set(FYZZXYZZY_NEWBOUNDS_PAIRS_SPV
        "${CMAKE_CURRENT_BINARY_DIR}/kernels/physx_sap_newbounds_pairs.spv")
      fyzzxyzzy_compile_hlsl("${FYZZXYZZY_NEWBOUNDS_PAIRS_SPV}" "${CMAKE_CURRENT_SOURCE_DIR}/src/physx_gpu/kernels/physx_sap_newbounds_pairs_wave_arena.hlsl" cs_6_6 main
        SPIRV_ENV vulkan1.2)
      add_custom_target(fyzzxyzzy_newbounds_pairs_spv
        DEPENDS "${FYZZXYZZY_NEWBOUNDS_PAIRS_SPV}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_sap_newbounds_pairs
        SOURCES tests/physx_gpu_sap_newbounds_pairs.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
        LIBRARIES fyzzxyzzy_physx_gpu_stages
        DEPENDS fyzzxyzzy_newbounds_pairs_spv
        ARGS "${FYZZXYZZY_NEWBOUNDS_PAIRS_SPV}")
      set_tests_properties(fyzzxyzzy_sap_newbounds_pairs PROPERTIES
        SKIP_RETURN_CODE 77)
      # One ordered PhysX new-bounds producer / prefix / report batch.
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_sap_newbounds_sequence
        SOURCES tests/physx_gpu_sap_newbounds_sequence.cpp
        INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/src"
        LIBRARIES fyzzxyzzy_physx_gpu_stages
        DEPENDS fyzzxyzzy_sap_overlap_shader fyzzxyzzy_overlap_prefix_first_spv fyzzxyzzy_overlap_prefix_second_spv fyzzxyzzy_newbounds_pairs_spv
        ARGS "${FYZZXYZZY_SAP_OVERLAP_SPV}" "${FYZZXYZZY_OVERLAP_PREFIX_first_SPV}" "${FYZZXYZZY_OVERLAP_PREFIX_second_SPV}" "${FYZZXYZZY_NEWBOUNDS_PAIRS_SPV}")
      set_tests_properties(fyzzxyzzy_sap_newbounds_sequence PROPERTIES
        SKIP_RETURN_CODE 77)



    endif()

  endif()
  endif() # source-port GPU stages and source-based conformance tests
  if(BUILD_TESTING AND FYZZXYZZY_ENABLE_GPU_PHYSICS_PROTOTYPES)
    find_program(FYZZXYZZY_GLSLANG_VALIDATOR NAMES glslangValidator REQUIRED)
    if(FYZZXYZZY_ENABLE_GPU_PHYSICS_PROTOTYPES)
      set(FYZZXYZZY_FLOOR_SHADER "${CMAKE_CURRENT_BINARY_DIR}/kernels/rigid_floor.comp.spv")
      add_custom_command(
        OUTPUT "${FYZZXYZZY_FLOOR_SHADER}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory
          "${CMAKE_CURRENT_BINARY_DIR}/kernels"
        COMMAND "${FYZZXYZZY_GLSLANG_VALIDATOR}" -V -S comp
          -o "${FYZZXYZZY_FLOOR_SHADER}"
          "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/rigid_floor.comp"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/rigid_floor.comp"
        VERBATIM
      )
      add_custom_target(fyzzxyzzy_floor_shader DEPENDS "${FYZZXYZZY_FLOOR_SHADER}")
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_vulkan_floor_physics
        SOURCES tests/vulkan_floor_physics.cpp
        LIBRARIES FyzzXYZZY::Compute
        DEPENDS fyzzxyzzy_floor_shader
        ARGS "${FYZZXYZZY_FLOOR_SHADER}")
  
      # This oracle comparison needs the transitional reference CPU scene.
      if(FYZZXYZZY_ENABLE_PHYSX_SOURCE)
      fyzzxyzzy_add_gpu_test(fyzzxyzzy_vulkan_world_smoke
        SOURCES tests/vulkan_world_smoke.cpp
        LIBRARIES FyzzXYZZY::VulkanWorld
        DEPENDS fyzzxyzzy_floor_shader
        ARGS "${FYZZXYZZY_FLOOR_SHADER}")
      endif()
    endif()
  endif()
  if(BUILD_TESTING AND NOT FYZZXYZZY_ENABLE_PHYSX_SOURCE)
    fyzzxyzzy_add_gpu_test(fyzzxyzzy_vulkan_memory_smoke
      SOURCES tests/vulkan_memory_smoke.cpp
      LIBRARIES FyzzXYZZY::Compute)
  endif()
endif()
