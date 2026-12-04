# Optional Torch bridge: a separate project, never part of the Driver-only
# ddo_vmm library build. The module is specific to one PyTorch build (version,
# git revision, CUDA variant) and one CPython ABI; the installer loads it only
# on an exact identity match recorded next to the module.
cmake_minimum_required(VERSION 3.25)
project(ddo_vmm_torch_bridge LANGUAGES CXX)

add_executable(checked_allocation_cpu checked_allocation_cpu.cpp)
target_compile_features(checked_allocation_cpu PRIVATE cxx_std_20)
target_compile_options(checked_allocation_cpu PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/UNDEBUG /utf-8>
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-UNDEBUG>)

option(DDO_VMM_BUILD_TORCH_BRIDGE "Build the Torch-linked checked allocator module" OFF)
if(DDO_VMM_BUILD_TORCH_BRIDGE)
    if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR NOT ((MSVC AND WIN32) OR
            (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")))
        message(FATAL_ERROR "The Torch bridge build is reviewed for MSVC Windows x64 and GCC Linux x86-64 only")
    endif()
    foreach(root TORCH_ROOT CUDA_ROOT)
        if(NOT IS_DIRECTORY "${${root}}")
            message(FATAL_ERROR "Explicit ${root} directory is required")
        endif()
    endforeach()
    add_library(ddo_vmm_torch_bridge MODULE ddo_vmm_torch_bridge.cpp)
    target_compile_features(ddo_vmm_torch_bridge PRIVATE cxx_std_20)
    target_include_directories(ddo_vmm_torch_bridge PRIVATE
        "${TORCH_ROOT}/include" "${TORCH_ROOT}/include/torch/csrc/api/include" "${CUDA_ROOT}/include")
    if(WIN32)
        if(NOT IS_DIRECTORY "${PYTHON_ROOT}" OR NOT PYTHON_LIBRARY)
            message(FATAL_ERROR "Explicit PYTHON_ROOT and PYTHON_LIBRARY (for example python312.lib) are required")
        endif()
        target_compile_options(ddo_vmm_torch_bridge PRIVATE /EHsc /utf-8)
        set_property(TARGET ddo_vmm_torch_bridge PROPERTY MSVC_RUNTIME_LIBRARY MultiThreadedDLL)
        target_include_directories(ddo_vmm_torch_bridge PRIVATE "${PYTHON_ROOT}/include")
        target_link_libraries(ddo_vmm_torch_bridge PRIVATE
            "${PYTHON_LIBRARY}"
            "${TORCH_ROOT}/lib/c10.lib" "${TORCH_ROOT}/lib/c10_cuda.lib"
            "${TORCH_ROOT}/lib/torch_cpu.lib" "${TORCH_ROOT}/lib/torch_cuda.lib"
            "${TORCH_ROOT}/lib/torch_python.lib")
        # BRIDGE_SUFFIX (the interpreter EXT_SUFFIX, for example .cp312-win_amd64.pyd) names the
        # module the identity records; plain .pyd remains the default.
        if(NOT BRIDGE_SUFFIX)
            set(BRIDGE_SUFFIX ".pyd")
        endif()
        set_target_properties(ddo_vmm_torch_bridge PROPERTIES PREFIX "" SUFFIX "${BRIDGE_SUFFIX}")
    else()
        # The module is loaded into a process that already imported this Torch
        # build, so its libraries resolve by SONAME without RPATH. The C++ ABI
        # flag must match torch.compiled_with_cxx11_abi(); the CPython symbols
        # come from the interpreter, never from a linked libpython.
        if(NOT IS_DIRECTORY "${PYTHON_INCLUDE_DIR}" OR NOT BRIDGE_SUFFIX OR NOT DEFINED TORCH_CXX11_ABI)
            message(FATAL_ERROR "Explicit PYTHON_INCLUDE_DIR, BRIDGE_SUFFIX (the interpreter EXT_SUFFIX) "
                                "and TORCH_CXX11_ABI (0 or 1) are required")
        endif()
        if(NOT TORCH_CXX11_ABI MATCHES "^[01]$")
            message(FATAL_ERROR "TORCH_CXX11_ABI must be 0 or 1")
        endif()
        target_include_directories(ddo_vmm_torch_bridge PRIVATE "${PYTHON_INCLUDE_DIR}")
        target_compile_definitions(ddo_vmm_torch_bridge PRIVATE _GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI})
        target_compile_options(ddo_vmm_torch_bridge PRIVATE -fvisibility=hidden)
        target_link_libraries(ddo_vmm_torch_bridge PRIVATE
            "${TORCH_ROOT}/lib/libc10.so" "${TORCH_ROOT}/lib/libc10_cuda.so"
            "${TORCH_ROOT}/lib/libtorch_cpu.so" "${TORCH_ROOT}/lib/libtorch_cuda.so"
            "${TORCH_ROOT}/lib/libtorch_python.so")
        set_target_properties(ddo_vmm_torch_bridge PROPERTIES PREFIX "" SUFFIX "${BRIDGE_SUFFIX}"
                              SKIP_BUILD_RPATH ON INSTALL_RPATH "")
    endif()
endif()
