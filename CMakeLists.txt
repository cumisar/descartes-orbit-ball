cmake_minimum_required(VERSION 3.30)
project(descartes_orbit_ball LANGUAGES CXX)
option(DESCARTES_ENABLE_CUDA "Build the CUDA library (nvcc, sm_35) and the programs on it" OFF)
option(DESCARTES_ENABLE_MPI "Build the distributed programs over MPI and their tests" OFF)
include(CTest)

# The plain types of the CUDA library's C interface and its kernel iteration (C++17).
add_library(descartes_device_interface INTERFACE)
target_sources(descartes_device_interface INTERFACE FILE_SET HEADERS BASE_DIRS device/include FILES
    device/include/descartes_device/device.h
    device/include/descartes_device/kernel.hpp
)
add_library(Descartes::DeviceInterface ALIAS descartes_device_interface)

# The algorithm: sections M1-M8 of mathematical_description, A3 of parallel_analysis and the
# inputs and checks of test_generation.
add_library(descartes_orbit_ball INTERFACE)
target_sources(descartes_orbit_ball INTERFACE FILE_SET HEADERS BASE_DIRS include FILES
    include/descartes_orbit_ball/big_integer.hpp
    include/descartes_orbit_ball/macos_compat.hpp
    include/descartes_orbit_ball/blocks.hpp
    include/descartes_orbit_ball/cuda_device.hpp
    include/descartes_orbit_ball/descent.hpp
    include/descartes_orbit_ball/detail/process_layout.hpp
    include/descartes_orbit_ball/device_interface.hpp
    include/descartes_orbit_ball/distributed.hpp
    include/descartes_orbit_ball/distributed_gather.hpp
    include/descartes_orbit_ball/exact_quadruple.hpp
    include/descartes_orbit_ball/fixed_integer.hpp
    include/descartes_orbit_ball/generation.hpp
    include/descartes_orbit_ball/heterogeneous.hpp
    include/descartes_orbit_ball/input_check.hpp
    include/descartes_orbit_ball/input_file.hpp
    include/descartes_orbit_ball/layout.hpp
    include/descartes_orbit_ball/phases.hpp
    include/descartes_orbit_ball/process_group.hpp
    include/descartes_orbit_ball/properties.hpp
    include/descartes_orbit_ball/quadruple.hpp
    include/descartes_orbit_ball/records.hpp
    include/descartes_orbit_ball/reference_device.hpp
    include/descartes_orbit_ball/result_file.hpp
    include/descartes_orbit_ball/sequential.hpp
    include/descartes_orbit_ball/structure.hpp
    include/descartes_orbit_ball/verification.hpp
    include/descartes_orbit_ball/width.hpp
)
target_compile_features(descartes_orbit_ball INTERFACE cxx_std_26)
target_link_libraries(descartes_orbit_ball INTERFACE Descartes::DeviceInterface)
add_library(Descartes::OrbitBall ALIAS descartes_orbit_ball)

if(DESCARTES_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    # nvcc compiles the constexpr kernel iteration for the device (--expt-relaxed-constexpr).
    add_library(descartes_cuda_library SHARED)
    target_sources(descartes_cuda_library PRIVATE
        device/src/calibration.cu
        device/src/context.cu
        device/src/context.hpp
        device/src/layers.cu
    )
    target_link_libraries(descartes_cuda_library PUBLIC Descartes::DeviceInterface PRIVATE CUDA::cudart CUDA::nvml)
    target_compile_features(descartes_cuda_library PRIVATE cuda_std_17)
    # CUDA 11 supports the K40s target; suppress only its deprecation notice.
    target_compile_options(descartes_cuda_library PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
        $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Wno-deprecated-gpu-targets>)
    set_target_properties(descartes_cuda_library PROPERTIES
        CUDA_ARCHITECTURES 35 CUDA_RUNTIME_LIBRARY Shared CUDA_EXTENSIONS OFF CUDA_STANDARD_REQUIRED ON)
    add_library(Descartes::Cuda ALIAS descartes_cuda_library)
endif()

if(DESCARTES_ENABLE_MPI)
    find_package(MPI 3 REQUIRED COMPONENTS CXX)
    add_library(descartes_orbit_ball_mpi INTERFACE)
    target_sources(descartes_orbit_ball_mpi INTERFACE FILE_SET HEADERS BASE_DIRS include FILES
        include/descartes_orbit_ball/mpi.hpp)
    target_link_libraries(descartes_orbit_ball_mpi INTERFACE Descartes::OrbitBall MPI::MPI_CXX)
    add_library(Descartes::Mpi ALIAS descartes_orbit_ball_mpi)
endif()

# The command-line programs (apps/): the options, the files, the measurement tables and the usage
# sampler's thread they share.
find_package(Threads REQUIRED)
add_library(descartes_apps INTERFACE)
target_sources(descartes_apps INTERFACE FILE_SET HEADERS BASE_DIRS apps FILES
    apps/analysis/calibration.hpp
    apps/analysis/case.hpp
    apps/analysis/output.hpp
    apps/analysis/tables.hpp
    apps/analysis/time_model.hpp
    apps/benchmark/collection.hpp
    apps/benchmark/plan.hpp
    apps/benchmark/sizing.hpp
    apps/builders/common.hpp
    apps/builders/distributed.hpp
    apps/builders/single_node.hpp
    apps/measurement/network.hpp
    apps/measurement/sampler.hpp
    apps/measurement/tables.hpp
    apps/command_line.hpp
    apps/csv.hpp
    apps/input.hpp
    apps/json.hpp
    apps/result_options.hpp
)
target_link_libraries(descartes_apps INTERFACE Descartes::OrbitBall)
add_library(Descartes::Apps ALIAS descartes_apps)

add_executable(descartes_calibrate apps/calibrate.cpp)
target_link_libraries(descartes_calibrate PRIVATE Descartes::Apps)
target_compile_options(descartes_calibrate PRIVATE
    $<$<CXX_COMPILER_ID:GNU>:-fno-tree-vectorize -fno-tree-slp-vectorize>
    $<$<CXX_COMPILER_ID:Clang>:-fno-vectorize -fno-slp-vectorize>)
set_target_properties(descartes_calibrate PROPERTIES CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES OFF)
if(DESCARTES_ENABLE_CUDA)
    target_link_libraries(descartes_calibrate PRIVATE Descartes::Cuda)
    target_compile_definitions(descartes_calibrate PRIVATE DESCARTES_CALIBRATE_CUDA)
endif()
if(DESCARTES_ENABLE_MPI)
    target_link_libraries(descartes_calibrate PRIVATE Descartes::Mpi)
    target_compile_definitions(descartes_calibrate PRIVATE DESCARTES_CALIBRATE_MPI)
endif()
set(cpu_calibrator descartes_calibrate)
if(DESCARTES_ENABLE_CUDA)
    # CPU calibration must run even where no NVIDIA driver/NVML loader library is installed.
    add_executable(descartes_calibrate_cpu apps/calibrate.cpp)
    target_link_libraries(descartes_calibrate_cpu PRIVATE Descartes::Apps)
    target_compile_options(descartes_calibrate_cpu PRIVATE
        $<$<CXX_COMPILER_ID:GNU>:-fno-tree-vectorize -fno-tree-slp-vectorize>
        $<$<CXX_COMPILER_ID:Clang>:-fno-vectorize -fno-slp-vectorize>)
    set_target_properties(descartes_calibrate_cpu PROPERTIES CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES OFF)
    if(DESCARTES_ENABLE_MPI)
        target_link_libraries(descartes_calibrate_cpu PRIVATE Descartes::Mpi)
        target_compile_definitions(descartes_calibrate_cpu PRIVATE DESCARTES_CALIBRATE_MPI)
    endif()
    set(cpu_calibrator descartes_calibrate_cpu)
endif()

add_executable(descartes_generate)
target_sources(descartes_generate PRIVATE apps/generate.cpp)
target_link_libraries(descartes_generate PRIVATE Descartes::Apps)
set_target_properties(descartes_generate PROPERTIES CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES OFF)

# Runs a plan's configurations block by block.
add_executable(descartes_benchmark)
target_sources(descartes_benchmark PRIVATE
    apps/benchmark.cpp
    apps/benchmark/collection.cpp
    apps/benchmark/sizing.cpp
)
target_link_libraries(descartes_benchmark PRIVATE Descartes::Apps)
set_target_properties(descartes_benchmark PROPERTIES CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES OFF)

# The exact tables of the plots, with no run (structure.hpp).
add_executable(descartes_tables)
target_sources(descartes_tables PRIVATE
    apps/tables.cpp
    apps/analysis/case.cpp
    apps/analysis/exact.cpp
    apps/analysis/export.cpp
    apps/analysis/graph.cpp
    apps/analysis/prediction.cpp
)
target_link_libraries(descartes_tables PRIVATE Descartes::Apps)
set_target_properties(descartes_tables PROPERTIES CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES OFF)

add_executable(descartes_verify)
target_sources(descartes_verify PRIVATE apps/verify.cpp)
target_link_libraries(descartes_verify PRIVATE Descartes::Apps)
set_target_properties(descartes_verify PROPERTIES CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES OFF)

# Not vectorized (decision D3): the measured baseline is the strictly sequential program.
add_executable(descartes_sequential)
target_sources(descartes_sequential PRIVATE apps/sequential.cpp)
target_link_libraries(descartes_sequential PRIVATE Descartes::Apps Threads::Threads)
target_compile_options(descartes_sequential PRIVATE
    $<$<CXX_COMPILER_ID:GNU>:-fno-tree-vectorize -fno-tree-slp-vectorize>
    $<$<CXX_COMPILER_ID:Clang>:-fno-vectorize -fno-slp-vectorize>)
set_target_properties(descartes_sequential PROPERTIES CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES OFF INTERPROCEDURAL_OPTIMIZATION OFF)

if(DESCARTES_ENABLE_CUDA)
    add_executable(descartes_cuda)
    target_sources(descartes_cuda PRIVATE apps/cuda.cpp)
    target_link_libraries(descartes_cuda PRIVATE Descartes::Apps Descartes::Cuda Threads::Threads)
    set_target_properties(descartes_cuda PROPERTIES CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES OFF)
endif()

if(DESCARTES_ENABLE_MPI)
    target_sources(descartes_apps INTERFACE FILE_SET HEADERS FILES apps/measurement/distributed_trace.hpp)
    # The distributed program on the host reference device, to test it without a GPU.
    add_executable(descartes_reference_mpi)
    target_sources(descartes_reference_mpi PRIVATE apps/reference_mpi.cpp)
    target_link_libraries(descartes_reference_mpi PRIVATE Descartes::Apps Descartes::Mpi Threads::Threads)
    set_target_properties(descartes_reference_mpi PROPERTIES CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES OFF)
endif()

if(DESCARTES_ENABLE_CUDA AND DESCARTES_ENABLE_MPI)
    add_executable(descartes_cuda_mpi)
    target_sources(descartes_cuda_mpi PRIVATE apps/cuda_mpi.cpp)
    target_link_libraries(descartes_cuda_mpi PRIVATE Descartes::Apps Descartes::Mpi Descartes::Cuda Threads::Threads)
    set_target_properties(descartes_cuda_mpi PROPERTIES CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES OFF)
endif()

if(BUILD_TESTING)
    add_library(descartes_test_harness STATIC)
    target_sources(descartes_test_harness PRIVATE tests/harness/harness.cpp
        PUBLIC FILE_SET HEADERS BASE_DIRS tests/harness FILES tests/harness/harness.hpp)
    target_compile_features(descartes_test_harness PUBLIC cxx_std_26)
    set_target_properties(descartes_test_harness PROPERTIES CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES OFF)
    add_library(Descartes::TestHarness ALIAS descartes_test_harness)

    add_library(descartes_test_support INTERFACE)
    target_sources(descartes_test_support INTERFACE FILE_SET HEADERS BASE_DIRS tests FILES
        tests/inputs.hpp tests/oracle.hpp tests/sequential_results.hpp)
    target_link_libraries(descartes_test_support INTERFACE Descartes::OrbitBall Descartes::TestHarness)
    add_library(Descartes::TestSupport ALIAS descartes_test_support)

    add_executable(descartes_core_tests)
    target_sources(descartes_core_tests PRIVATE
        tests/harness/main.cpp
        tests/arithmetic_tests.cpp
        tests/structure_tests.cpp
        tests/sequential_tests.cpp
        tests/generation_tests.cpp
        tests/device_tests.cpp
        tests/distributed_tests.cpp
        tests/files_tests.cpp
        tests/benchmark_tests.cpp
        tests/tables_tests.cpp tests/model_tests.cpp)
    target_link_libraries(descartes_core_tests PRIVATE Descartes::TestSupport Descartes::Apps Threads::Threads)
    set_target_properties(descartes_core_tests PROPERTIES CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES OFF)
    add_test(NAME descartes_orbit_ball.core COMMAND descartes_core_tests)

    add_test(NAME descartes_orbit_ball.pipeline COMMAND ${CMAKE_COMMAND}
        -DGENERATE=$<TARGET_FILE:descartes_generate> -DSEQUENTIAL=$<TARGET_FILE:descartes_sequential>
        -DVERIFY=$<TARGET_FILE:descartes_verify> -DBENCHMARK=$<TARGET_FILE:descartes_benchmark> -DTABLES=$<TARGET_FILE:descartes_tables>
        -DWORK=${CMAKE_CURRENT_BINARY_DIR}/pipeline -DCALIBRATE=$<TARGET_FILE:${cpu_calibrator}>
        "-DMPIEXEC=$<$<BOOL:${DESCARTES_ENABLE_MPI}>:${MPIEXEC_EXECUTABLE}>"
        "-DMPIEXEC_NUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}"
        "-DMPIEXEC_PREFLAGS=${MPIEXEC_PREFLAGS}"
        "-DMPIEXEC_POSTFLAGS=${MPIEXEC_POSTFLAGS}"
        "-DDISTRIBUTED=$<$<BOOL:${DESCARTES_ENABLE_MPI}>:$<TARGET_FILE:descartes_reference_mpi>>"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/pipeline.cmake)
    set_tests_properties(descartes_orbit_ball.pipeline PROPERTIES PROCESSORS 3)

    if(DESCARTES_ENABLE_CUDA)
        add_executable(descartes_cuda_tests)
        target_sources(descartes_cuda_tests PRIVATE tests/harness/main.cpp tests/cuda_tests.cpp)
        target_link_libraries(descartes_cuda_tests PRIVATE Descartes::TestSupport Descartes::Cuda)
        set_target_properties(descartes_cuda_tests PROPERTIES CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES OFF)
        add_test(NAME descartes_orbit_ball.cuda COMMAND descartes_cuda_tests)
        set_tests_properties(descartes_orbit_ball.cuda PROPERTIES LABELS gpu RUN_SERIAL TRUE)
    endif()

    if(DESCARTES_ENABLE_MPI)
        add_executable(descartes_mpi_tests)
        target_sources(descartes_mpi_tests PRIVATE tests/mpi_tests.cpp)
        target_link_libraries(descartes_mpi_tests PRIVATE Descartes::TestSupport Descartes::Apps Descartes::Mpi)
        set_target_properties(descartes_mpi_tests PROPERTIES CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES OFF)
        foreach(processes IN ITEMS 1 2 3)
            add_test(NAME descartes_orbit_ball.mpi_${processes}
                COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${processes} ${MPIEXEC_PREFLAGS}
                    $<TARGET_FILE:descartes_mpi_tests> ${MPIEXEC_POSTFLAGS})
            set_tests_properties(descartes_orbit_ball.mpi_${processes} PROPERTIES PROCESSORS ${processes})
        endforeach()
    endif()
endif()
