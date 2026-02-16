cmake_minimum_required(VERSION 3.16)

# Project name and version
project(MHD-LBM VERSION 1.0)

# Specify the C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")

# Find and link Kokkos
find_package(Kokkos REQUIRED)

# Add the executable by specifying the main source file
add_executable(OT_CM src/OT_Vortex/Q9_CM.cpp)
add_executable(OT_RM src/OT_Vortex/Q9_RM.cpp)
add_executable(OT_RR src/OT_Vortex/Q9_RR.cpp)
add_executable(OT_BGK src/OT_Vortex/Q9_BGK.cpp)


# Add the include directory for headers
target_include_directories(OT_CM PRIVATE include)
target_include_directories(OT_RM PRIVATE include)
target_include_directories(OT_RR PRIVATE include)
target_include_directories(OT_BGK PRIVATE include)


# Link Kokkos and stdc++fs to the target
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS "9.0.0")
    # For GCC < 9, link against stdc++fs
    target_link_libraries(OT_CM Kokkos::kokkos stdc++fs)
    target_link_libraries(OT_RM Kokkos::kokkos stdc++fs)
    target_link_libraries(OT_RR Kokkos::kokkos stdc++fs)
    target_link_libraries(OT_BGK Kokkos::kokkos stdc++fs)
else()
    # For GCC 9 and later, stdc++fs is not needed
    target_link_libraries(OT_CM Kokkos::kokkos)
    target_link_libraries(OT_RM Kokkos::kokkos)
    target_link_libraries(OT_RR Kokkos::kokkos)
    target_link_libraries(OT_BGK Kokkos::kokkos)
endif()
