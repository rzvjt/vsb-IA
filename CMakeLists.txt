cmake_minimum_required(VERSION 3.16)
project(IA LANGUAGES CXX)

# C++20 for designated initializers.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# The per-pixel loops (MOG on a whole video in particular) are slow without optimizations.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui videoio)

# Shared code used by several programs.
add_library(ia_utils STATIC
  utils/image_io.cpp
  utils/display.cpp
  utils/segmentation.cpp
  utils/moments.cpp
  utils/plot.cpp
)
target_include_directories(ia_utils PUBLIC utils ${OpenCV_INCLUDE_DIRS})
target_link_libraries(ia_utils PUBLIC ${OpenCV_LIBS})
# Absolute path, so the programs work from any working directory.
target_compile_definitions(ia_utils PRIVATE
  IA_IMAGES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/images"
  IA_RESULTS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/results"
)

# One executable per file in src/, in the order of the exercises.
set(IA_PROGRAMS
  thresholding
  indexing
  moments
  etalons
  kmeans
  neural_network
  hog
  mog
)

foreach(program IN LISTS IA_PROGRAMS)
  add_executable(${program} src/${program}.cpp)
  target_link_libraries(${program} PRIVATE ia_utils)
  # Names the results/<program>/ folder that show() saves into.
  target_compile_definitions(${program} PRIVATE IA_PROGRAM="${program}")
endforeach()
