cmake_minimum_required(VERSION 3.20)
project(SmokeSimulation LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_library(glad STATIC third_party/glad/src/gl.c)
target_include_directories(glad PUBLIC third_party/glad/include)
find_package(glfw3 REQUIRED)
add_executable(SmokeSimulation src/main.cpp)
set(IMGUI_DIR ${CMAKE_SOURCE_DIR}/third_party/imgui)

target_sources(SmokeSimulation PRIVATE
    ${IMGUI_DIR}/imgui.cpp
    ${IMGUI_DIR}/imgui_draw.cpp
    ${IMGUI_DIR}/imgui_tables.cpp
    ${IMGUI_DIR}/imgui_widgets.cpp
    ${IMGUI_DIR}/backends/imgui_impl_glfw.cpp
    ${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp
)

target_include_directories(SmokeSimulation PRIVATE
    ${IMGUI_DIR}
    ${IMGUI_DIR}/backends
)
target_include_directories(SmokeSimulation PRIVATE include/)
target_link_libraries(SmokeSimulation PRIVATE glfw glad)