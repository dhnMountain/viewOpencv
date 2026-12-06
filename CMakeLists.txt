cmake_minimum_required(VERSION 3.16)
project(vision_node LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ------------------------------------------------------------
# 依赖路径解析优先级：命令行 -D > 环境变量 > 配置文件 > 本机默认路径
#   配置文件由 setup.bat 启动的配置窗口写入 data/build-env.json。
#   换机器时不改源码：运行 setup.bat 在 UI 里设置，或设环境变量。
#     OpenCV_DIR  = OpenCV 的 build 目录（含 OpenCVConfig.cmake）
#     BOOST_ROOT  = Boost 根目录（含 boost/beast.hpp）
# ------------------------------------------------------------
set(_env_cfg "${CMAKE_CURRENT_SOURCE_DIR}/data/build-env.json")
if(EXISTS "${_env_cfg}")
  file(READ "${_env_cfg}" _env_cfg_text)
  # 简单 JSON（配置窗口写出，格式固定），用正则取值，兼容 CMake 3.16
  string(REGEX MATCH "\"opencvDir\"[ \t]*:[ \t]*\"([^\"]+)\"" _m "${_env_cfg_text}")
  set(_cfg_opencv "${CMAKE_MATCH_1}")
  string(REGEX MATCH "\"boostRoot\"[ \t]*:[ \t]*\"([^\"]+)\"" _m "${_env_cfg_text}")
  set(_cfg_boost "${CMAKE_MATCH_1}")
endif()

if(NOT DEFINED OpenCV_DIR OR OpenCV_DIR STREQUAL "")
  if(DEFINED ENV{OpenCV_DIR} AND NOT "$ENV{OpenCV_DIR}" STREQUAL "")
    set(OpenCV_DIR "$ENV{OpenCV_DIR}")
  elseif(DEFINED ENV{OPENCV_DIR} AND NOT "$ENV{OPENCV_DIR}" STREQUAL "")
    set(OpenCV_DIR "$ENV{OPENCV_DIR}")
  elseif(_cfg_opencv)
    set(OpenCV_DIR "${_cfg_opencv}")
  elseif(EXISTS "D:/opencv/build/OpenCVConfig.cmake")
    set(OpenCV_DIR "D:/opencv/build")
  endif()
endif()

if(NOT EXISTS "${OpenCV_DIR}/OpenCVConfig.cmake")
  message(FATAL_ERROR
    "OpenCV not found at OpenCV_DIR='${OpenCV_DIR}'. "
    "Run setup.bat to configure, set env OpenCV_DIR (e.g. C:/opencv/build), "
    "or pass -DOpenCV_DIR=<path> to cmake.")
endif()
find_package(OpenCV REQUIRED)

if(NOT DEFINED BOOST_ROOT OR BOOST_ROOT STREQUAL "")
  if(DEFINED ENV{BOOST_ROOT} AND NOT "$ENV{BOOST_ROOT}" STREQUAL "")
    set(BOOST_ROOT "$ENV{BOOST_ROOT}" CACHE PATH "Boost root (contains boost/beast.hpp)")
  elseif(_cfg_boost)
    set(BOOST_ROOT "${_cfg_boost}" CACHE PATH "Boost root (contains boost/beast.hpp)")
  elseif(EXISTS "E:/libs/boost_1_70_0/boost/beast.hpp")
    set(BOOST_ROOT "E:/libs/boost_1_70_0" CACHE PATH "Boost root (contains boost/beast.hpp)")
  else()
    set(BOOST_ROOT "" CACHE PATH "Boost root (contains boost/beast.hpp)")
  endif()
endif()
if(NOT EXISTS "${BOOST_ROOT}/boost/beast.hpp")
  message(FATAL_ERROR
    "Boost.Beast not found at BOOST_ROOT='${BOOST_ROOT}'. "
    "Run setup.bat to configure, set env BOOST_ROOT, or pass -DBOOST_ROOT=<path> to cmake.")
endif()

message(STATUS "OpenCV ${OpenCV_VERSION} @ ${OpenCV_DIR}")
message(STATUS "Boost.Beast @ ${BOOST_ROOT}")

add_executable(vision_node
  backend/src/main.cpp
  backend/src/session.cpp
  backend/src/http_server.cpp
)

# 运行时 DLL：从 OpenCV_DIR 推导 bin 目录，把 Release DLL 拷到 exe 同目录。
# Windows 加载器优先从 exe 所在目录找 DLL，这样换机器不需要改系统 PATH。
if(WIN32)
  file(GLOB _ocv_release_dlls
    "${OpenCV_DIR}/../bin/opencv_*.dll"
    "${OpenCV_DIR}/bin/opencv_*.dll"
    "${OpenCV_DIR}/x64/*/bin/opencv_*.dll"
    "${OpenCV_DIR}/../x64/*/bin/opencv_*.dll"
  )
  foreach(_dll IN LISTS _ocv_release_dlls)
    # 跳过调试版（以 d.dll 结尾，如 opencv_world500d.dll）
    if(NOT _dll MATCHES "d\\.dll$")
      add_custom_command(TARGET vision_node POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:vision_node>"
        COMMENT "Copying OpenCV DLL: ${_dll}"
      )
    endif()
  endforeach()
endif()

target_include_directories(vision_node PRIVATE
  backend/src
  third_party
  ${OpenCV_INCLUDE_DIRS}
  ${BOOST_ROOT}
)

target_compile_definitions(vision_node PRIVATE
  BOOST_ERROR_CODE_HEADER_ONLY
  BOOST_ALL_NO_LIB
  NOMINMAX
  WIN32_LEAN_AND_MEAN
  _WIN32_WINNT=0x0601
)

if(MSVC)
  target_compile_options(vision_node PRIVATE /utf-8 /W3 /wd4996)
endif()

target_link_libraries(vision_node PRIVATE ${OpenCV_LIBS} ws2_32 mswsock)

set_target_properties(vision_node PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  RUNTIME_OUTPUT_DIRECTORY_DEBUG ${CMAKE_BINARY_DIR}/bin
  RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/bin
)

# 测试视频生成器（开发辅助，可单独构建）
add_executable(make_test_video tools/make_test_video.cpp)
target_include_directories(make_test_video PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(make_test_video PRIVATE ${OpenCV_LIBS})
set_target_properties(make_test_video PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  RUNTIME_OUTPUT_DIRECTORY_DEBUG ${CMAKE_BINARY_DIR}/bin
  RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/bin
)

# OCR 示例生成器（开发辅助）
add_executable(gen_ocr_sample tools/gen_ocr_sample.cpp)
target_include_directories(gen_ocr_sample PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(gen_ocr_sample PRIVATE ${OpenCV_LIBS})
if(MSVC)
  target_compile_options(gen_ocr_sample PRIVATE /utf-8 /W3 /wd4996)
endif()
set_target_properties(gen_ocr_sample PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  RUNTIME_OUTPUT_DIRECTORY_DEBUG ${CMAKE_BINARY_DIR}/bin
  RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/bin
)

# 图片序列合成视频（开发辅助）
add_executable(frames_to_video tools/frames_to_video.cpp)
target_include_directories(frames_to_video PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(frames_to_video PRIVATE ${OpenCV_LIBS})
if(MSVC)
  target_compile_options(frames_to_video PRIVATE /utf-8 /W3 /wd4996)
endif()
set_target_properties(frames_to_video PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  RUNTIME_OUTPUT_DIRECTORY_DEBUG ${CMAKE_BINARY_DIR}/bin
  RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/bin
)

# 轮廓匹配算法开发辅助测试（不属于运行时依赖）
add_executable(test_contour_match tools/test_contour_match.cpp)
target_include_directories(test_contour_match PRIVATE
  backend/src
  third_party
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(test_contour_match PRIVATE ${OpenCV_LIBS})
if(MSVC)
  target_compile_options(test_contour_match PRIVATE /utf-8 /W3 /wd4996)
endif()
set_target_properties(test_contour_match PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  RUNTIME_OUTPUT_DIRECTORY_DEBUG ${CMAKE_BINARY_DIR}/bin
  RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/bin
)

# 测量算子开发辅助测试（宽度/节距/线序/平行线/多卡尺阵列等单图算子）
add_executable(test_measure tools/test_measure.cpp)
target_include_directories(test_measure PRIVATE
  backend/src
  third_party
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(test_measure PRIVATE ${OpenCV_LIBS})
if(MSVC)
  target_compile_options(test_measure PRIVATE /utf-8 /W3 /wd4996)
endif()
set_target_properties(test_measure PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  RUNTIME_OUTPUT_DIRECTORY_DEBUG ${CMAKE_BINARY_DIR}/bin
  RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}/bin
)
