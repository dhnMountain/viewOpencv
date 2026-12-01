cmake_minimum_required(VERSION 3.16)
project(vision_node LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT OpenCV_DIR)
  set(OpenCV_DIR "D:/opencv/build")
endif()
find_package(OpenCV REQUIRED)

set(BOOST_ROOT "E:/libs/boost_1_70_0" CACHE PATH "Boost with Beast")
if(NOT EXISTS "${BOOST_ROOT}/boost/beast.hpp")
  message(FATAL_ERROR "Boost.Beast not found at ${BOOST_ROOT}, set BOOST_ROOT")
endif()

add_executable(vision_node
  backend/src/main.cpp
  backend/src/session.cpp
  backend/src/http_server.cpp
)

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
