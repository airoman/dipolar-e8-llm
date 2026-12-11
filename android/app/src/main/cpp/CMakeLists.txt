cmake_minimum_required(VERSION 3.22.1)
project("dipolar_e8_android")

add_library(dipolar_e8_android SHARED
    dipolar_jni.cpp
)

target_include_directories(dipolar_e8_android PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../../engine
)

find_library(log-lib log)
find_library(android-lib android)
find_library(vulkan-lib vulkan)

target_link_libraries(dipolar_e8_android
    ${vulkan-lib}
    ${android-lib}
    ${log-lib}
)
