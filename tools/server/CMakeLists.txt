include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

set(TARGET server-context)

add_library(${TARGET} STATIC
    server-chat.cpp
    server-chat.h
    server-task.cpp
    server-task.h
    server-queue.cpp
    server-queue.h
    server-common.cpp
    server-common.h
    server-decision.cpp
    server-decision.h
    server-context.cpp
    server-context.h
    server-realtime.cpp
    server-realtime.h
    server-stream.cpp
    server-stream.h
    server-tools.cpp
    server-tools.h
    server-mcp.cpp
    server-mcp.h
    server-storage.cpp
    server-storage.h
    server-schema.cpp
    server-schema.h
    server-slot-sched.cpp
    server-slot-sched.h
)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

if (CMAKE_SYSTEM_NAME STREQUAL "Haiku")
    target_link_libraries(${TARGET} PUBLIC network)
endif()

target_include_directories(${TARGET} PRIVATE ../mtmd ${PROJECT_SOURCE_DIR}/include ${VEDIC_LLAMA_DIR}/src ${VEDIC_LLAMA_DIR})
target_link_libraries(${TARGET} PUBLIC llama-common mtmd vedic-audio cpp-httplib Threads::Threads)
target_link_libraries(${TARGET} PRIVATE vendor::hash)

set(TARGET vedic-kokoro-server-impl)

add_library(${TARGET}
    server.cpp
    server-connect.cpp
    server-connect.h
    server-http.cpp
    server-http.h
    server-models.cpp
    server-models.h
    server-models-sched.cpp
    server-models-sched.h
    server-service.cpp
    server-service.h
)
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ../mtmd ${PROJECT_SOURCE_DIR}/include ${VEDIC_LLAMA_DIR}/src ${VEDIC_LLAMA_DIR})
target_link_libraries(${TARGET} PUBLIC server-context llama-ui cpp-httplib Threads::Threads)

add_dependencies(${TARGET} llama-ui-assets)

add_executable(vedic-kokoro-server main.cpp)
target_include_directories(vedic-kokoro-server PRIVATE ${PROJECT_SOURCE_DIR}/include ../mtmd)
target_link_libraries(vedic-kokoro-server PRIVATE vedic-kokoro-server-impl vedic-audio)
target_compile_features(vedic-kokoro-server PRIVATE cxx_std_17)
