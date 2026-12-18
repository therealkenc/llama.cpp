set(TARGET llama-responses)

find_package(SQLite3 REQUIRED)

set(CODEX_PROMPT_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/prompts/codex-base-instructions.md")
set(CODEX_PROMPT_HEADER "${CMAKE_CURRENT_BINARY_DIR}/codex-models-prompt.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CODEX_PROMPT_SOURCE}")
file(READ "${CODEX_PROMPT_SOURCE}" CODEX_PROMPT_TEXT)
string(FIND "${CODEX_PROMPT_TEXT}" ")codex_prompt\"" CODEX_PROMPT_DELIMITER_OFFSET)
if (NOT CODEX_PROMPT_DELIMITER_OFFSET EQUAL -1)
    message(FATAL_ERROR "Codex prompt contains the generated C++ raw-string delimiter")
endif()
configure_file(codex-models-prompt.h.in "${CODEX_PROMPT_HEADER}" @ONLY)

# A static foundation intended to be linked into llama-server. There is no
# second HTTP stack or process boundary here; protocol routing can be added by
# the owning executable with ordinary C++ dependency injection.
add_library(${TARGET} STATIC
    ${CODEX_PROMPT_HEADER}
    codex-models.cpp
    codex-models.h
    generation.cpp
    generation.h
    hosted-tools.cpp
    hosted-tools.h
    input-lowering.cpp
    input-lowering.h
    protocol-codec.cpp
    protocol-codec.h
    response-store.cpp
    response-store.h
    response-store-internal.h
    sqlite-response-store.cpp
    sqlite-response-store.h
    response-service.cpp
    response-service.h
    response-types.cpp
    response-types.h
    server-generation-adapter.cpp
    server-generation-adapter.h
    server-integration.cpp
    server-integration.h
)

target_include_directories(${TARGET}
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../server
    PRIVATE
        ${CMAKE_CURRENT_BINARY_DIR}
)
target_link_libraries(${TARGET} PUBLIC llama-common ${CMAKE_THREAD_LIBS_INIT})
if (TARGET SQLite3::SQLite3)
    target_link_libraries(${TARGET} PRIVATE SQLite3::SQLite3)
else()
    target_link_libraries(${TARGET} PRIVATE SQLite::SQLite3) # CMake < 4.3
endif()
target_compile_features(${TARGET} PUBLIC cxx_std_17)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

if (LLAMA_BUILD_TESTS)
    # Fork-only verifier tests. test-llama-archs skips Qwen4 on WebGPU.
    if (TARGET test-llama-archs AND NOT GGML_WEBGPU)
        set(qwen4_dir "${CMAKE_CURRENT_BINARY_DIR}/qwen4-test")
        file(MAKE_DIRECTORY "${qwen4_dir}")
        add_test(NAME test-qwen4-generate COMMAND test-llama-archs -a qwen4exp -s 123 -o "${qwen4_dir}")
        set_tests_properties(test-qwen4-generate PROPERTIES FIXTURES_SETUP qwen4-model)

        add_executable(test-qwen4-verify tests/test-qwen4-verify.cpp)
        add_dependencies(test-qwen4-verify test-llama-archs)
        target_include_directories(test-qwen4-verify PRIVATE ${PROJECT_SOURCE_DIR}/src)
        target_link_libraries(test-qwen4-verify PRIVATE llama)
        target_compile_features(test-qwen4-verify PRIVATE cxx_std_17)
        foreach(enabled IN ITEMS 0 1)
            add_test(NAME test-qwen4-verify-${enabled}
                COMMAND test-qwen4-verify "${qwen4_dir}/qwen4exp-moe.gguf" ${enabled})
            set_tests_properties(test-qwen4-verify-${enabled} PROPERTIES
                ENVIRONMENT "LLAMA_QWEN4_VERIFY=${enabled}" FIXTURES_REQUIRED qwen4-model LABELS "main;behavior")
        endforeach()
    endif()

    if (TARGET ggml-cuda AND NOT GGML_BACKEND_DL)
        find_package(CUDAToolkit QUIET)
        if (TARGET CUDA::cudart)
            add_executable(test-qwen4-verify-cuda tests/test-qwen4-verify-cuda.cpp)
            target_link_libraries(test-qwen4-verify-cuda PRIVATE ggml ggml-cuda
                $<IF:$<BOOL:${GGML_STATIC}>,CUDA::cudart_static,CUDA::cudart>)
            target_compile_features(test-qwen4-verify-cuda PRIVATE cxx_std_17)
            add_test(NAME test-qwen4-verify-cuda COMMAND test-qwen4-verify-cuda)
            set_tests_properties(test-qwen4-verify-cuda PROPERTIES SKIP_RETURN_CODE 77 LABELS "main;backend")
        endif()
    endif()

    add_executable(test-llama-responses-foundation
        tests/test-codex-models.cpp
        tests/test-foundation.cpp
        tests/test-generation.cpp
        tests/test-protocol.cpp
    )
    target_link_libraries(test-llama-responses-foundation PRIVATE llama-responses)
    target_compile_features(test-llama-responses-foundation PRIVATE cxx_std_17)
    add_test(NAME test-llama-responses-foundation COMMAND test-llama-responses-foundation)

    add_executable(test-llama-responses-generation-adapter
        tests/test-server-generation-adapter.cpp
    )
    target_link_libraries(test-llama-responses-generation-adapter PRIVATE llama-responses)
    target_compile_features(test-llama-responses-generation-adapter PRIVATE cxx_std_17)
    add_test(NAME test-llama-responses-generation-adapter COMMAND test-llama-responses-generation-adapter)

    add_executable(test-llama-responses-input-lowering
        tests/test-input-lowering.cpp
    )
    target_link_libraries(test-llama-responses-input-lowering PRIVATE llama-responses)
    target_compile_features(test-llama-responses-input-lowering PRIVATE cxx_std_17)
    add_test(NAME test-llama-responses-input-lowering COMMAND test-llama-responses-input-lowering)

    add_executable(test-llama-responses-route-integration
        tests/test-route-integration.cpp
    )
    target_link_libraries(test-llama-responses-route-integration PRIVATE llama-responses)
    target_compile_features(test-llama-responses-route-integration PRIVATE cxx_std_17)
    add_test(NAME test-llama-responses-route-integration COMMAND test-llama-responses-route-integration)
    set_tests_properties(test-llama-responses-route-integration PROPERTIES ENVIRONMENT "LLAMA_RESPONSES_DB=:memory:")

    add_executable(test-llama-responses-sqlite-store
        tests/test-sqlite-store.cpp
    )
    target_link_libraries(test-llama-responses-sqlite-store PRIVATE llama-responses)
    target_compile_features(test-llama-responses-sqlite-store PRIVATE cxx_std_17)
    add_test(NAME test-llama-responses-sqlite-store COMMAND test-llama-responses-sqlite-store)

    # This is intentionally not a CTest. It reports scaling evidence for the
    # Responses projection and persistence path without making wall-clock
    # performance a correctness gate.
    add_executable(bench-llama-responses-generation
        tests/bench-server-generation-adapter.cpp
    )
    target_link_libraries(bench-llama-responses-generation PRIVATE llama-responses)
    target_compile_features(bench-llama-responses-generation PRIVATE cxx_std_17)
endif()
