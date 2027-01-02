# Exercise an actual install, including the runtime lookup for shared builds.
set(prefix "${CMAKE_CURRENT_BINARY_DIR}/test-prefix")
execute_process(COMMAND "${CMAKE_COMMAND}" --install . --config "${config}" --prefix "${prefix}"
                RESULT_VARIABLE result)
if(result OR NOT EXISTS "${prefix}/${libdir}/pkgconfig/vstab.pc" OR
   NOT EXISTS "${prefix}/${libdir}/cmake/vstab/vstabConfig.cmake")
    message(FATAL_ERROR "Incomplete package")
endif()
# Two 66x66 NV12 input frames, including bytes special to Windows text I/O.
string(ASCII 26 eof)
string(REPEAT "\n${eof}" 6534 input)
file(WRITE "${prefix}/input" "${input}")
execute_process(COMMAND "${prefix}/${bindir}/stabilize_pipe${suffix}" 66 66
                INPUT_FILE "${prefix}/input" OUTPUT_FILE "${prefix}/output" RESULT_VARIABLE result)
file(READ "${prefix}/output" output HEX)
if(result OR NOT output STREQUAL "0a1a0a1a0a1a0a1a0a1a0a1a")
    message(FATAL_ERROR "Installed NV12 pipe failed")
endif()
