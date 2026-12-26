# Embeds any binary or text file (including files with spaces in path and >64KB size)
# into a C++ header containing a static const unsigned char array.
# Required variables passed via -D:
#   INPUT_FILE   - path to source file
#   OUTPUT_FILE  - path to generated header
#   SYMBOL_NAME  - C++ identifier base name (generates <SYMBOL_NAME>_DATA and <SYMBOL_NAME>_SIZE)

if(NOT DEFINED INPUT_FILE OR NOT DEFINED OUTPUT_FILE OR NOT DEFINED SYMBOL_NAME)
    message(FATAL_ERROR "EmbedFile.cmake requires INPUT_FILE, OUTPUT_FILE, and SYMBOL_NAME")
endif()

if(NOT EXISTS "${INPUT_FILE}")
    message(FATAL_ERROR "EmbedFile.cmake: input file not found: \"${INPUT_FILE}\"")
endif()

file(READ "${INPUT_FILE}" _hex_data HEX)
string(LENGTH "${_hex_data}" _hex_len)
math(EXPR _byte_count "${_hex_len} / 2")

get_filename_component(_out_dir "${OUTPUT_FILE}" DIRECTORY)
file(MAKE_DIRECTORY "${_out_dir}")

get_filename_component(_src_name "${INPUT_FILE}" NAME)

# Build lines using a list and join once to stay strictly O(N) on large headers (e.g. ffx_a.h).
# Each chunk of 4096 hex chars (2048 bytes) is regex-formatted in linear time.
set(_blocks "")
set(_pos 0)
set(_block_hex 4096)
while(_pos LESS _hex_len)
    math(EXPR _rem "${_hex_len} - ${_pos}")
    if(_rem LESS _block_hex)
        set(_take ${_rem})
    else()
        set(_take ${_block_hex})
    endif()
    string(SUBSTRING "${_hex_data}" ${_pos} ${_take} _slice)
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _formatted "${_slice}")
    # Wrap every 16 bytes (16 * 5 = 80 chars) for clean MSVC-friendly line lengths.
    string(REGEX REPLACE "((0x[0-9a-f][0-9a-f],){16})" "    \\1\n" _wrapped "${_formatted}")
    list(APPEND _blocks "${_wrapped}")
    math(EXPR _pos "${_pos} + ${_take}")
endwhile()

string(JOIN "\n" _body ${_blocks})

set(_out_content
"// Auto-generated from \"${_src_name}\" - DO NOT EDIT
#pragma once
#include <cstddef>

namespace ars1::embedded {

inline constexpr unsigned char ${SYMBOL_NAME}_DATA[] = {
${_body}
    0x00
};

inline constexpr std::size_t ${SYMBOL_NAME}_SIZE = ${_byte_count};

} // namespace ars1::embedded
")

# Only overwrite when contents changed to avoid unnecessary rebuilds.
if(EXISTS "${OUTPUT_FILE}")
    file(READ "${OUTPUT_FILE}" _existing)
    if(_existing STREQUAL _out_content)
        return()
    endif()
endif()

file(WRITE "${OUTPUT_FILE}" "${_out_content}")
