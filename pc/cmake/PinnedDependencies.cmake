# Modified by GPT-6 on 2026-12-25

# The SHA-256 release repository cannot store the upstream SHA-1 gitlinks.
find_package(Git 2.29 REQUIRED)

function(rff_pinned_checkout name upstream revision)
    set(dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../extern/${name}")
    if(NOT EXISTS "${dir}/.git")
        file(GLOB existing "${dir}/*")
        if(existing)
            message(FATAL_ERROR "Refusing to overwrite an existing dependency at ${dir}")
        endif()
        execute_process(COMMAND "${GIT_EXECUTABLE}" init -q --object-format=sha1 "${dir}"
                        COMMAND_ERROR_IS_FATAL ANY)
    endif()

    execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${dir}" rev-parse --verify --quiet HEAD
                    OUTPUT_VARIABLE current OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(NOT current)
        execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${dir}" fetch --no-tags --depth=1
                                "https://github.com/${upstream}.git" "${revision}"
                        COMMAND_ERROR_IS_FATAL ANY)
        execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${dir}" checkout --detach "${revision}"
                        COMMAND_ERROR_IS_FATAL ANY)
    elseif(NOT current STREQUAL revision)
        message(FATAL_ERROR "${dir} is at ${current}. Expected ${revision}. Preserve local edits before switching revisions.")
    endif()
endfunction()

rff_pinned_checkout(imgui ocornut/imgui 77fe4588e6af934b4167b91312174ca3fbb0d71a)
rff_pinned_checkout(stb nothings/stb 9600522de53973336fa033a289858a4354cbb04c)
