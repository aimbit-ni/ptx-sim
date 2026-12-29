# SPDX-License-Identifier: MIT
BUILD ?= build
.PHONY: all test examples san clean
all:
	cmake -S . -B "$(BUILD)" -DCMAKE_BUILD_TYPE=Release
	cmake --build "$(BUILD)" --parallel

test: all
	ctest --test-dir "$(BUILD)" --output-on-failure

examples: all
	ctest --test-dir "$(BUILD)" --output-on-failure -R '^0[1-3]_'

san:
	cmake -S . -B "$(BUILD)-san" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DPTX_SIM_ENABLE_SANITIZERS=ON
	cmake --build "$(BUILD)-san" --parallel
	ctest --test-dir "$(BUILD)-san" --output-on-failure

clean:
	cmake -E remove_directory "$(BUILD)"
	cmake -E remove_directory "$(BUILD)-san"
