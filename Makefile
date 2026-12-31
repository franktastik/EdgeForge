VERILATOR ?= verilator
.PHONY: test clean lint
test: lint
	@set -e; for n in 1 4 8; do \
	  $(VERILATOR) --cc --exe --build -j 2 --top-module projection -GLANES=$$n --Mdir obj_$$n rtl/projection.sv sim/check.cpp; \
	  ./obj_$$n/Vprojection $$n; \
	done
lint:
	@set -e; for n in 1 4 8; do $(VERILATOR) --lint-only -Wall -GLANES=$$n rtl/projection.sv; done
clean:
	rm -rf obj_1 obj_4 obj_8 obj_story run.bin

.PHONY: build full
build:
	$(VERILATOR) --lint-only -Wall --top-module engine rtl/engine.sv rtl/projection.sv
	$(VERILATOR) --cc --exe --build -j 2 --top-module engine --Mdir obj_story rtl/engine.sv rtl/projection.sv sim/story.cpp
full: build
	python3 sim/verify.py
