
include ../common/make.config

# Host compiler
CC = clang++
CC_FLAGS = -O1 -std=c++17
OPT = opt

# Target
NAME = b1

$(NAME): $(SRC)
	$(HTCC) $(HTCCFLAGS) $(ARCHFLAGS) --hpcc-path=$(HPCC_PATH) -emit-llvm -S $(NAME).cu -o $(NAME)_host.ll > build.log 2>&1
	$(HTCC) $(HTCCFLAGS) $(ARCHFLAGS) --hpcc-path=$(HPCC_PATH) -device-bc $(NAME).cu -o $(NAME)_device.bc >> build.log 2>&1 || true
	$(HTCC) $(HTCCFLAGS) $(ARCHFLAGS) --hpcc-path=$(HPCC_PATH) -v $(NAME).cu -o $(NAME)_nowrap >> build.log 2>&1
	@echo "Metax bring-up: generated $(NAME)_host.ll, attempted $(NAME)_device.bc, and built $(NAME)_nowrap."
	@echo "Pass-based binaries remain pending until LLVM IR symbol mapping is verified on Metax."

clean:
	rm -f *.o *.ll /tmp/*.ii $(NAME) $(NAME)_ms $(NAME)_ms_mem $(NAME)_nowrap $(NAME)_ms_nowrap $(NAME)_ms_mem_nowrap *.log *.dot *.png *.sqlite *.nsys-rep
