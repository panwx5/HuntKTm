include ../common/make.config

# Host compiler
CC = clang++
CC_FLAGS = -O1 -std=c++17
OPT = opt

# Target
NAME = b14

$(NAME): $(SRC)
	$(HTCC) $(HTCCFLAGS) $(ARCHFLAGS) --hpcc-path=$(HPCC_PATH) -emit-llvm -S $(NAME).cu -o $(NAME)_host.ll > build.log 2>&1
	$(HTCC) $(HTCCFLAGS) $(ARCHFLAGS) --hpcc-path=$(HPCC_PATH) -device-bc $(NAME).cu -o $(NAME)_device.bc >> build.log 2>&1 || true
	$(HTCC) $(HTCCFLAGS) $(ARCHFLAGS) --hpcc-path=$(HPCC_PATH) $(NAME).cu -o $(NAME)_nowrap >> build.log 2>&1 || true
	@echo "Metax bring-up: generated $(NAME)_host.ll, attempted $(NAME)_device.bc, and attempted $(NAME)_nowrap via原生 htcc."
	@echo "Instrumented _ms/_ms_mem targets will be restored after the host-IR transform path is connected."

clean:
	rm -f *.o *.ll /tmp/*.ii $(NAME) $(NAME)_ms $(NAME)_ms_mem $(NAME)_nowrap $(NAME)_ms_nowrap $(NAME)_ms_mem_nowrap *.log *.dot *.png *.sqlite *.nsys-rep
