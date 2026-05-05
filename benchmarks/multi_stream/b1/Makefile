
include ../common/make.config

# Host compiler
CC = clang++
CC_FLAGS = -O1 -std=c++17

# Target
NAME = b1

$(NAME): $(SRC)
	$(HTCC) $(HTCCFLAGS) $(ARCHFLAGS) --hpcc-path=$(HPCC_PATH) -hpcc-host-only -emit-llvm -S $(NAME).cu -o $(NAME)_host_only.ll > build.log 2>&1
	$(HTCC) $(HTCCFLAGS) $(ARCHFLAGS) --hpcc-path=$(HPCC_PATH) -device-bc $(NAME).cu -o $(NAME)_device.bc >> build.log 2>&1 || true
	$(HTCC) $(HTCCFLAGS) $(ARCHFLAGS) --hpcc-path=$(HPCC_PATH) $(NAME).cu -o $(NAME)_nowrap >> build.log 2>&1 || true
	$(LLVM19_OPT) -load $(SCHEDULER_PASS_LLVM19) -load $(WRAPPERNOWRAP_PASS_LLVM19) -enable-new-pm=0 -num-stream=10 -use-async-memcpy=true -SchedulerPass -WrapperPass $(NAME)_host_only.ll -S -o $(NAME)_ms_nowrap.ll >> build.log 2>&1 || true
	$(LLVM19_OPT) -load $(SCHEDULER_PASS_LLVM19) -load $(WRAPPER_PASS_LLVM19) -enable-new-pm=0 -num-stream=10 -use-async-memcpy=true -SchedulerPass -WrapperPass $(NAME)_host_only.ll -S -o $(NAME)_ms.ll >> build.log 2>&1 || true
	$(LLVM19_OPT) -load $(SCHEDULER_PASS_LLVM19) -load $(WRAPPERMEMORYNOWRAP_PASS_LLVM19) -enable-new-pm=0 -num-stream=10 -use-async-memcpy=true -SchedulerPass -WrapperPass $(NAME)_host_only.ll -S -o $(NAME)_ms_mem_nowrap.ll >> build.log 2>&1 || true
	$(LLVM19_OPT) -load $(SCHEDULER_PASS_LLVM19) -load $(WRAPPERMEMORY_PASS_LLVM19) -enable-new-pm=0 -num-stream=10 -use-async-memcpy=true -SchedulerPass -WrapperPass $(NAME)_host_only.ll -S -o $(NAME)_ms_mem.ll >> build.log 2>&1 || true
	@echo "Metax instrumented bring-up: generated $(NAME)_host_only.ll and attempted _ms/_ms_mem IR via LLVM19 opt."

clean:
	rm -f *.o *.ll /tmp/*.ii $(NAME) $(NAME)_ms $(NAME)_ms_mem $(NAME)_nowrap $(NAME)_ms_nowrap $(NAME)_ms_mem_nowrap *.log *.dot *.png *.sqlite *.nsys-rep
