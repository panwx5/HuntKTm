
include ../common/make.config

# Host compiler
CC = clang++
CC_FLAGS = -O1 -std=c++17

# Target
NAME = b1

$(NAME): $(SRC)
	$(HTCC) $(HTCCFLAGS) $(ARCHFLAGS) --hpcc-path=$(HPCC_PATH) -hpcc-host-only -emit-llvm -S $(NAME).cu -o $(NAME)_host_only.ll > build.log 2>&1
	$(HTCC) $(HTCCFLAGS) $(ARCHFLAGS) --hpcc-path=$(HPCC_PATH) --device-obj $(NAME).cu -o $(NAME)_device.o >> build.log 2>&1
	$(HTCC) $(HTCCFLAGS) $(ARCHFLAGS) --hpcc-path=$(HPCC_PATH) $(NAME).cu -o $(NAME)_nowrap >> build.log 2>&1
	$(LLVM_OPT) -load-pass-plugin $(SCHEDULER_PASS) -load-pass-plugin $(WRAPPERNOWRAP_PASS) -num-stream=10 -use-async-memcpy=true -passes=SchedulerPass,WrapperPass $(NAME)_host_only.ll -S -o $(NAME)_ms_nowrap.ll >> build.log 2>&1
	$(HTCC) $(ARCHFLAGS) --hpcc-path=$(HPCC_PATH) -hpcc-host-input $(NAME)_ms_nowrap.ll -hpcc-device-input $(NAME)_device.o -o $(NAME)_ms_nowrap >> build.log 2>&1
	$(LLVM_OPT) -load-pass-plugin $(SCHEDULER_PASS) -load-pass-plugin $(WRAPPER_PASS) -num-stream=10 -use-async-memcpy=true -passes=SchedulerPass,WrapperPass $(NAME)_host_only.ll -S -o $(NAME)_ms.ll >> build.log 2>&1
	$(HTCC) $(ARCHFLAGS) --hpcc-path=$(HPCC_PATH) -hpcc-host-input $(NAME)_ms.ll -hpcc-device-input $(NAME)_device.o $(WRAPPER_LINK_FLAGS) -o $(NAME)_ms >> build.log 2>&1
	$(LLVM_OPT) -load-pass-plugin $(SCHEDULER_PASS) -load-pass-plugin $(WRAPPERMEMORYNOWRAP_PASS) -num-stream=10 -use-async-memcpy=true -passes=SchedulerPass,WrapperPass $(NAME)_host_only.ll -S -o $(NAME)_ms_mem_nowrap.ll >> build.log 2>&1
	$(HTCC) $(ARCHFLAGS) --hpcc-path=$(HPCC_PATH) -hpcc-host-input $(NAME)_ms_mem_nowrap.ll -hpcc-device-input $(NAME)_device.o -o $(NAME)_ms_mem_nowrap >> build.log 2>&1
	$(LLVM_OPT) -load-pass-plugin $(SCHEDULER_PASS) -load-pass-plugin $(WRAPPERMEMORY_PASS) -num-stream=10 -use-async-memcpy=true -passes=SchedulerPass,WrapperPass $(NAME)_host_only.ll -S -o $(NAME)_ms_mem.ll >> build.log 2>&1
	$(HTCC) $(ARCHFLAGS) --hpcc-path=$(HPCC_PATH) -hpcc-host-input $(NAME)_ms_mem.ll -hpcc-device-input $(NAME)_device.o $(WRAPPER_LINK_FLAGS) -o $(NAME)_ms_mem >> build.log 2>&1
	@echo "Metax instrumented bring-up: generated $(NAME)_ms_nowrap and attempted _ms/_ms_mem IR via LLVM19 opt."

clean:
	rm -f *.o *.ll /tmp/*.ii $(NAME) $(NAME)_ms $(NAME)_ms_mem $(NAME)_nowrap $(NAME)_ms_nowrap $(NAME)_ms_mem_nowrap *.log *.dot *.png *.sqlite *.nsys-rep
