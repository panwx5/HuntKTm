BACKEND ?= metax_stub
HPCC_PATH ?= /opt/hpcc
HTCC ?= $(HPCC_PATH)/htgpu_llvm/bin/htcc
CXX ?= clang++
CXXFLAGS ?= -O2 -std=c++17 -fPIC
OBJS = device.o system.o profiler.o

ifeq ($(BACKEND),metax_stub)
BACKEND_DEFS = -DHUNTKTM_LIBSTATUS_BACKEND_METAX_STUB
BACKEND_LIBS = -pthread
COMPILE = $(CXX) $(CXXFLAGS) $(BACKEND_DEFS)
LINK = $(CXX) -shared
else
NVCC ?= nvcc
BACKEND_LIBS = -lcudart -lnvidia-ml -lcublas -lcurand -ldcgm
COMPILE = $(NVCC) -Xcompiler -fPIC -x cu -rdc=true
LINK = $(NVCC) -Xcompiler -fPIC --shared
endif

all: libstatus.so

libstatus.so: $(OBJS)
	$(LINK) $(OBJS) $(BACKEND_LIBS) -o $@

device.o: device.cpp device.h common.h
	$(COMPILE) -c $< -o $@

system.o: system.cpp system.h device.h common.h
	$(COMPILE) -c $< -o $@

profiler.o: profiler.cpp profiler.h system.h common.h
	$(COMPILE) -c $< -o $@

clean:
	rm -f $(OBJS) libstatus.so example
