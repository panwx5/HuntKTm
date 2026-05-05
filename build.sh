#!/bin/sh
BUILD_DIR="./build"
LIB_DIR="./lib"
SCHEDULERPASS_DIR="./passes/scheduler"
WRAPPERPASS_DIR="./passes/wrapper"
WRAPPER_DIR="./runtime/wrapper"
SCHEDULER_DIR="./runtime/scheduler"
SCHEDULERPASS_NAME="SchedulerPass"
WRAPPERPASS_NAME="WrapperPass"
WRAPPERMEMORYPASS_NAME="WrapperPass"
WRAPPER_NAME="Wrapper"
SCHEDULER_NAME="RuntimeScheduler"
LIB_SCHEDULER="lib${SCHEDULERPASS_NAME}.so"
LIB_WRAPPERPASS="lib${WRAPPERPASS_NAME}.so"
LIB_WRAPPERMEMORYPASS="lib${WRAPPERMEMORYPASS_NAME}.so"
LIB_WRAPPER="lib${WRAPPER_NAME}.so"
LD_DIR="${HOME}/.local/lib"
HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
HTCC="${HTCC:-${HPCC_PATH}/htgpu_llvm/bin/htcc}"
CU_BRIDGE_PATH="${CU_BRIDGE_PATH:-/opt/hpcc-3.3.0/tools/cu-bridge}"
CUDA_DIR="${CU_BRIDGE_PATH}"
CUDA_LIB_DIR="${HPCC_PATH}/lib64"
HUNTKTM_LLVM_ROOT="${HUNTKTM_LLVM_ROOT:-${HOME}/.local/llvm12}"
HUNTKTM_LLVM19_ROOT="${HUNTKTM_LLVM19_ROOT:-/opt/hpcc-3.3.0/htgpu_llvm}"
CLANG_DIR=$(dirname `which clang`)
LLVM_DIR=$(realpath ${CLANG_DIR}/..)
GCC_BIN_DIR=$(dirname `which gcc`)
GCC_DIR=$(realpath ${GCC_BIN_DIR}/..)
CLANG_VERSION=$("${CLANG_DIR}/clang" --version | grep -oE '[0-9\.]+' | head -1)
GCC_VERSION=$("${GCC_BIN_DIR}/gcc" --version | grep -oE '[0-9\.]+' | head -1)
INPUT_NAME="test"
INPUT_FILE="test.cu"
IR_FILE="test.ll"
OPT_FILE="test_opt.ll"
OBJ_FILE="test.o"
BIN_FILE="test"
INPUT_PATH="."
OUTPUT_PATH="./obj"

if [ "${GCC_VERSION}" = "10.2.1" ]; then
    GCC_VERSION="10"
fi

echo "llvm path: ${LLVM_DIR}"
echo "clang version: ${CLANG_VERSION}"
echo "gcc path: ${GCC_DIR}"
echo "gcc version: ${GCC_VERSION}"
echo "hpcc path: ${HPCC_PATH}"
echo "htcc path: ${HTCC}"
echo "cuda compatibility dir: ${CUDA_DIR}"
echo "preferred llvm root: ${HUNTKTM_LLVM_ROOT}"
echo "llvm19 toolchain root: ${HUNTKTM_LLVM19_ROOT}"

rm -rf ${OUTPUT_PATH}
mkdir ${OUTPUT_PATH}
mkdir -p ${LD_DIR}

if [ ! -d "${LIB_DIR}" ]; then
    mkdir ${LIB_DIR}
fi

# rm -rf ${BUILD_DIR}

# build project
CC="clang" CXX="clang++" cmake -B ${BUILD_DIR} \
    -DCUDA_INCLUDE_DIRS=${CUDA_DIR}/include \
    -DHPCC_PATH=${HPCC_PATH}                 \
    -DCU_BRIDGE_PATH=${CU_BRIDGE_PATH}      \
    -DHUNTKTM_LLVM_ROOT=${HUNTKTM_LLVM_ROOT} \
    -DHUNTKTM_LLVM19_ROOT=${HUNTKTM_LLVM19_ROOT} \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=1       \
    -DWRAPPER_DEBUG=1                       \
    -DRUNTIME_SHCEDULER_DEBUG=1             \
    -DHUNTKTM_DISABLE_ASYNC_MEMPOOL=ON      \
    -DHUNTKTM_BUILD_PASSES_LLVM19=ON
cmake --build ${BUILD_DIR} -j 8

# check build status and copy .so
check_build_status_and_copy() {
    OBJ_DIR=$1
    OBJ_LIB=$2
    if [ -s "${BUILD_DIR}/src/${OBJ_DIR}/${OBJ_LIB}" ]; then
        echo "${OBJ_LIB} is built successfully"
        cp ${BUILD_DIR}/src/${OBJ_DIR}/${OBJ_LIB} ${LIB_DIR}
    else
        echo "${OBJ_LIB} is not built"
        exit 1
    fi
}

copy_if_built() {
    OBJ_DIR=$1
    OBJ_LIB=$2
    if [ -s "${BUILD_DIR}/src/${OBJ_DIR}/${OBJ_LIB}" ]; then
        echo "${OBJ_LIB} is built successfully"
        cp "${BUILD_DIR}/src/${OBJ_DIR}/${OBJ_LIB}" "${LIB_DIR}"
    else
        echo "${OBJ_LIB} is skipped or not built"
    fi
}

copy_if_built "${SCHEDULERPASS_DIR}" "${LIB_SCHEDULER}"
copy_if_built "${WRAPPERPASS_DIR}" "${LIB_WRAPPERPASS}"
copy_if_built "${WRAPPERPASS_DIR}" "${LIB_WRAPPERMEMORYPASS}"
copy_if_built "${SCHEDULERPASS_DIR}" "libSchedulerPassLLVM19.so"
copy_if_built "${WRAPPERPASS_DIR}" "libWrapperPassLLVM19.so"
copy_if_built "${WRAPPERPASS_DIR}" "libWrapperMemoryPassLLVM19.so"
copy_if_built "${WRAPPERPASS_DIR}" "libWrapperNowrapPassLLVM19.so"
copy_if_built "${WRAPPERPASS_DIR}" "libWrapperMemoryNowrapPassLLVM19.so"
check_build_status_and_copy "${WRAPPER_DIR}" "${LIB_WRAPPER}"
cp ${LIB_DIR}/${LIB_WRAPPER} ${LD_DIR}
cp ${BUILD_DIR}/src/${SCHEDULER_DIR}/${SCHEDULER_NAME} ${OUTPUT_PATH}

cd ./libstatus
make BACKEND=metax_stub HTCC=${HTCC}
