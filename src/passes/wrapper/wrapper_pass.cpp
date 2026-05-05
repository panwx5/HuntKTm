#include "passes/wrapper/wrapper_pass.h"
#include "passes/analyzer/analyzer.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Transforms/Scalar.h"
#include "llvm/Transforms/Scalar/DCE.h"
#include "llvm/Pass.h"


using namespace llvm;

static Type *getI8PtrTy(LLVMContext &context) {
    return PointerType::getUnqual(Type::getInt8Ty(context));
}

WrapperPass::WrapperPass(): ModulePass(ID) {}

WrapperPass::~WrapperPass() {}

void WrapperPass::getAnalysisUsage(AnalysisUsage &AU) const {
    // AU.addRequired<TaskAnalyzerPass>();
}

// CUDA related functions Wrappers
void WrapperPass::createCudaMallocWrapper(Module &M) {
    LLVMContext &context = M.getContext();
    Type *retTy = Type::getInt32Ty(context);
    Type *voidPtrTy = getI8PtrTy(context)->getPointerTo();
    Type *sizeTy = Type::getInt64Ty(context);
    SmallVector<Type*, 2> cudaMallocArgs = {voidPtrTy, sizeTy};
    FunctionType *cudaMallocTy = FunctionType::get(retTy, cudaMallocArgs, false);
    hcMallocWrapper = M.getOrInsertFunction("hcMallocWrapper", cudaMallocTy);
}

void WrapperPass::createCudaMallocAsyncWrapper(Module &M) {
    LLVMContext &context = M.getContext();
    Type *retTy = Type::getInt32Ty(context);
    Type *voidPtrTy = getI8PtrTy(context)->getPointerTo();
    Type *sizeTy = Type::getInt64Ty(context);
    StructType *streamStructTy = StructType::getTypeByName(context, "struct.hcStream_st");
    // struct.hcStream_st is not defined in the program
    if (streamStructTy == nullptr) {
        streamStructTy = StructType::create(context, "struct.hcStream_st");
    }
    Type *streamStructPtTy = PointerType::getUnqual(streamStructTy);
    SmallVector<Type*, 3> cudaMallocAsyncArgs = {voidPtrTy, sizeTy, streamStructPtTy};
    FunctionType *cudaMallocAsyncTy = FunctionType::get(retTy, cudaMallocAsyncArgs, false);
    hcMallocAsyncWrapper = M.getOrInsertFunction("hcMallocAsyncWrapper", cudaMallocAsyncTy);
}

void WrapperPass::createCudaStreamCreateWrapper(Module &M) {
    LLVMContext &context = M.getContext();
    Type *retTy = Type::getInt32Ty(context);
    Type *voidPtrTy = getI8PtrTy(context);
    Type *sizeTy = Type::getInt64Ty(context);
    Type *intTy = Type::getInt32Ty(context);
    StructType *streamStructTy = StructType::getTypeByName(context, "struct.hcStream_st");
    // struct.hcStream_st is not defined in the program
    if (streamStructTy == nullptr) {
        streamStructTy = StructType::create(context, "struct.hcStream_st");
    }
    Type *streamStructPtTy = PointerType::getUnqual(streamStructTy);
    streamStructPtTy = PointerType::getUnqual(streamStructPtTy);

    SmallVector<Type*, 1> cudaStreamCreateArgs = {streamStructPtTy};
    FunctionType *cudaStreamCreateTy = FunctionType::get(retTy, cudaStreamCreateArgs, false);
    hcStreamCreateWrapper = M.getOrInsertFunction("hcStreamCreateWrapper", cudaStreamCreateTy);
}

void WrapperPass::createCudaMemcpyWrapper(Module &M) {
    LLVMContext &context = M.getContext();
    Type *retTy = Type::getInt32Ty(context);
    Type *voidPtrTy = getI8PtrTy(context);
    Type *sizeTy = Type::getInt64Ty(context);
    Type *intTy = Type::getInt32Ty(context);
    SmallVector<Type*, 4> cudaMemcpyArgs = {voidPtrTy, voidPtrTy, sizeTy, intTy};
    FunctionType *cudaMemcpyTy = FunctionType::get(retTy, cudaMemcpyArgs, false);
    hcMemcpyWrapper = M.getOrInsertFunction("hcMemcpyWrapper", cudaMemcpyTy);
}

void WrapperPass::createCudaMemcpyAsyncWrapper(Module &M) {
    LLVMContext &context = M.getContext();
    Type *retTy = Type::getInt32Ty(context);
    Type *voidPtrTy = getI8PtrTy(context);
    Type *sizeTy = Type::getInt64Ty(context);
    Type *intTy = Type::getInt32Ty(context);
    StructType *streamStructTy = StructType::getTypeByName(context, "struct.hcStream_st");
    // struct.hcStream_st is not defined in the program
    if (streamStructTy == nullptr) {
        streamStructTy = StructType::create(context, "struct.hcStream_st");
    }
    Type *streamStructPtTy = PointerType::getUnqual(streamStructTy);

    SmallVector<Type*, 5> cudaMemcpyAsyncArgs = {voidPtrTy, voidPtrTy, sizeTy, intTy, streamStructPtTy};
    FunctionType *cudaMemcpyAsyncTy = FunctionType::get(retTy, cudaMemcpyAsyncArgs, false);
    hcMemcpyAsyncWrapper = M.getOrInsertFunction("hcMemcpyAsyncWrapper", cudaMemcpyAsyncTy);
}

void WrapperPass::createCudaMemsetWrapper(Module &M) {
    LLVMContext &context = M.getContext();
    Type *retTy = Type::getInt32Ty(context);
    Type *voidPtrTy = getI8PtrTy(context);
    Type *intTy = Type::getInt32Ty(context);
    Type *sizeTy = Type::getInt64Ty(context);
    SmallVector<Type*, 4> cudaMemsetArgs = {voidPtrTy, intTy, sizeTy};
    FunctionType *cudaMemsetTy = FunctionType::get(retTy, cudaMemsetArgs, false);
    hcMemsetWrapper = M.getOrInsertFunction("hcMemsetWrapper", cudaMemsetTy);
}

void WrapperPass::createCudaFreeWrapper(Module &M) {
    LLVMContext &context = M.getContext();
    Type *retTy = Type::getInt32Ty(context);
    Type *voidPtrTy = getI8PtrTy(context);
    SmallVector<Type*, 1> cudaFreeArgs = {voidPtrTy};
    FunctionType *cudaFreeTy = FunctionType::get(retTy, cudaFreeArgs, false);
    hcFreeWrapper = M.getOrInsertFunction("hcFreeWrapper", cudaFreeTy);
}

void WrapperPass::createCudaFreeAsyncWrapper(Module &M) {
    LLVMContext &context = M.getContext();
    Type *retTy = Type::getInt32Ty(context);
    Type *voidPtrTy = getI8PtrTy(context);
    StructType *streamStructTy = StructType::getTypeByName(context, "struct.hcStream_st");
    // struct.hcStream_st is not defined in the program
    if (streamStructTy == nullptr) {
        streamStructTy = StructType::create(context, "struct.hcStream_st");
    }
    Type *streamStructPtTy = PointerType::getUnqual(streamStructTy);
    SmallVector<Type*, 2> cudaFreeAsyncArgs = {voidPtrTy, streamStructPtTy};
    FunctionType *cudaFreeAsyncTy = FunctionType::get(retTy, cudaFreeAsyncArgs, false);
    hcFreeAsyncWrapper = M.getOrInsertFunction("hcFreeAsyncWrapper", cudaFreeAsyncTy);
}

void WrapperPass::createCudaLaunchKernelWrapper(Module &M) {
    LLVMContext &context = M.getContext();
    Type *retTy = Type::getInt32Ty(context);
    Type *KernelFuncPtrTy = PointerType::getUnqual(Type::getInt8Ty(context));
    Type *dim3Int64Ty = Type::getInt64Ty(context);
    Type *dim3Int32Ty = Type::getInt32Ty(context);
    Type *argTy = PointerType::getUnqual(PointerType::getUnqual(Type::getInt8Ty(context)));
    Type *shmSizeTy = Type::getInt64Ty(context);
    StructType *streamStructTy = StructType::getTypeByName(context, "struct.hcStream_st");
    // struct.hcStream_st is not defined in the program
    if (streamStructTy == nullptr) {
        streamStructTy = StructType::create(context, "struct.hcStream_st");
    }
    
    // Type *streamTy = PointerType::getUnqual(StructType::getTypeByName(context, "struct.hcStream_st"));
    Type *streamTy = PointerType::getUnqual(streamStructTy);
    SmallVector<Type*, 8> cudaLaunchArgs = {KernelFuncPtrTy, dim3Int64Ty, dim3Int32Ty, dim3Int64Ty, dim3Int32Ty, argTy, shmSizeTy, streamTy};
    FunctionType *cudaLaunchTy = FunctionType::get(retTy, cudaLaunchArgs, false);
    hcLaunchKernelWrapper = M.getOrInsertFunction("hcLaunchKernelWrapper", cudaLaunchTy);
}

void WrapperPass::createCudaEventCreateWrapper(Module &M) {
    LLVMContext &context = M.getContext();
    Type *retTy = Type::getInt32Ty(context);
    StructType *eventStructTy = StructType::getTypeByName(context, "struct.hcEvent_st");
    // struct.hcEvent_st is not defined in the program
    if (eventStructTy == nullptr) {
        eventStructTy = StructType::create(context, "struct.hcEvent_st");
    }
    Type *eventStructPtTy = PointerType::getUnqual(eventStructTy);
    eventStructPtTy = PointerType::getUnqual(eventStructPtTy);

    SmallVector<Type*, 1> cudaEventCreateArgs = {eventStructPtTy};
    FunctionType *cudaEventCreateTy = FunctionType::get(retTy, cudaEventCreateArgs, false);
    hcEventCreateWrapper = M.getOrInsertFunction("hcEventCreateWrapper", cudaEventCreateTy);
}

void WrapperPass::createCudaEventRecordWrapper(Module &M) {
    LLVMContext &context = M.getContext();
    Type *retTy = Type::getInt32Ty(context);
    Type *voidPtrTy = getI8PtrTy(context);
    StructType *streamStructTy = StructType::getTypeByName(context, "struct.hcStream_st");
    // struct.hcStream_st is not defined in the program
    if (streamStructTy == nullptr) {
        streamStructTy = StructType::create(context, "struct.hcStream_st");
    }
    Type *streamStructPtTy = PointerType::getUnqual(streamStructTy);

    StructType *eventStructTy = StructType::getTypeByName(context, "struct.hcEvent_st");
    // struct.hcEvent_st is not defined in the program
    if (eventStructTy == nullptr) {
        eventStructTy = StructType::create(context, "struct.hcEvent_st");
    }
    Type *eventStructPtTy = PointerType::getUnqual(eventStructTy);

    SmallVector<Type*, 2> cudaEventRecordArgs = {eventStructPtTy, streamStructPtTy};
    FunctionType *cudaEventRecordTy = FunctionType::get(retTy, cudaEventRecordArgs, false);
    hcEventRecordWrapper = M.getOrInsertFunction("hcEventRecordWrapper", cudaEventRecordTy);
}

void WrapperPass::createCudaStreamWaitEventWrapper(Module &M) {
    LLVMContext &context = M.getContext();
    Type *retTy = Type::getInt32Ty(context);
    Type *flagTy = Type::getInt32Ty(context);
    Type *voidPtrTy = getI8PtrTy(context);
    StructType *streamStructTy = StructType::getTypeByName(context, "struct.hcStream_st");
    // struct.hcStream_st is not defined in the program
    if (streamStructTy == nullptr) {
        streamStructTy = StructType::create(context, "struct.hcStream_st");
    }
    Type *streamStructPtTy = PointerType::getUnqual(streamStructTy);

    StructType *eventStructTy = StructType::getTypeByName(context, "struct.hcEvent_st");
    // struct.hcStream_st is not defined in the program
    if (eventStructTy == nullptr) {
        eventStructTy = StructType::create(context, "struct.hcEvent_st");
    }
    Type *eventStructPtTy = PointerType::getUnqual(eventStructTy);

    SmallVector<Type*, 2> cudaStreamWaitEventArgs = {streamStructPtTy, eventStructPtTy, flagTy};
    FunctionType *cudaStreamWaitEventTy = FunctionType::get(retTy, cudaStreamWaitEventArgs, false);
    hcStreamWaitEventWrapper = M.getOrInsertFunction("hcStreamWaitEventWrapper", cudaStreamWaitEventTy);
}

void WrapperPass::replaceCudaWrapper(IRBuilder<> &builder, CallInst *callInst, FunctionCallee &callee) {
    if (callee.getCallee() == nullptr) {
        // dbgs() << "callee not found\n";
        exit(1);
    }

    // dbgs() << "found call: " << *callInst << "\n";
    builder.SetInsertPoint(callInst);
    SmallVector<Value *> args(callInst->arg_begin(), callInst->arg_end());
    CallInst *newCall = builder.CreateCall(callee, args);
    callInst->replaceAllUsesWith(newCall);
    // dbgs() << "replaced with: " << *newCall << "\n";
}

bool WrapperPass::runOnModule(Module &M) {
#ifdef NO_WRAPPER
    return true;
#endif
    initialization(M);
    for (Function &F : M) {
        for (BasicBlock &BB : F) {
            if (F.isDeclaration()) continue;

            IRBuilder<> builder(BB.getContext());
            SmallVector<Instruction *> toErase;
            // find CUDA functions and replace them with wrapper
            for (Instruction &I : BB) {
                if (CallInst *callInst = dyn_cast<CallInst>(&I)) {
                    Function *calledFunction = callInst->getCalledFunction();
                    if (calledFunction == nullptr) continue;
                    StringRef funcName = calledFunction->getName();

                    if (huntktm::isCudaMallocLike(funcName.str())) {
                        replaceCudaWrapper(builder, callInst, hcMallocWrapper);
                        toErase.push_back(callInst);
                    }
                    else if (huntktm::isCudaMallocAsyncLike(funcName.str())) {
                        replaceCudaWrapper(builder, callInst, hcMallocAsyncWrapper);
                        toErase.push_back(callInst);
                    }
                    else if (huntktm::isCudaStreamCreateLike(funcName.str())) {
                        replaceCudaWrapper(builder, callInst, hcStreamCreateWrapper);
                        toErase.push_back(callInst);
                    }
                    else if (huntktm::isCudaMemcpyLike(funcName.str())) {
                        replaceCudaWrapper(builder, callInst, hcMemcpyWrapper);
                        toErase.push_back(callInst);
                    }
                    else if (huntktm::isCudaMemcpyAsyncLike(funcName.str())) {
                        replaceCudaWrapper(builder, callInst, hcMemcpyAsyncWrapper);
                        toErase.push_back(callInst);
                    }
                    else if (huntktm::isCudaMemsetLike(funcName.str())) {
                        replaceCudaWrapper(builder, callInst, hcMemsetWrapper);
                        toErase.push_back(callInst);
                    }
                    else if (huntktm::isCudaFreeLike(funcName.str())) {
                        replaceCudaWrapper(builder, callInst, hcFreeWrapper);
                        toErase.push_back(callInst);
                    }
                    else if (huntktm::isCudaFreeAsyncLike(funcName.str())) {
                        replaceCudaWrapper(builder, callInst, hcFreeAsyncWrapper);
                        toErase.push_back(callInst);
                    }
                    else if (huntktm::isCudaLaunchKernelLike(funcName.str())) {
                        replaceCudaWrapper(builder, callInst, hcLaunchKernelWrapper);
                        toErase.push_back(callInst);
                    }
                    else if (huntktm::isCudaEventCreateLike(funcName.str())) {
                        replaceCudaWrapper(builder, callInst, hcEventCreateWrapper);
                        toErase.push_back(callInst);
                    }
                    else if (huntktm::isCudaEventRecordLike(funcName.str())) {
                        replaceCudaWrapper(builder, callInst, hcEventRecordWrapper);
                        toErase.push_back(callInst);
                    }
                    else if (huntktm::isCudaStreamWaitEventLike(funcName.str())) {
                        replaceCudaWrapper(builder, callInst, hcStreamWaitEventWrapper);
                        toErase.push_back(callInst);
                    }
                }
            }

            // erase replaced functions
            if (toErase.size() > 0) {
                for (Instruction *inst : toErase) {
                    inst->eraseFromParent();
                }
            }
        }
    }
    // dbgs() << "Finish replacing CUDA functions with wrappers\n";
    std::error_code EC;
    raw_fd_ostream dest("tmp_opt.ll", EC);
    M.print(dest, nullptr);
    return true;
}

void WrapperPass::initialization(Module &M) {
    createCudaMallocWrapper(M);
    createCudaMallocAsyncWrapper(M);
    createCudaStreamCreateWrapper(M);
    createCudaMemcpyWrapper(M);
    createCudaMemcpyAsyncWrapper(M);
    createCudaMemsetWrapper(M);
    createCudaFreeWrapper(M);
    createCudaFreeAsyncWrapper(M);
    createCudaLaunchKernelWrapper(M);
    createCudaEventCreateWrapper(M);
    createCudaEventRecordWrapper(M);
    createCudaStreamWaitEventWrapper(M);
}


char WrapperPass::ID = 0;

// Register for opt
static RegisterPass<WrapperPass> X("WrapperPass", "A Pass to wrap CUDA functions with LLVM IR wrappers",
                                false, false);

namespace {

class WrapperPluginPass : public PassInfoMixin<WrapperPluginPass> {
public:
    PreservedAnalyses run(Module &M, ModuleAnalysisManager &) {
        bool useMemorySchedule = false;
#ifdef USE_MEMORY_SCHEDULE
        useMemorySchedule = true;
#endif
        TaskAnalyzerPass analyzer(useMemorySchedule);
        WrapperPass wrapper;
        const bool changed =
            analyzer.runOnModule(M) | wrapper.runOnModule(M);
        return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
    }
};

} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK PassPluginLibraryInfo llvmGetPassPluginInfo() {
    return {
        LLVM_PLUGIN_API_VERSION,
        "WrapperPass",
        LLVM_VERSION_STRING,
        [](PassBuilder &PB) {
            PB.registerPipelineParsingCallback(
                [](StringRef Name, ModulePassManager &MPM,
                   ArrayRef<PassBuilder::PipelineElement>) {
                    if (Name == "WrapperPass") {
                        MPM.addPass(WrapperPluginPass());
                        return true;
                    }
                    return false;
                });
        }
    };
}
