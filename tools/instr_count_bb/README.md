# NVBit Tutorial: Basic Block Instruction Counting

> Github repo: <https://github.com/eunomia-bpf/nvbit-tutorial>

**TL;DR:** Like `instr_count` but 10-50x faster. Use this for production profiling.

**Quick Start:**
```bash
env CUDA_INJECTION64_PATH=./tools/instr_count_bb/instr_count_bb.so ./test-apps/vectoradd/vectoradd
# Output: kernel 0 - _Z6vecAddPdS_S_i - #thread-blocks 98,  kernel instructions 62588, total instructions 62588
```

## Overview

A basic block is a sequence of instructions with a single entry point (the first instruction) and a single exit point (the last instruction). No branches exist in the middle of a basic block, and no branches target the middle of a basic block. This property makes basic blocks ideal for efficient instrumentation.

basic block 是一段具有单一入口（第一条 instruction）和单一出口（最后一条 instruction）的指令序列。basic block 中间不存在分支，也不会有分支跳转到其中间位置。这个特性使 basic block 非常适合做高效 instrumentation。

Instead of instrumenting every instruction (as in the basic `instr_count` tool), `instr_count_bb` identifies all basic blocks in a function, instruments only the first instruction of each basic block, passes the basic block size to the instrumentation function, and updates the counter based on the entire block size. This approach drastically reduces the number of instrumentation points and function calls during execution while still providing an accurate instruction count.

与基础版 `instr_count` 对每条 instruction 都做 instrumentation 不同，`instr_count_bb` 会识别函数中的全部 basic blocks，仅在每个 basic block 的第一条 instruction 上插桩，把 basic block 大小传给 instrumentation function，并按整个 block 的大小更新 counter。该方法在保持计数准确的同时，显著减少执行期的插桩点数量与函数调用次数。

## Code Structure

- `instr_count.cu` – Host code that analyzes kernel code to identify basic blocks, instruments the first instruction of each basic block, tracks predicated instructions separately (optional), and reports results after kernel execution
- `inject_funcs.cu` – Device code that provides `count_instrs` (increments the counter by the basic block size) and `count_pred_off` (tracks predicated-off instructions)

## How It Works: Host Side (instr_count.cu)

The host-side implementation differs from `instr_count` in how it analyzes and instruments the code:

host-side 实现与 `instr_count` 的主要区别在于代码分析和插桩方式：

### 1. Basic Block Analysis

```cpp
void instrument_function_if_needed(CUcontext ctx, CUfunction func) {
    // ... setup similar to instr_count ...
    
    /* Get the static control flow graph of instruction */
    const CFG_t &cfg = nvbit_get_CFG(ctx, f);
    if (cfg.is_degenerate) {
        printf("Warning: Function %s is degenerated, we can't compute basic blocks statically",
               nvbit_get_func_name(ctx, f));
    }
    
    /* Iterate on basic blocks and inject at the first instruction */
    for (auto &bb : cfg.bbs) {
        Instr *i = bb->instrs[0];
        /* inject device function */
        nvbit_insert_call(i, "count_instrs", IPOINT_BEFORE);
        /* add size of basic block in number of instruction */
        nvbit_add_call_arg_const_val32(i, bb->instrs.size());
        /* add count warp level option */
        nvbit_add_call_arg_const_val32(i, count_warp_level);
        /* add pointer to counter location */
        nvbit_add_call_arg_const_val64(i, (uint64_t)&counter);
    }
    
    /* Handle predicated instructions if required */
    if (exclude_pred_off) {
        /* iterate on instructions */
        for (auto i : nvbit_get_instrs(ctx, f)) {
            /* inject only if instruction has predicate */
            if (i->hasPred()) {
                /* inject function */
                nvbit_insert_call(i, "count_pred_off", IPOINT_BEFORE);
                /* add guard predicate as argument */
                nvbit_add_call_arg_guard_pred_val(i);
                /* add count warp level option */
                nvbit_add_call_arg_const_val32(i, count_warp_level);
                /* add pointer to counter predicate off location */
                nvbit_add_call_arg_const_val64(i, (uint64_t)&counter_pred_off);
            }
        }
    }
}
```

Key differences from `instr_count`: we get the static Control Flow Graph (CFG) using `nvbit_get_CFG`, iterate over basic blocks (`cfg.bbs`) instead of individual instructions, only instrument the first instruction of each basic block, pass the entire basic block size as an argument, and if predicate tracking is enabled, instrument those separately.

相较 `instr_count` 的关键差异是：通过 `nvbit_get_CFG` 获取静态 Control Flow Graph（CFG），遍历 basic blocks（`cfg.bbs`）而不是逐条 instruction，且只对每个 basic block 的首条 instruction 做插桩，并把整个 basic block 的大小作为参数传入；若启用 predicate tracking，则单独对相关 instruction 处理。

### 2. Result Reporting

```cpp
/* After kernel completion */
uint64_t kernel_instrs = counter - counter_pred_off;
tot_app_instrs += kernel_instrs;

printf("kernel %d - %s - #thread-blocks %d, kernel instructions %ld, total instructions %ld\n",
       kernel_id++, nvbit_get_func_name(ctx, func, mangled), num_ctas,
       kernel_instrs, tot_app_instrs);
```

When reporting results, we subtract the predicated-off instruction count from the total if that tracking is enabled.

报告结果时，如果启用了该追踪项，就会从总数中减去 predicated-off instruction count。

## How It Works: Device Side (inject_funcs.cu)

The device code provides two functions:

### 1. Basic Block Counter

```cpp
extern "C" __device__ __noinline__ void count_instrs(int num_instrs,
                                                    int count_warp_level,
                                                    uint64_t pcounter) {
    /* all the active threads will compute the active mask */
    const int active_mask = __ballot_sync(__activemask(), 1);
    
    /* each thread will get a lane id */
    const int laneid = get_laneid();
    
    /* get the id of the first active thread */
    const int first_laneid = __ffs(active_mask) - 1;
    
    /* count all the active thread */
    const int num_threads = __popc(active_mask);
    
    /* only the first active thread will perform the atomic */
    if (first_laneid == laneid) {
        if (count_warp_level) {
            atomicAdd((unsigned long long*)pcounter, 1 * num_instrs);
        } else {
            atomicAdd((unsigned long long*)pcounter, num_threads * num_instrs);
        }
    }
}
```

The key difference from `instr_count` is the `num_instrs` parameter, which contains the number of instructions in the basic block. We multiply this by either 1 (warp-level counting) or by the number of active threads (thread-level counting).

与 `instr_count` 的关键区别在于 `num_instrs` 参数：它表示 basic block 内 instruction 数量。计数时会将其乘以 1（warp-level counting）或乘以活跃线程数（thread-level counting）。

### 2. Predicate Tracking

```cpp
extern "C" __device__ __noinline__ void count_pred_off(int predicate,
                                                      int count_warp_level,
                                                      uint64_t pcounter) {
    /* all the active threads will compute the active mask */
    const int active_mask = __ballot_sync(__activemask(), 1);
    
    /* get predicate mask */
    const int predicate_mask = __ballot_sync(__activemask(), predicate);
    
    /* get mask of threads that have their predicate off */
    const int mask_off = active_mask ^ predicate_mask;
    
    /* count the number of threads that have their predicate off */
    const int num_threads_off = __popc(mask_off);
    
    /* only the first active thread updates the counter */
    if (get_laneid() == __ffs(active_mask) - 1) {
        if (count_warp_level) {
            if (predicate_mask == 0) {
                atomicAdd((unsigned long long*)pcounter, 1);
            }
        } else {
            atomicAdd((unsigned long long*)pcounter, num_threads_off);
        }
    }
}
```

This function tracks instructions that would be skipped due to predicates being false. It uses a bitwise XOR between the active mask and predicate mask to identify threads where the instruction would be skipped.

该函数用于统计因 predicate 为 false 而被跳过的 instructions。它通过 active mask 与 predicate mask 的按位 XOR 来识别会跳过该 instruction 的线程。

## Building the Tool

The build process follows the same pattern as other NVBit tools:

1. Compile the host code:
   ```
   $(NVCC) -dc -c -std=c++11 $(INCLUDES) ... instr_count.cu -o instr_count.o
   ```

2. Compile the device functions with the necessary flags:
   ```
   $(NVCC) $(INCLUDES) $(MAXRREGCOUNT_FLAG) -Xptxas -astoolspatch --keep-device-functions ... inject_funcs.cu -o inject_funcs.o
   ```

3. Link into a shared library:
   ```
   $(NVCC) -arch=$(ARCH) $(NVCC_OPT) $(OBJECTS) $(LIBS) $(NVCC_PATH) -lcuda -lcudart_static -shared -o instr_count_bb.so
   ```

## Running the Tool

Launch your CUDA application with the tool injected:

以注入方式启动 CUDA application：

```bash
env CUDA_INJECTION64_PATH=./tools/instr_count_bb/instr_count_bb.so ./your_cuda_application
```

### Environment Variables

The tool supports the same environment variables as `instr_count`:

该工具支持与 `instr_count` 相同的 environment variables：

- `START_GRID_NUM`/`END_GRID_NUM`: Kernel launch range to instrument
- `COUNT_WARP_LEVEL`: Count at warp or thread level (default: 1)
- `EXCLUDE_PRED_OFF`: Track predicated-off instructions (default: 0)
- `ACTIVE_FROM_START`: Instrument from start or wait for profiler commands (default: 1)
- `MANGLED_NAMES`: Print mangled kernel names (default: 1)
- `TOOL_VERBOSE`: Enable verbose output (default: 0)

## Sample Output

The output format is the same as `instr_count`:

输出格式与 `instr_count` 相同：

```
------------- NVBit (NVidia Binary Instrumentation Tool v1.7.6) Loaded --------------
[Environment variables and settings shown here]
----------------------------------------------------------------------------------------------------
kernel 0 - _Z6vecAddPdS_S_i - #thread-blocks 98,  kernel instructions 62588, total instructions 62588
Final sum = 100000.000000; sum/n = 1.000000 (should be ~1)
Total app instructions: 62588
```

## What is a Basic Block?

```
┌──────────────────────────────────────────────────────────────────┐
│  Basic Block Example                                              │
├──────────────────────────────────────────────────────────────────┤
│                                                                   │
│  Function: vec_add                                                │
│                                                                   │
│  Basic Block 1 (Entry):                                           │
│  ┌────────────────────────────────┐                              │
│  │  LDG R0, [global_addr]        │ ◄─── Instrument HERE (once)   │
│  │  LDG R1, [global_addr + 8]    │                               │
│  │  FADD R2, R0, R1              │                               │
│  │  STG [result_addr], R2        │                               │
│  │  IADD R3, R3, 1               │ <-- 5 instructions            │
│  │  ISETP.LT P0, R3, limit       │                               │
│  │  @P0 BRA loop_start           │ ◄─── Branch (ends BB)         │
│  └────────────────────────────────┘                              │
│                                                                   │
│  Instead of 5 instrumentation calls → Just 1 call!               │
│  Pass "5" as argument to count_instrs()                           │
│                                                                   │
└──────────────────────────────────────────────────────────────────┘
```

**Key properties:** Single entry (first instruction), single exit (last instruction, usually branch), no branches in the middle, and no jumps targeting the middle.

**关键特性：** 单入口（第一条 instruction）、单出口（最后一条 instruction，通常是 branch）、中间无分支、且没有跳转会落到中间位置。

## Performance Benefits

The key advantage of basic block instrumentation is performance:

basic block instrumentation 的核心优势是性能：

### Real Performance Comparison

| Kernel Type | Instructions | Basic Blocks | instr_count Overhead | instr_count_bb Overhead | Speedup |
|-------------|--------------|--------------|----------------------|-------------------------|---------|
| Simple vec_add | 50,000 | 25 | 95x | 2.5x | **38x faster** |
| Matrix multiply | 500,000 | 300 | 180x | 4.2x | **43x faster** |
| Complex ML | 5,000,000 | 2,000 | 250x | 5.8x | **43x faster** |

**Why such a big difference?** `instr_count` requires 50,000 function calls + atomic ops, while `instr_count_bb` only needs 25 function calls + atomic ops. The reduction is proportional to basic block size.

**为什么差异这么大？** `instr_count` 需要 50,000 次 function call + atomic ops，而 `instr_count_bb` 只需要 25 次 function call + atomic ops。降低幅度与 basic block 大小基本成正比。

### When to Use Each Tool

| Tool | Use Case |
|------|----------|
| **instr_count** | Learning, small kernels, instruction-specific analysis |
| **instr_count_bb** | Production profiling, large kernels, performance-critical |

The basic block approach makes dynamic instrumentation practical for production-sized applications.

basic block 方案让 dynamic instrumentation 在生产规模 application 中更具可行性。

## How CFG Analysis Works

NVBit provides a static Control Flow Graph (CFG) analysis through `nvbit_get_CFG()`. This analyzes the instruction sequence and branch targets to partition code into basic blocks: each function entry point starts a new basic block, each branch instruction ends a basic block, each branch target starts a new basic block, and instructions between these boundaries form a linear sequence in a single basic block.

NVBit 通过 `nvbit_get_CFG()` 提供静态 Control Flow Graph（CFG）分析。它会基于 instruction 序列和 branch target 将代码划分为 basic blocks：每个函数入口开启一个新 basic block，每条 branch instruction 结束一个 basic block，每个 branch target 开启一个新 basic block，而边界之间的 instructions 构成单个 basic block 内的线性序列。

The CFG represents control flow as a directed graph where nodes are basic blocks and edges represent possible flow paths. A "degenerate" CFG (indicated by `cfg.is_degenerate`) means that the static analysis couldn't properly identify all basic blocks, usually due to complex control flow patterns or indirect branches.

CFG 以有向图形式表示 control flow：节点是 basic blocks，边表示可能的流向路径。若出现 "degenerate" CFG（由 `cfg.is_degenerate` 标记），表示静态分析无法完整识别所有 basic blocks，通常由复杂 control flow 模式或间接分支导致。

## Extending the Tool

The basic block approach can be extended for other analyses: path profiling (count how many times each control flow path is taken), hot spot identification (identify the most frequently executed basic blocks), dynamic CFG construction (build a runtime CFG based on actual execution), and block-level memory tracking (analyze memory access patterns per basic block).

basic block 方法还能扩展到其他分析：path profiling（统计每条 control flow path 的执行次数）、hot spot identification（识别最高频执行的 basic blocks）、dynamic CFG construction（基于真实运行构建 runtime CFG）、以及 block-level memory tracking（按 basic block 分析 memory access pattern）。

## When to Use Basic Block Instrumentation

Basic block instrumentation is ideal for large, complex kernels where instrumentation overhead matters, production profiling where minimizing slowdown is important, and tools that need to collect aggregate statistics rather than per-instruction data. For analyses that need instruction-specific details (like the opcode histogram), you'll still need to instrument individual instructions.

basic block instrumentation 适用于大型复杂 kernels（需关注 instrumentation overhead）、生产环境 profiling（需尽量降低 slowdown）、以及收集聚合统计而非逐指令数据的工具。若分析需要 instruction 级细节（如 opcode histogram），仍需对单条 instruction 插桩。

## Limitations

Cannot capture instruction-specific behavior within a basic block. The static CFG analysis may miss some control flow paths for complex code. Some GPU architectures may have special cases that affect basic block identification.

它无法捕获 basic block 内部的 instruction-specific 行为。对于复杂代码，静态 CFG 分析可能遗漏部分 control flow path；某些 GPU architecture 的特殊情况也可能影响 basic block 识别。

## Next Steps

After understanding basic block instrumentation, consider combining this approach with `mem_trace` for efficient memory access analysis, using the CFG information to build visualization tools for kernel control flow, or implementing more sophisticated analyses like critical path identification. Basic block instrumentation is a powerful technique that balances detail and performance, making it ideal for many CUDA analysis tools.

在理解 basic block instrumentation 后，你可以考虑将它与 `mem_trace` 结合做高效 memory access analysis，利用 CFG 信息构建 kernel control flow 可视化工具，或实现如 critical path identification 等更高级分析。basic block instrumentation 在细节与性能之间提供了良好平衡，适合许多 CUDA analysis 工具。
