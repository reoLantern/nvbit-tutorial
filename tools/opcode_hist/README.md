# NVBit Tutorial: Opcode Histogram

> Github repo: <https://github.com/eunomia-bpf/nvbit-tutorial>

**TL;DR:** Shows what types of instructions your kernels execute (loads, stores, math, etc.). Essential for understanding kernel behavior.

**Quick Start:**
```bash
env CUDA_INJECTION64_PATH=./tools/opcode_hist/opcode_hist.so ./test-apps/vectoradd/vectoradd
# Output shows instruction histogram:
#   DADD = 3125
#   EXIT = 6261
#   IMAD = 3136
#   LDG.E.64 = 6250
#   STG.E.64 = 3125
```

## Overview

The opcode histogram tool extends the basic concepts from the instruction counting example but adds the ability to categorize instructions by their opcode (operation code). This provides insight into which types of instructions dominate your kernel's execution, helping you focus optimization efforts.

opcode histogram 工具在 instruction counting 示例基础上做了扩展：可以按 opcode（operation code）对 instructions 分类统计。这样可以看出哪些指令类型主导了 kernel 执行，从而帮助你聚焦优化重点。

For example, you might discover:
- A high percentage of memory operations, suggesting memory-bound code
- Many type conversions, indicating potential data type mismatches
- Excessive synchronization instructions that could be optimized

例如，你可能会发现：
- memory operations 占比很高，说明代码可能 memory-bound
- 类型转换较多，提示可能存在数据类型不匹配
- synchronization instructions 过多，可能存在可优化空间

## Code Structure

- `opcode_hist.cu` – Host code that maps instruction opcodes to unique IDs, inserts instrumentation for each instruction, and aggregates and prints the histogram after kernel execution
- `inject_funcs.cu` – Device code that executes on the GPU for each instruction and updates histogram counters in managed memory

## How It Works: Host Side (opcode_hist.cu)

Let's examine the key elements of the host-side implementation:

### 1. Global Variables

```cpp
/* Histogram array updated by GPU threads */
#define MAX_OPCODES (16 * 1024)
__managed__ uint64_t histogram[MAX_OPCODES];

/* Map to translate opcode strings to numeric IDs */
std::map<std::string, int> instr_opcode_to_num_map;
```

The `histogram` array stores the count for each opcode type. It's declared as `__managed__` so it can be updated directly by GPU code. The map translates between opcode strings (like "MOV", "ADD", etc.) and numeric indices in the histogram.

`histogram` 数组用于存储每种 opcode 的计数。它声明为 `__managed__`，因此可由 GPU code 直接更新。map 则用于在 opcode 字符串（如 "MOV"、"ADD"）与 histogram 的数值索引之间做映射。

### 2. Instrumentation Logic

```cpp
void instrument_function_if_needed(CUcontext ctx, CUfunction func) {
    // ... similar to instr_count setup ...
    
    /* Iterate on all instructions */
    for (auto i : instrs) {
        /* Check if in target range */
        if (i->getIdx() < instr_begin_interval || i->getIdx() >= instr_end_interval) {
            continue;
        }
        
        /* Get the opcode string and map it to a numeric ID */
        std::string opcode = i->getOpcode();
        if (instr_opcode_to_num_map.find(opcode) == instr_opcode_to_num_map.end()) {
            size_t size = instr_opcode_to_num_map.size();
            instr_opcode_to_num_map[opcode] = size;
        }
        int instr_type = instr_opcode_to_num_map[opcode];
        
        /* Insert call to counting function */
        nvbit_insert_call(i, "count_instrs", IPOINT_BEFORE);
        
        /* Add arguments */
        nvbit_add_call_arg_guard_pred_val(i);  // predicate value
        nvbit_add_call_arg_const_val32(i, instr_type);  // opcode ID
        nvbit_add_call_arg_const_val32(i, count_warp_level);  // count mode
        nvbit_add_call_arg_const_val64(i, (uint64_t)histogram);  // histogram array
    }
}
```

The key differences from the basic instruction counter: we extract each instruction's opcode string using `i->getOpcode()`, maintain a map from opcode strings to numeric IDs, and pass the opcode ID to the device function, allowing it to update the correct histogram slot.

与基础 instruction counter 的关键差异是：通过 `i->getOpcode()` 提取每条 instruction 的 opcode 字符串，维护 opcode 字符串到数值 ID 的映射，并将 opcode ID 传给 device function，使其更新正确的 histogram 槽位。

### 3. Result Reporting

```cpp
/* After kernel completion */
uint64_t counter = 0;
for (auto a : instr_opcode_to_num_map) {
    if (histogram[a.second] != 0) {
        counter += histogram[a.second];
    }
}
tot_app_instrs += counter;
printf("kernel %d - %s - #thread-blocks %d, kernel instructions %ld, total instructions %ld\n",
       kernel_id++, nvbit_get_func_name(ctx, func), num_ctas, counter, tot_app_instrs);

/* Print non-zero histogram entries */
for (auto a : instr_opcode_to_num_map) {
    if (histogram[a.second] != 0) {
        printf("  %s = %ld\n", a.first.c_str(), histogram[a.second]);
    }
}
```

After kernel execution, we calculate the total instruction count by summing histogram entries, print overall statistics similar to the instruction counter, and iterate through the opcode map to print each non-zero histogram entry.

kernel 执行后，我们通过累加 histogram 项得到总 instruction count，打印与 instruction counter 类似的总体统计，并遍历 opcode map 输出每个非零 histogram 项。

## How It Works: Device Side (inject_funcs.cu)

The device function is similar to `instr_count` but updates the histogram instead:

```cpp
extern "C" __device__ __noinline__ void count_instrs(int predicate,
                                                    int instr_type,
                                                    int count_warp_level,
                                                    uint64_t p_hist) {
    /* Calculate active threads and predicates */
    const int active_mask = __ballot_sync(__activemask(), 1);
    const int predicate_mask = __ballot_sync(__activemask(), predicate);
    const int laneid = get_laneid();
    const int first_laneid = __ffs(active_mask) - 1;
    const int num_threads = __popc(predicate_mask);
    
    /* Only the first active thread updates the histogram */
    if (first_laneid == laneid) {
        uint64_t* hist = (uint64_t*)p_hist;
        if (count_warp_level) {
            /* Count once per warp */
            if (num_threads > 0)
                atomicAdd((unsigned long long*)&hist[instr_type], 1);
        } else {
            /* Count once per thread */
            atomicAdd((unsigned long long*)&hist[instr_type], num_threads);
        }
    }
}
```

Key differences from `instr_count`: we take an `instr_type` parameter that specifies which histogram bucket to update, update `hist[instr_type]` instead of a single counter, and support the same warp/thread-level counting options.

与 `instr_count` 的差异在于：这里使用 `instr_type` 参数指定要更新的 histogram bucket，更新的是 `hist[instr_type]` 而非单一 counter，并支持同样的 warp/thread-level 计数模式。

## Building the Tool

The build process is identical to the instruction counter tool:

1. Compile the host code:
   ```
   $(NVCC) -dc -c -std=c++11 $(INCLUDES) ... opcode_hist.cu -o opcode_hist.o
   ```

2. Compile the device function:
   ```
   $(NVCC) $(INCLUDES) $(MAXRREGCOUNT_FLAG) -Xptxas -astoolspatch --keep-device-functions ... inject_funcs.cu -o inject_funcs.o
   ```

3. Link into a shared library:
   ```
   $(NVCC) -arch=$(ARCH) $(NVCC_OPT) $(OBJECTS) $(LIBS) $(NVCC_PATH) -lcuda -lcudart_static -shared -o opcode_hist.so
   ```

## Running the Tool

Inject the tool into your CUDA application:

将该工具注入到你的 CUDA application：

```bash
env CUDA_INJECTION64_PATH=./tools/opcode_hist/opcode_hist.so ./your_cuda_application
```

### Environment Variables

The tool supports the same environment variables as `instr_count`:

该工具支持与 `instr_count` 相同的 environment variables：
- `INSTR_BEGIN`/`INSTR_END`: Instruction range to instrument
- `KERNEL_BEGIN`/`KERNEL_END`: Kernel launch range to instrument
- `COUNT_WARP_LEVEL`: Count at warp or thread level
- `EXCLUDE_PRED_OFF`: Skip predicated-off instructions
- `TOOL_VERBOSE`: Enable verbose output

## Sample Output

Here's an example of what the output might look like for a vector addition kernel:

以下是 vector addition kernel 的一个可能输出示例：

```
------------- NVBit (NVidia Binary Instrumentation Tool) Loaded --------------
[Environment variables and settings shown here]
----------------------------------------------------------------------------------------------------
kernel 0 - vecAdd(double*, double*, double*, int) - #thread-blocks 98, kernel instructions 50077, total instructions 50077
  LDG.E = 19600
  SHL = 4900
  IMAD = 9800
  MOV = 4900
  IADD3 = 2450
  STG.E = 9800
  DMUL = 9800
  S2R = 980
  ISETP.GE.AND = 980
  IMAD.MOV = 980
  EXIT = 98
  BRA = 98
```

This output tells us:
- The kernel executed a total of 50,077 instructions
- The most frequent operations were loads (`LDG.E`), stores (`STG.E`), and double-precision multiply (`DMUL`)
- There were relatively few branch instructions (`BRA`)

这个输出说明：
- kernel 总共执行了 50,077 条 instructions
- 最频繁的操作是 load（`LDG.E`）、store（`STG.E`）和 double-precision multiply（`DMUL`）
- branch instructions（`BRA`）相对较少

## Common SASS Opcodes Reference

### Memory Operations
| Opcode | Description | Optimization Hint |
|--------|-------------|-------------------|
| **LDG** | Load from global memory | Check coalescing with mem_trace |
| **STG** | Store to global memory | Minimize stores, batch writes |
| **LDS** | Load from shared memory | Watch for bank conflicts |
| **STS** | Store to shared memory | Use padding to avoid conflicts |
| **LDL** | Load from local memory | High count = register spilling! |
| **STL** | Store to local memory | Reduce register usage |

### Arithmetic Operations
| Opcode | Description | Optimization Hint |
|--------|-------------|-------------------|
| **FADD/DADD** | Float/Double addition | Normal |
| **FMUL/DMUL** | Float/Double multiplication | Normal |
| **FFMA/DFMA** | Fused multiply-add | Efficient, good to see |
| **IMAD** | Integer multiply-add | Common for indexing |
| **IADD3** | 3-input integer add | Addressing calculations |

### Control Flow
| Opcode | Description | Optimization Hint |
|--------|-------------|-------------------|
| **BRA** | Branch | High count = divergence risk |
| **SSY/SYNC** | Synchronization | Divergent control flow |
| **BAR** | Barrier synchronization | Expected in block sync |
| **EXIT** | Kernel exit | Should equal # of blocks |

### Data Movement
| Opcode | Description | Optimization Hint |
|--------|-------------|-------------------|
| **MOV** | Register move | Too many = inefficiency |
| **SHL/SHR** | Bit shifts | Normal for indexing |
| **SEL** | Select/conditional move | Used instead of branches |

## Interpreting Results for Optimization

### Example 1: Memory-Bound Kernel

```
LDG.E = 100,000
STG.E = 50,000
FADD = 10,000
FMUL = 10,000
```

**Analysis:** 75% memory ops, 25% compute. **Memory-bound.**

**分析：** 75% 是 memory ops，25% 是 compute。属于 **Memory-bound**。

**Optimization strategies:**
1. Check memory coalescing with `mem_trace`
2. Use shared memory to cache frequently accessed data
3. Increase arithmetic intensity (more compute per load)

**优化策略：**
1. 用 `mem_trace` 检查 memory coalescing
2. 使用 shared memory 缓存高频访问数据
3. 提高 arithmetic intensity（每次 load 做更多计算）

### Example 2: Compute-Bound Kernel

```
FFMA = 150,000
FADD = 50,000
FMUL = 50,000
LDG.E = 5,000
```

**Analysis:** 90% compute, 10% memory. **Compute-bound.**

**分析：** 90% compute，10% memory。属于 **Compute-bound**。

**Optimization strategies:**
1. Maximize occupancy to hide latency
2. Use faster math operations if precision allows
3. Look for vectorization opportunities (e.g., float4)

**优化策略：**
1. 提高 occupancy 以隐藏延迟
2. 在精度允许时使用更快的 math operations
3. 寻找向量化机会（如 float4）

### Example 3: Divergence Problem

```
BRA = 80,000
SSY = 40,000
SYNC = 40,000
(plus regular ops)
```

**Analysis:** Too many branches and sync points.

**分析：** branch 与 sync 点过多。

**Optimization strategies:**
1. Reduce branching in hot loops
2. Reorganize data to minimize divergence
3. Use predication (SEL) instead of branches

**优化策略：**
1. 减少热点循环中的分支
2. 重组数据以降低 divergence
3. 用 predication（SEL）替代分支

### Example 4: Register Pressure

```
LDL = 20,000  // Local memory loads
STL = 20,000  // Local memory stores
```

**Analysis:** Register spilling to local memory.

**分析：** 发生了寄存器溢出到 local memory。

**Optimization strategies:**
1. Reduce register usage per thread
2. Decrease occupancy (use more registers, fewer blocks)
3. Refactor to use fewer temporary variables

**优化策略：**
1. 降低每个线程的 register 使用量
2. 调整 occupancy（使用更多 registers、减少 blocks）
3. 重构代码以减少临时变量

## Analyzing the Histogram

Quick interpretation guide: **Memory Operations** (LDG, STG, LDS, STS) with high percentage indicate memory-bound code, optimize access patterns. **Compute Operations** (FADD, FMUL, FFMA, IMAD) with high percentage indicate compute-bound code, maximize occupancy. **Control Flow** (BRA, SYNC) with high counts indicate potential divergence issues. **Local Memory** (LDL, STL) with any count > 0 indicates register spilling, reduce register usage. **Data Movement** (MOV) with very high counts indicates compiler not optimizing well.

快速解读指南：**Memory Operations**（LDG、STG、LDS、STS）占比高通常表示 memory-bound，应优化访问模式；**Compute Operations**（FADD、FMUL、FFMA、IMAD）占比高通常表示 compute-bound，应最大化 occupancy；**Control Flow**（BRA、SYNC）计数高可能有 divergence 问题；**Local Memory**（LDL、STL）只要计数 > 0 往往表示 register spilling，应降低寄存器压力；**Data Movement**（MOV）计数异常高通常表示 compiler 优化不足。

## Extending the Tool

You can extend this tool in several ways: categorize by instruction type (group similar operations like all loads, all math, etc.), track instruction mix over time (record histogram at different points in execution), focus on hotspots (instrument only specific functions or code regions), or export data (write the histogram to a file for offline analysis).

该工具可从多个方向扩展：按 instruction type 分组统计（例如把所有 load、所有 math 操作聚类）、按时间跟踪 instruction mix（在不同执行阶段记录 histogram）、聚焦 hotspot（仅插桩特定 function 或代码区域）、或导出数据（将 histogram 写入文件做离线分析）。

## Performance Considerations

Like all instruction-level instrumentation, this tool adds overhead. For massive kernels, consider instrumenting a subset of instructions using `INSTR_BEGIN`/`INSTR_END`, sampling by only enabling instrumentation periodically, or using basic block instrumentation concepts (as in `instr_count_bb`) to reduce the number of instrumentation points.

与所有 instruction-level instrumentation 一样，该工具会带来 overhead。对于大型 kernel，建议用 `INSTR_BEGIN`/`INSTR_END` 只插桩部分 instructions，或采用周期性启用的采样方式，或借鉴 `instr_count_bb` 的 basic block instrumentation 思路减少插桩点数量。

## Next Steps

After understanding your kernel's instruction mix with `opcode_hist`, use `mem_trace` to examine memory access patterns for memory-bound kernels, try `mov_replace` to see how to replace specific instructions, or create a custom tool that focuses on the specific operations you want to optimize. The opcode histogram is one of the most useful analysis tools for initial CUDA kernel optimization, helping you focus your efforts where they'll have the most impact.

在通过 `opcode_hist` 理解 kernel instruction mix 后，你可以用 `mem_trace` 检查 memory-bound kernel 的 memory access pattern，尝试 `mov_replace` 了解如何替换特定 instructions，或创建聚焦目标操作的自定义工具。opcode histogram 是 CUDA kernel 初期优化中最有价值的分析工具之一，可帮助你把精力放在影响最大的部分。
