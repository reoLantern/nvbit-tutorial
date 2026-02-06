# NVBit Tutorial: Instruction Counting with CUDA Graphs Support

> Github repo: <https://github.com/eunomia-bpf/nvbit-tutorial>

**TL;DR:** Like `instr_count` but works with CUDA Graphs. Use this if your app uses cudaGraphLaunch, stream capture, or manual graph construction.

**Quick Start:**
```bash
env CUDA_INJECTION64_PATH=./tools/instr_count_cuda_graph/instr_count_cuda_graph.so ./test-apps/vectoradd/vectoradd
# Works with both traditional and graph-based launches
```

**What are CUDA Graphs?**
CUDA Graphs let you record sequences of kernel launches and replay them efficiently. Think of it like "recording a macro" of GPU operations for faster re-execution.

```cpp
// Traditional (works with regular instr_count)
for (int i = 0; i < 100; i++) {
    kernel<<<blocks, threads>>>();
}

// CUDA Graph (needs instr_count_cuda_graph)
cudaGraph_t graph;
cudaStreamBeginCapture(stream);
kernel<<<blocks, threads, 0, stream>>>();
cudaStreamEndCapture(stream, &graph);
for (int i = 0; i < 100; i++) {
    cudaGraphLaunch(graph, stream);  // Much faster!
}
```

## Overview

CUDA Graphs provide a way to define and optimize sequences of CUDA operations, improving performance by reducing launch overhead and enabling better scheduling. However, they present unique challenges for instrumentation tools: kernels can be launched directly or captured into a graph for later execution, the same graph can be executed multiple times with different inputs, and multiple kernels in a graph can execute concurrently.

CUDA Graphs 提供了定义并优化一系列 CUDA operations 的方式，可通过降低 launch overhead 与改进调度来提升性能。但它也给 instrumentation 工具带来独特挑战：kernel 既可以直接 launch，也可能先 capture 到 graph 再执行；同一个 graph 可以用不同输入反复执行；graph 内多个 kernels 还可能并发执行。

The `instr_count_cuda_graph` tool addresses these challenges by supporting both direct kernel launches and graph-based launches, tracking per-kernel instruction counts even for concurrent execution, synchronizing results after graph execution, and handling both manual graph construction and stream capture.

`instr_count_cuda_graph` 通过以下能力应对这些挑战：同时支持直接 kernel launch 与 graph-based launch；即使并发执行也能跟踪 per-kernel instruction count；在 graph 执行后完成结果同步；并同时处理 manual graph construction 与 stream capture。

## Code Structure

- `instr_count_cuda_graph.cu` – Host-side code that maps CUDA functions to instruction counters, handles different types of kernel launches, processes CUDA Graph API calls, and reports per-kernel instruction counts
- `inject_funcs.cu` – Device-side code that executes on the GPU for each instruction and updates per-kernel counters atomically

## CUDA Graphs Overview

Before diving into the implementation, understand the three main ways kernels can be launched with CUDA Graphs: standard kernel launch (the traditional `cudaLaunchKernel` or `cuLaunchKernel` approach), stream capture (capturing a sequence of operations executed on a stream into a graph), and manual graph construction (building a graph by explicitly adding kernel nodes). A complete instrumentation tool must handle all three scenarios.

在深入实现前，需要先理解 CUDA Graphs 下 kernel launch 的三种主要方式：standard kernel launch（传统 `cudaLaunchKernel` 或 `cuLaunchKernel`）、stream capture（把 stream 上执行的操作序列捕获成 graph）、manual graph construction（显式添加 kernel nodes 构建 graph）。完整的 instrumentation 工具必须覆盖这三类场景。

## How It Works: Host Side (instr_count_cuda_graph.cu)

Let's examine the key elements of the host-side implementation:

### 1. Per-Kernel Counter Management

```cpp
/* kernel id counter, maintained in system memory */
uint32_t kernel_id = 0;

/* total instruction counter, maintained in system memory */
uint64_t tot_app_instrs = 0;

/* per kernel instruction counter, updated by the GPU */
std::unordered_map<CUfunction, kernel_info> kernel_map;
__managed__ uint64_t kernel_counter[MAX_NUM_KERNEL];
```

Unlike the basic instruction counter which uses a single counter, this tool:
1. Maps each kernel function to a unique ID
2. Allocates a separate counter for each kernel in managed memory
3. Tracks up to `MAX_NUM_KERNEL` different kernels

与只用单个 counter 的基础 instruction counter 不同，该工具会：
1. 将每个 kernel function 映射到唯一 ID
2. 在 managed memory 中为每个 kernel 分配独立 counter
3. 最多跟踪 `MAX_NUM_KERNEL` 个不同 kernels

This approach allows multiple kernels to update their counters concurrently without interference.

这种设计可让多个 kernels 并发更新各自 counter 而互不干扰。

### 2. Kernel Launch Instrumentation

```cpp
void try_to_instrument(CUfunction f, CUcontext ctx) {
    /* skip encountered kernels */
    if (kernel_map.find(f) != kernel_map.end()) {
        return;
    }
    
    /* stop instrumenting kernels if we run out of kernel_counters */
    if (kernel_id >= MAX_NUM_KERNEL) {
        /* keep record of total number of launched kernels */
        kernel_id++;
        return;
    }
    
    /* Associate this kernel with a unique counter */
    kernel_map[f].kernel_id = kernel_id++;
    
    /* Instrument the function */
    instrument_function_if_needed(ctx, f);
    
    /* Control whether instrumentation is active */
    if (active_from_start) {
        if (kernel_map[f].kernel_id >= start_grid_num &&
            kernel_map[f].kernel_id < end_grid_num) {
            active_region = true;
        } else {
            active_region = false;
        }
    }

    if (active_region) {
        nvbit_enable_instrumented(ctx, f, true);
    } else {
        nvbit_enable_instrumented(ctx, f, false);
    }
}
```

This function is called for any kernel that's about to be launched or added to a graph. It checks if the kernel has already been seen and skips if it has, assigns a unique ID to the kernel and maps it to a counter, instruments the kernel code to count instructions, and enables or disables instrumentation based on configuration.

该函数会在 kernel 即将 launch 或被加入 graph 时调用。它会先检查 kernel 是否已处理过（若已处理则跳过），再为 kernel 分配唯一 ID 并映射到 counter，对 kernel code 进行 instruction counting 插桩，并根据配置启用或禁用 instrumentation。

### 3. CUDA Event Handling

```cpp
void nvbit_at_cuda_event(CUcontext ctx, int is_exit, nvbit_api_cuda_t cbid,
                         const char *name, void *params, CUresult *pStatus) {
    // ... lock mutex to prevent concurrent execution ...
    
    /* Handle different types of kernel launches and graph operations */
    switch (cbid) {
        case API_CUDA_cuLaunchKernel_ptsz:
        case API_CUDA_cuLaunchKernel:
        // ... other direct launch APIs ...
            {
                /* Extract kernel function and stream */
                CUfunction f = extract_function(params);
                CUstream hStream = extract_stream(params);
                
                if (!is_exit) {
                    /* Before launch: Instrument kernel */
                    try_to_instrument(f, ctx);
                } else {
                    /* Check if stream is capturing */
                    cudaStreamCaptureStatus streamStatus;
                    CUDA_SAFECALL(cudaStreamIsCapturing(hStream, &streamStatus));
                    
                    if (streamStatus != cudaStreamCaptureStatusActive) {
                        /* Regular launch: Wait for completion and print results */
                        CUDA_SAFECALL(cudaDeviceSynchronize());
                        print_kernel_stats(f, ctx, get_num_ctas(params));
                    } else {
                        /* Stream capture: Don't synchronize */
                        if (verbose >= 1) {
                            printf("kernel %s captured by cuda graph\n", 
                                   nvbit_get_func_name(ctx, f));
                        }
                    }
                }
            }
            break;
            
        case API_CUDA_cuGraphAddKernelNode:
            {
                /* Extract kernel from graph node */
                cuGraphAddKernelNode_params *p = (cuGraphAddKernelNode_params *)params;
                CUfunction f = p->nodeParams->func;
                
                if (!is_exit) {
                    /* Instrument kernel that's being added to graph */
                    try_to_instrument(f, ctx);
                }
            }
            break;
            
        case API_CUDA_cuGraphLaunch:
            {
                /* Handle graph launch completion */
                if (is_exit) {
                    cuGraphLaunch_params *p = (cuGraphLaunch_params *)params;
                    
                    /* Wait for all kernels in graph to complete */
                    CUDA_SAFECALL(cudaStreamSynchronize(p->hStream));
                    
                    /* Print results for all kernels in the graph */
                    for (const auto& kernel: kernel_map) {
                        print_kernel_stats(kernel.first, ctx, 0);
                    }
                }
            }
            break;
            
        // ... other cases ...
    }
}
```

This function handles all CUDA API calls related to kernel launches and graphs. For direct kernel launches (traditional launches), it instruments the kernel, waits for completion, and prints statistics. For stream capture, it detects if a kernel is being captured into a graph and skips synchronization. For graph node creation, it instruments kernels as they're added to graphs. For graph launch, after a graph executes, it synchronizes and prints statistics for all kernels.

该函数统一处理与 kernel launch 和 graph 相关的 CUDA API 调用。对于 direct kernel launch（传统方式），会插桩、等待完成并打印统计；对于 stream capture，会检测 kernel 是否正在被 capture 到 graph，并跳过同步；对于 graph node creation，会在 kernel 加入 graph 时完成插桩；对于 graph launch，会在 graph 执行后同步并打印全部 kernels 的统计。

### 4. Result Reporting

```cpp
void print_kernel_stats(CUfunction f, CUcontext ctx, int num_ctas) {
    /* Add this kernel's count to the total */
    tot_app_instrs += kernel_counter[kernel_map[f].kernel_id];
    
    /* Print statistics */
    printf(
        "\nkernel %d - %s - #thread-blocks %d,  kernel "
        "instructions %ld, total instructions %ld\n",
        kernel_map[f].kernel_id, nvbit_get_func_name(ctx, f, mangled), num_ctas,
        kernel_counter[kernel_map[f].kernel_id], tot_app_instrs);
    
    /* Reset counter for this kernel */
    kernel_counter[kernel_map[f].kernel_id] = 0;
}
```

After a kernel or graph completes, we retrieve the instruction count for the specific kernel, add it to the running total, print detailed statistics, and reset the kernel's counter for future executions.

在 kernel 或 graph 完成后，会读取对应 kernel 的 instruction count，累加到总计中，打印详细统计，并重置该 kernel 的 counter 以便后续执行继续统计。

## How It Works: Device Side (inject_funcs.cu)

The device function is similar to the basic instruction counter but operates on a specified counter:

```cpp
extern "C" __device__ __noinline__ void count_instrs(int predicate,
                                                    int count_warp_level,
                                                    uint64_t pcounter) {
    /* Calculate active and predicated threads */
    const int active_mask = __ballot_sync(__activemask(), 1);
    const int predicate_mask = __ballot_sync(__activemask(), predicate);
    const int laneid = get_laneid();
    const int first_laneid = __ffs(active_mask) - 1;
    const int num_threads = __popc(predicate_mask);
    
    /* Only the first active thread updates the counter */
    if (first_laneid == laneid) {
        if (count_warp_level) {
            /* Count at warp level if any thread is active */
            if (num_threads > 0) {
                atomicAdd((unsigned long long*)pcounter, 1);
            }
        } else {
            /* Count at thread level */
            atomicAdd((unsigned long long*)pcounter, num_threads);
        }
    }
}
```

Key aspects of this device function: it takes a pointer to a specific kernel's counter, counts instructions either at warp or thread level, and uses atomic operations to safely update the counter.

该 device function 的关键点是：接收特定 kernel counter 的指针，按 warp-level 或 thread-level 计数，并使用 atomic 操作安全更新 counter。

## Understanding CUDA Graphs Scenarios

The tool handles three distinct scenarios with CUDA Graphs:

该工具覆盖了 CUDA Graphs 的三类典型场景：

### 1. Traditional Kernel Launch

For kernels launched directly (not through graphs):
- Instrument the kernel before launch
- Synchronize after the kernel completes
- Read and print the instruction count
- Reset the counter

对直接 launch（非 graph）的 kernel：
- launch 前完成插桩
- kernel 完成后进行同步
- 读取并打印 instruction count
- 重置 counter

### 2. Stream Capture

When a kernel is launched during stream capture:
- Instrument the kernel but recognize it's not executing immediately
- Skip synchronization and counter reading
- Wait until the captured graph is launched later
- After graph launch, synchronize and read all counters

当 kernel 在 stream capture 期间被 launch：
- 仍会插桩，但要识别它不会立即执行
- 跳过同步与 counter 读取
- 等待后续 graph launch
- graph launch 后再同步并读取所有 counters

### 3. Manual Graph Construction

When a kernel is added to a graph manually:
- Instrument the kernel when it's added to the graph
- Don't take any action until the graph is launched
- After graph launch, synchronize and read all counters

当 kernel 通过手工方式加入 graph：
- 在加入 graph 时完成插桩
- 在 graph launch 前不做统计读取动作
- graph launch 后同步并读取所有 counters

## Building the Tool

The build process follows the standard pattern for NVBit tools:

1. Compile the host code:
   ```
   $(NVCC) -dc -c -std=c++11 $(INCLUDES) ... instr_count_cuda_graph.cu -o instr_count_cuda_graph.o
   ```

2. Compile the device function:
   ```
   $(NVCC) $(INCLUDES) $(MAXRREGCOUNT_FLAG) -Xptxas -astoolspatch --keep-device-functions ... inject_funcs.cu -o inject_funcs.o
   ```

3. Link into a shared library:
   ```
   $(NVCC) -arch=$(ARCH) $(NVCC_OPT) $(OBJECTS) $(LIBS) $(NVCC_PATH) -lcuda -lcudart_static -shared -o instr_count_cuda_graph.so
   ```

## Running the Tool

Launch your CUDA application with the tool preloaded:

通过预加载该工具来启动 CUDA application：

```bash
env CUDA_INJECTION64_PATH=./tools/instr_count_cuda_graph/instr_count_cuda_graph.so ./test-apps/vectoradd/vectoradd
```

### Environment Variables

The tool supports the same environment variables as the basic instruction counter:

该工具支持与基础 instruction counter 相同的 environment variables：

- `INSTR_BEGIN`/`INSTR_END`: Instruction range to instrument
- `START_GRID_NUM`/`END_GRID_NUM`: Kernel launch range to instrument
- `COUNT_WARP_LEVEL`: Count at warp or thread level (default: 1)
- `EXCLUDE_PRED_OFF`: Skip predicated-off instructions (default: 0)
- `ACTIVE_FROM_START`: Instrument from start or wait for profiler commands (default: 1)
- `MANGLED_NAMES`: Print mangled kernel names (default: 1)
- `TOOL_VERBOSE`: Enable verbose output (default: 0)

## Sample Output

Here's an example of what the output might look like for a CUDA Graphs application:

以下是 CUDA Graphs application 的一个可能输出示例：

```
------------- NVBit (NVidia Binary Instrumentation Tool) Loaded --------------
[Environment variables and settings shown here]
----------------------------------------------------------------------------------------------------
kernel 0 - matrixMultiply - #thread-blocks 128, kernel instructions 35840, total instructions 35840
kernel 1 - vectorAdd - #thread-blocks 256, kernel instructions 65536, total instructions 101376
kernel 2 - reduceSum - #thread-blocks 32, kernel instructions 15360, total instructions 116736
```

## Benefits for CUDA Graphs Applications

This tool provides several advantages for applications using CUDA Graphs: accurate profiling (get precise instruction counts even for graph-launched kernels), per-kernel breakdown (see which kernels in a graph consume the most instructions), repeated execution analysis (measure instructions across multiple graph executions), and optimization guidance (identify which kernels to focus on for performance improvement).

对于使用 CUDA Graphs 的应用，该工具有多个优势：accurate profiling（即使 graph-launched kernels 也可精确统计）、per-kernel breakdown（看清 graph 中哪些 kernel 消耗最多 instructions）、repeated execution analysis（衡量多次 graph 执行中的指令规模）、optimization guidance（定位应优先优化的 kernels）。

## Common CUDA Graphs Patterns

The tool helps you analyze several common CUDA Graphs usage patterns:

该工具可帮助分析多种常见 CUDA Graphs 使用模式：

### 1. Repetitive Execution

```cpp
// Create and capture a graph
cudaGraph_t graph;
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
kernel1<<<blocks, threads, 0, stream>>>(data);
kernel2<<<blocks, threads, 0, stream>>>(data);
cudaStreamEndCapture(stream, &graph);

// Create executable graph
cudaGraphExec_t graphExec;
cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);

// Execute multiple times
for (int i = 0; i < 100; i++) {
    cudaGraphLaunch(graphExec, stream);
}
```

The tool will report the instruction count after each graph execution.

工具会在每次 graph 执行后报告 instruction count。

### 2. Complex Dependencies

```cpp
cudaGraph_t graph;
cudaGraphCreate(&graph, 0);

// Add nodes manually
cudaGraphNode_t node1, node2, node3;
cudaGraphAddKernelNode(&node1, graph, NULL, 0, &nodeParams1);
cudaGraphAddKernelNode(&node2, graph, &node1, 1, &nodeParams2);
cudaGraphAddKernelNode(&node3, graph, &node2, 1, &nodeParams3);

// Launch graph
cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);
cudaGraphLaunch(graphExec, stream);
```

The tool instruments each kernel as it's added to the graph.

工具会在 kernel 被加入 graph 时完成对该 kernel 的插桩。

## Extension Ideas

This tool can be extended in several ways: graph structure analysis (identify relationships between nodes in a graph), memory profiling (track memory accesses for graph-launched kernels), optimization suggestions (recommend how to restructure graphs for better performance), and comparative analysis (compare instruction counts between graph and non-graph executions).

该工具可扩展的方向包括：graph structure analysis（识别 graph 中节点关系）、memory profiling（跟踪 graph-launched kernels 的 memory access）、optimization suggestions（给出 graph 重构建议以提升性能）、comparative analysis（对比 graph 与非 graph 执行的 instruction count）。

## CUDA Graphs Best Practices

Based on the insights from this tool, balance graph size (very large graphs may cause instrumentation overhead), be aware of counter limits (the `MAX_NUM_KERNEL` limit for unique kernels), understand synchronization (the tool needs to synchronize after graph execution, which may affect timing measurements), and maintain stream awareness (different streams may have different capturing states).

结合该工具给出的洞察，建议注意：平衡 graph size（过大 graph 可能带来 instrumentation overhead）、关注 counter 上限（唯一 kernel 数受 `MAX_NUM_KERNEL` 限制）、理解同步行为（工具在 graph 执行后需要同步，可能影响时序测量）、并保持 stream awareness（不同 stream 的 capture 状态可能不同）。

## Next Steps

After mastering instruction counting with CUDA Graphs, consider building more sophisticated analysis tools for graph-based applications, implementing graph structure visualization, creating a tool that compares performance between traditional launches and graph launches, or exploring how different graph structures affect instruction counts. CUDA Graphs support represents an important evolution in NVBit tools, enabling them to work with modern, high-performance CUDA programming patterns.

掌握 CUDA Graphs 下的 instruction counting 后，可以继续构建面向 graph-based application 的更复杂分析工具，实现 graph structure 可视化，创建对比传统 launch 与 graph launch 性能的工具，或研究不同 graph 结构对 instruction count 的影响。对 CUDA Graphs 的支持是 NVBit 工具能力的重要演进，使其能够适配现代高性能 CUDA 编程模式。
