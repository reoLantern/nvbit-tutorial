# NVBit Tutorial: Memory Tracing

> Github repo: <https://github.com/eunomia-bpf/nvbit-tutorial>

**TL;DR:** Captures every memory access (addresses, warp, CTA). Essential for finding coalescing issues and memory patterns. Very high overhead - use selectively!

**Quick Start:**
```bash
# Warning: High overhead! Instrument only first kernel
env START_GRID_NUM=0 END_GRID_NUM=1 \
  CUDA_INJECTION64_PATH=./tools/mem_trace/mem_trace.so ./test-apps/vectoradd/vectoradd > trace.txt
```

**Typical Output:**
```
MEMTRACE: CTX 0x... - grid_launch_id 0 - CTA 0,0,0 - warp 0 - LDG.E.64 -
  0x710c9b06ba00 0x710c9b06ba08 0x710c9b06ba10 ... (32 addresses, 8-byte stride)
```

## Overview

Understanding memory access patterns is crucial for optimizing GPU code. The `mem_trace` tool instruments all memory instructions in a CUDA kernel, captures the addresses accessed by each warp, collects contextual information (grid, block, warp IDs), sends this data efficiently from the GPU to the CPU, and prints or analyzes the memory trace. This enables developers to identify access patterns, detect coalescing issues, find memory divergence, and optimize data layouts.

理解 memory access pattern 对优化 GPU code 至关重要。`mem_trace` 工具会对 CUDA kernel 中所有 memory instructions 进行 instrumentation，捕获每个 warp 访问的地址，收集上下文信息（grid、block、warp ID），并将数据高效地从 GPU 传到 CPU，再对 memory trace 进行打印或分析。这使开发者能够识别访问模式、发现 coalescing 问题、定位 memory divergence，并优化数据布局。

## Code Structure

- `mem_trace.cu` – Host-side code that establishes a communication channel between GPU and CPU, identifies and instruments memory instructions, and processes and prints memory trace data
- `inject_funcs.cu` – Device-side code that captures memory addresses from all threads in a warp, packages the data with execution context, and sends the data through the channel to the host
- `common.h` – Shared structure definition for the `mem_access_t` struct used to transfer memory access data

## How It Works: Communication Channel

One of the key challenges in GPU instrumentation is getting data from the GPU back to the CPU efficiently. The `mem_trace` tool uses a custom communication channel implementation:

GPU instrumentation 的关键挑战之一是如何高效地把数据从 GPU 回传到 CPU。`mem_trace` 使用了自定义 communication channel 实现：

```cpp
/* Channel used to communicate from GPU to CPU receiving thread */
ChannelDev* channel_dev;
ChannelHost channel_host;
```

- `ChannelDev` is a device-side interface to push data
- `ChannelHost` is a host-side interface to receive data
- A dedicated host thread continuously polls for and processes messages

- `ChannelDev` 是 device-side 的数据 push 接口
- `ChannelHost` 是 host-side 的数据接收接口
- 一个专用 host thread 持续轮询并处理消息

## How It Works: Host Side (mem_trace.cu)

Let's explore the key elements of the host-side implementation:

下面看 host-side 实现的关键部分：

### 1. Initialization and Context Setup

```cpp
void init_context_state(CUcontext ctx) {
    CTXstate* ctx_state = ctx_state_map[ctx];
    ctx_state->recv_thread_done = RecvThreadState::WORKING;
    
    /* Allocate channel device object in managed memory */
    cudaMallocManaged(&ctx_state->channel_dev, sizeof(ChannelDev));
    
    /* Initialize the channel host with a callback function */
    ctx_state->channel_host.init((int)ctx_state_map.size() - 1, CHANNEL_SIZE,
                                ctx_state->channel_dev, recv_thread_fun, ctx);
                                
    /* Register the receiver thread with NVBit */
    nvbit_set_tool_pthread(ctx_state->channel_host.get_thread());
}
```

When a CUDA context is created, we create a device channel in CUDA managed memory, initialize a host channel with a callback function, and start a receiver thread that will process messages.

当 CUDA context 创建时，会在 CUDA managed memory 中创建 device channel，使用 callback function 初始化 host channel，并启动 receiver thread 处理消息。

### 2. Instrumentation Logic

```cpp
void instrument_function_if_needed(CUcontext ctx, CUfunction func) {
    // ... standard NVBit setup ...
    
    /* Iterate on all the static instructions in the function */
    for (auto instr : instrs) {
        /* Skip instructions that aren't memory operations or are constant memory */
        if (cnt < instr_begin_interval || cnt >= instr_end_interval ||
            instr->getMemorySpace() == InstrType::MemorySpace::NONE ||
            instr->getMemorySpace() == InstrType::MemorySpace::CONSTANT) {
            cnt++;
            continue;
        }
        
        /* Map the opcode to a numeric ID */
        if (opcode_to_id_map.find(instr->getOpcode()) == opcode_to_id_map.end()) {
            int opcode_id = opcode_to_id_map.size();
            opcode_to_id_map[instr->getOpcode()] = opcode_id;
            id_to_opcode_map[opcode_id] = std::string(instr->getOpcode());
        }
        int opcode_id = opcode_to_id_map[instr->getOpcode()];
        
        /* Find memory reference operands */
        int mref_idx = 0;
        for (int i = 0; i < instr->getNumOperands(); i++) {
            const InstrType::operand_t* op = instr->getOperand(i);
            
            if (op->type == InstrType::OperandType::MREF) {
                /* Insert call to instrumentation function */
                nvbit_insert_call(instr, "instrument_mem", IPOINT_BEFORE);
                
                /* Add arguments */
                nvbit_add_call_arg_guard_pred_val(instr);  // predicate
                nvbit_add_call_arg_const_val32(instr, opcode_id);  // opcode ID
                nvbit_add_call_arg_mref_addr64(instr, mref_idx);  // memory address
                nvbit_add_call_arg_launch_val64(instr, 0);  // grid launch ID (filled at launch)
                nvbit_add_call_arg_const_val64(instr, (uint64_t)ctx_state->channel_dev);  // channel
                
                mref_idx++;
            }
        }
        cnt++;
    }
}
```

The key aspects of the instrumentation: we filter for memory instructions (skipping non-memory and constant memory ops), map each opcode to a numeric ID for compact representation, and for each memory reference operand in an instruction, insert a call to `instrument_mem` and pass the predicate, opcode ID, memory address, grid ID, and channel pointer. The memory address is extracted with `nvbit_add_call_arg_mref_addr64`, and the grid launch ID is filled in at launch time with `nvbit_add_call_arg_launch_val64`.

instrumentation 的关键点是：先筛选 memory instructions（跳过非 memory 与 constant memory 操作），将 opcode 映射为数值 ID 以紧凑表示，然后针对 instruction 中每个 memory reference operand 插入对 `instrument_mem` 的调用，并传入 predicate、opcode ID、memory address、grid ID 与 channel pointer。memory address 通过 `nvbit_add_call_arg_mref_addr64` 提取，grid launch ID 在 launch 时通过 `nvbit_add_call_arg_launch_val64` 填充。

### 3. Receiver Thread

```cpp
void* recv_thread_fun(void* args) {
    CUcontext ctx = (CUcontext)args;
    CTXstate* ctx_state = ctx_state_map[ctx];
    ChannelHost* ch_host = &ctx_state->channel_host;
    
    char* recv_buffer = (char*)malloc(CHANNEL_SIZE);
    
    while (ctx_state->recv_thread_done == RecvThreadState::WORKING) {
        /* Receive data from the channel */
        uint32_t num_recv_bytes = ch_host->recv(recv_buffer, CHANNEL_SIZE);
        
        if (num_recv_bytes > 0) {
            uint32_t num_processed_bytes = 0;
            while (num_processed_bytes < num_recv_bytes) {
                /* Cast the received data to our structure */
                mem_access_t* ma = (mem_access_t*)&recv_buffer[num_processed_bytes];
                
                /* Format and print the memory access information */
                std::stringstream ss;
                ss << "CTX " << HEX(ctx) << " - grid_launch_id "
                   << ma->grid_launch_id << " - CTA " << ma->cta_id_x << ","
                   << ma->cta_id_y << "," << ma->cta_id_z << " - warp "
                   << ma->warp_id << " - " << id_to_opcode_map[ma->opcode_id]
                   << " - ";
                
                for (int i = 0; i < 32; i++) {
                    ss << HEX(ma->addrs[i]) << " ";
                }
                
                printf("MEMTRACE: %s\n", ss.str().c_str());
                num_processed_bytes += sizeof(mem_access_t);
            }
        }
    }
    
    free(recv_buffer);
    ctx_state->recv_thread_done = RecvThreadState::FINISHED;
    return NULL;
}
```

The receiver thread continuously polls the channel for new data, processes received bytes in chunks of `mem_access_t` structures, formats and prints information about each memory access, and continues until signaled to stop.

receiver thread 会持续轮询 channel 获取新数据，将接收字节按 `mem_access_t` 结构分块处理，格式化并打印每次 memory access 信息，直到收到停止信号。

## How It Works: Device Side (inject_funcs.cu)

The device-side code captures memory access information:

```cpp
extern "C" __device__ __noinline__ void instrument_mem(int pred, int opcode_id,
                                                      uint64_t addr,
                                                      uint64_t grid_launch_id,
                                                      uint64_t pchannel_dev) {
    /* If thread is predicated off, return */
    if (!pred) {
        return;
    }
    
    /* Get active threads in the warp */
    int active_mask = __ballot_sync(__activemask(), 1);
    const int laneid = get_laneid();
    const int first_laneid = __ffs(active_mask) - 1;
    
    /* Create a memory access record */
    mem_access_t ma;
    
    /* Collect memory addresses from all threads using warp vote */
    for (int i = 0; i < 32; i++) {
        ma.addrs[i] = __shfl_sync(active_mask, addr, i);
    }
    
    /* Fill in execution context */
    int4 cta = get_ctaid();
    ma.grid_launch_id = grid_launch_id;
    ma.cta_id_x = cta.x;
    ma.cta_id_y = cta.y;
    ma.cta_id_z = cta.z;
    ma.warp_id = get_warpid();
    ma.opcode_id = opcode_id;
    
    /* Only the first active thread pushes data to the channel */
    if (first_laneid == laneid) {
        ChannelDev* channel_dev = (ChannelDev*)pchannel_dev;
        channel_dev->push(&ma, sizeof(mem_access_t));
    }
}
```

Key aspects of the device function: we check if the thread is predicated (should execute) and use warp-level functions to identify active threads with `__ballot_sync` and collect addresses from all threads with `__shfl_sync`. We capture execution context (grid, CTA, warp IDs), only one thread per warp pushes data to avoid duplicates, and we use the channel to send the data to the host.

该 device function 的关键点包括：检查线程是否被 predicated（是否应执行），并使用 warp-level 函数 `__ballot_sync` 识别活跃线程、`__shfl_sync` 收集所有线程地址；同时记录执行上下文（grid、CTA、warp ID），并仅由每个 warp 的一个线程 push 数据以避免重复，最后通过 channel 将数据发送到 host。

## The Memory Access Structure (common.h)

The shared structure definition:

```cpp
typedef struct {
    uint64_t grid_launch_id;
    int cta_id_x;
    int cta_id_y;
    int cta_id_z;
    int warp_id;
    int opcode_id;
    uint64_t addrs[32];
} mem_access_t;
```

This compact structure captures which kernel invocation (grid_launch_id), which thread block (CTA coordinates), which warp within the block, what type of memory instruction (opcode_id), and the memory addresses accessed by all 32 threads in the warp.

这个紧凑结构记录了：所属 kernel invocation（grid_launch_id）、thread block（CTA 坐标）、block 内 warp 编号、memory instruction 类型（opcode_id），以及该 warp 中 32 个线程访问的 memory 地址。

## Building the Tool

The build process follows the same pattern as other NVBit tools:

1. Compile the host code:
   ```
   $(NVCC) -dc -c -std=c++11 $(INCLUDES) ... mem_trace.cu -o mem_trace.o
   ```

2. Compile the device function:
   ```
   $(NVCC) $(INCLUDES) $(MAXRREGCOUNT_FLAG) -Xptxas -astoolspatch --keep-device-functions ... inject_funcs.cu -o inject_funcs.o
   ```

3. Link into a shared library:
   ```
   $(NVCC) -arch=$(ARCH) $(NVCC_OPT) $(OBJECTS) $(LIBS) $(NVCC_PATH) -lcuda -lcudart_static -shared -o mem_trace.so
   ```

## Running the Tool

Launch your CUDA application with the tool injected:

以注入方式启动 CUDA application：

```bash
env CUDA_INJECTION64_PATH=./tools/mem_trace/mem_trace.so ./your_cuda_application
```

### Environment Variables

The tool supports these environment variables:

该工具支持以下 environment variables：

- `INSTR_BEGIN`/`INSTR_END`: Instruction range to instrument
- `TOOL_VERBOSE`: Enable verbose output

## Sample Output

Here's an example of what the output looks like:

以下是输出示例：

```
MEMTRACE: CTX 0x00006403c12bdf10 - grid_launch_id 0 - CTA 53,0,0 - warp 26 - LDG.E.64 - 0x0000710c9b06ba00 0x0000710c9b06ba08 0x0000710c9b06ba10 0x0000710c9b06ba18 0x0000710c9b06ba20 0x0000710c9b06ba28 0x0000710c9b06ba30 0x0000710c9b06ba38 0x0000710c9b06ba40 0x0000710c9b06ba48 0x0000710c9b06ba50 0x0000710c9b06ba58 0x0000710c9b06ba60 0x0000710c9b06ba68 0x0000710c9b06ba70 0x0000710c9b06ba78 0x0000710c9b06ba80 0x0000710c9b06ba88 0x0000710c9b06ba90 0x0000710c9b06ba98 0x0000710c9b06baa0 0x0000710c9b06baa8 0x0000710c9b06bab0 0x0000710c9b06bab8 0x0000710c9b06bac0 0x0000710c9b06bac8 0x0000710c9b06bad0 0x0000710c9b06bad8 0x0000710c9b06bae0 0x0000710c9b06bae8 0x0000710c9b06baf0 0x0000710c9b06baf8
```

Each line represents one memory instruction executed by one warp and contains:
- Context information (CTX, grid_launch_id, CTA coordinates, warp_id)
- The operation type (LDG.E = global memory load)
- 32 memory addresses (one per thread in the warp)

每一行表示“一个 warp 执行的一条 memory instruction”，包含：
- 上下文信息（CTX、grid_launch_id、CTA 坐标、warp_id）
- 操作类型（LDG.E = global memory load）
- 32 个 memory 地址（warp 内每个线程一个）

## Analyzing Memory Access Patterns

The memory trace output can help identify several common performance issues:

memory trace 输出可用于识别多种常见性能问题：

### 1. Memory Coalescing

In the example above, the addresses form a contiguous sequence with 8-byte strides, indicating good coalescing. Poor coalescing would show scattered addresses that require multiple memory transactions.

在上述示例中，地址是以 8-byte 步长连续递增，说明 coalescing 较好。若 coalescing 较差，通常会看到离散地址并触发更多 memory transactions。

### 2. Memory Divergence

Look for patterns where threads in the same warp access very different memory regions. This causes serialized memory accesses, reducing performance.

可以观察同一 warp 内线程是否访问差异很大的 memory region；这通常会导致 memory access 串行化并降低性能。

### 3. Bank Conflicts

For shared memory operations, check if addresses map to the same bank, which would cause serialization.

对于 shared memory 操作，可检查地址是否映射到同一 bank，这会导致串行化。

### 4. Access Patterns

Analyze whether accesses follow sequential, strided, or random patterns, which helps optimize data layouts.

分析访问是 sequential、strided 还是 random，有助于优化数据布局。

## Performance Considerations

Memory tracing has significant overhead due to the additional function calls for every memory instruction, the collection and communication of addresses, and the processing and printing of trace data. For large applications, consider limiting instrumentation to specific kernels or instructions, sampling memory accesses instead of capturing all of them, or post-processing the trace to focus on patterns rather than individual accesses.

memory tracing 的 overhead 很高，原因包括：每条 memory instruction 的额外 function call、地址数据收集与通信、trace 数据处理与打印。对于大型应用，建议仅对特定 kernel 或 instruction 插桩、使用采样而非全量采集，或在后处理阶段聚焦模式而不是逐条访问。

## Channel Implementation

The `mem_trace` tool uses a custom channel implementation to efficiently transfer data from GPU to CPU. It uses a producer-consumer model (GPU threads produce data, and a CPU thread consumes it), a ring buffer (circular buffer with atomic operations for synchronization), batched communication (data is transferred in batches to amortize overhead), and asynchronous processing (the receiving thread runs concurrently with kernel execution). This approach is much more efficient than using GPU printf or cudaMemcpy for each memory access.

`mem_trace` 使用自定义 channel 以高效完成 GPU 到 CPU 的数据传输。其核心包括 producer-consumer model（GPU threads 生产数据、CPU thread 消费数据）、ring buffer（通过 atomic 操作同步的循环缓冲区）、batched communication（批量传输摊薄 overhead）和 asynchronous processing（接收线程与 kernel 并发运行）。该方案相比每次 memory access 都用 GPU printf 或 cudaMemcpy 要高效得多。

## CUDA Graphs Support

The tool includes special handling for CUDA graphs, which are a way to record and replay sequences of CUDA operations: stream capture (detects if a kernel is being captured rather than executed), graph node tracking (instruments kernels added to graphs manually), and graph launch (synchronizes and flushes the channel after graph execution). This ensures the tool works correctly with modern CUDA applications that use the graphs API.

该工具还对 CUDA graphs 做了专门处理。CUDA graphs 用于记录并重放一组 CUDA 操作；这里包括 stream capture（检测 kernel 是被 capture 还是直接执行）、graph node tracking（对手动加入 graph 的 kernels 进行插桩）以及 graph launch（graph 执行后同步并 flush channel）。这可确保工具在使用 graphs API 的现代 CUDA application 中正常工作。

## Extending the Tool

You can extend this tool in several ways: custom analysis (modify the receiver to analyze patterns instead of just printing), selective instrumentation (add filters to focus on specific memory operations), visualization (output the trace in a format suitable for visual analysis tools), and memory hierarchy analysis (add tracking of cache behavior or memory hierarchy effects).

你可以从多个方向扩展该工具：custom analysis（修改 receiver，使其分析模式而不只打印）、selective instrumentation（增加过滤器聚焦特定 memory operation）、visualization（输出适配可视化分析工具的格式）、memory hierarchy analysis（增加 cache 行为或 memory hierarchy 效应追踪）。

## Next Steps

After capturing memory traces, consider using tools like `nvvp` or `nsight-compute` to correlate with hardware performance counters, implementing data layout transformations based on identified access patterns, creating a custom visualization tool to better understand complex access patterns, or combining with instruction mix analysis from `opcode_hist` for a complete performance picture. Memory access patterns are often the key to GPU performance optimization, and this tool provides the visibility needed to understand and improve them.

完成 memory trace 采集后，你可以考虑用 `nvvp` 或 `nsight-compute` 与硬件性能计数器做关联，基于识别到的访问模式实施数据布局变换，构建自定义可视化工具理解复杂访问模式，或结合 `opcode_hist` 的 instruction mix analysis 获得更完整的性能画像。memory access pattern 往往是 GPU 性能优化的关键，而该工具提供了理解并改进它们所需的可见性。
