# NVBit Tutorial: GPU-to-CPU Printing with mem_printf2

> Github repo: <https://github.com/eunomia-bpf/nvbit-tutorial>

**⚠️ Known Issue:** This tool has device function invocation issues in the current implementation. It's included as an educational example of GPU-to-CPU communication concepts.

**TL;DR:** Demonstrates sending printf-style messages from GPU to CPU. Educational tool showing inter-device communication patterns.

**Status:** Partially functional - channel communication works, but device function calls may fail. See main README FAQ for details.

## Comparison: NVBit Printf vs CUDA Printf

| Feature | NVBit mem_printf2 | CUDA printf |
|---------|-------------------|-------------|
| **Requires source code** | No (binary instrumentation) | Yes |
| **Can add to any binary** | Yes | No |
| **Selective instrumentation** | Yes (by kernel, instruction) | No |
| **Performance overhead** | High (50-200x) | Medium (5-20x) |
| **Setup complexity** | Complex (channel, threads) | Simple (builtin) |
| **Best for** | Learning, binary analysis | Normal development |

**When to use CUDA printf instead:**
```cuda
// If you have source code, just use this:
__global__ void kernel() {
    printf("Thread %d value %f\n", threadIdx.x, value);
}
```

**When NVBit printf is useful:**
- Analyzing third-party binaries without source
- Adding instrumentation to specific instructions
- Learning GPU-to-CPU communication patterns
- Research on binary instrumentation

## Overview

The `mem_printf2` tool provides a simplified printf-like functionality for GPU code. Traditional debugging methods like CPU-side printf or debuggers have limitations when working with GPU code: standard `printf` doesn't work in GPU code across all CUDA versions, CPU debuggers can't easily step through thousands of concurrent GPU threads, and adding instrumentation often requires modifying the original source code.

`mem_printf2` 工具为 GPU code 提供了简化版的 printf-like 功能。传统调试方式（如 CPU-side printf 或 debugger）在处理 GPU code 时存在限制：标准 `printf` 在不同 CUDA 版本下并不总能用于 GPU code，CPU debugger 也难以逐步调试成千上万并发 GPU threads，而且添加 instrumentation 往往需要修改原始 source code。

This tool addresses these issues by intercepting memory operations using NVBit, adding instrumentation to format and send custom messages back to the host, and processing these messages on the CPU side without modifying the original application.

该工具通过使用 NVBit 拦截 memory operations、注入用于格式化并发送自定义消息到 host 的 instrumentation，并在 CPU 侧处理这些消息，从而在不修改原始 application 的前提下解决这些问题。

## Code Structure

- `mem_trace.cu` – Host-side code that sets up a communication channel between GPU and CPU, instruments memory operations in CUDA kernels, and receives and prints messages from GPU code
- `inject_funcs.cu` – Device-side code that formats a message when a memory instruction executes and sends the message through the channel to the host

## How It Works: Communication Channel

At the core of this tool is the communication channel that allows data to flow from GPU to CPU:

```cpp
/* Channel used to communicate from GPU to CPU receiving thread */
#define CHANNEL_SIZE (1l << 20)
ChannelDev* channel_dev;
ChannelHost channel_host;
```

The channel has two components:
- `ChannelDev`: A device-side interface accessible from GPU code
- `ChannelHost`: A host-side interface that receives messages

该 channel 包含两个组件：
- `ChannelDev`：可由 GPU code 访问的 device-side interface
- `ChannelHost`：接收消息的 host-side interface

A dedicated host thread continuously polls this channel for new messages.

一个专用 host thread 会持续轮询该 channel 以获取新消息。

## How It Works: Host Side (mem_trace.cu)

Let's examine the key elements of the host-side implementation:

### 1. Context Initialization

```cpp
void init_context_state(CUcontext ctx) {
    CTXstate* ctx_state = ctx_state_map[ctx];
    ctx_state->recv_thread_done = false;
    
    /* Allocate channel device object in managed memory */
    cudaMallocManaged(&ctx_state->channel_dev, sizeof(ChannelDev));
    
    /* Initialize the channel host with a callback function */
    ctx_state->channel_host.init((int)ctx_state_map.size() - 1, CHANNEL_SIZE,
                               ctx_state->channel_dev, recv_thread_fun, ctx);
                               
    /* Register the receiver thread with NVBit */
    nvbit_set_tool_pthread(ctx_state->channel_host.get_thread());
}
```

When a CUDA context is created, we create a device channel in CUDA managed memory, initialize a host channel with a callback function, and start a receiver thread that processes messages.

当 CUDA context 创建时，我们会在 CUDA managed memory 中创建 device channel，使用 callback function 初始化 host channel，并启动一个处理消息的 receiver thread。

### 2. Instrumentation Logic

```cpp
void instrument_function_if_needed(CUcontext ctx, CUfunction func) {
    // ... standard NVBit setup ...
    
    /* Iterate on instructions */
    for (auto instr : instrs) {
        /* Skip non-memory or constant memory instructions */
        if (instr->getMemorySpace() == InstrType::MemorySpace::NONE ||
            instr->getMemorySpace() == InstrType::MemorySpace::CONSTANT) {
            continue;
        }
        
        /* Map opcode to ID for more compact representation */
        if (opcode_to_id_map.find(instr->getOpcode()) == opcode_to_id_map.end()) {
            int opcode_id = opcode_to_id_map.size();
            opcode_to_id_map[instr->getOpcode()] = opcode_id;
            id_to_opcode_map[opcode_id] = std::string(instr->getOpcode());
        }
        int opcode_id = opcode_to_id_map[instr->getOpcode()];
        
        /* Find memory operands */
        for (int i = 0; i < instr->getNumOperands(); i++) {
            const InstrType::operand_t* op = instr->getOperand(i);
            
            if (op->type == InstrType::OperandType::MREF) {
                /* Insert call to instrumentation function */
                nvbit_insert_call(instr, "instrument_mem", IPOINT_BEFORE);
                
                /* Add arguments */
                nvbit_add_call_arg_guard_pred_val(instr);  // predicate
                nvbit_add_call_arg_const_val32(instr, opcode_id);  // opcode ID
                nvbit_add_call_arg_mref_addr64(instr, 0);  // memory address
                nvbit_add_call_arg_launch_val64(instr, 0);  // grid launch ID
                nvbit_add_call_arg_const_val64(instr, (uint64_t)ctx_state->channel_dev);  // channel
            }
        }
    }
}
```

The key aspects of instrumentation: we filter for memory instructions, insert a call to `instrument_mem` for each memory instruction, and pass several arguments (the instruction's predicate, the opcode ID, the memory address, the grid launch ID, and a pointer to the communication channel).

instrumentation 的关键点是：筛选 memory instructions，为每条 memory instruction 插入对 `instrument_mem` 的调用，并传递多个参数（instruction 的 predicate、opcode ID、memory address、grid launch ID，以及 communication channel 的指针）。

### 3. Receiver Thread

```cpp
void* recv_thread_fun(void* args) {
    CUcontext ctx = (CUcontext)args;
    CTXstate* ctx_state = ctx_state_map[ctx];
    ChannelHost* ch_host = &ctx_state->channel_host;
    
    char* recv_buffer = (char*)malloc(CHANNEL_SIZE);
    
    while (!ctx_state->recv_thread_done) {
        /* Receive data from the channel */
        uint32_t num_recv_bytes = ch_host->recv(recv_buffer, CHANNEL_SIZE);
        
        if (num_recv_bytes > 0) {
            /* Simply print the received message */
            printf("PRINTF2: %s\n", recv_buffer);
        }
    }
    
    free(recv_buffer);
    ctx_state->recv_thread_done = false;
    return NULL;
}
```

The receiver thread continuously polls the channel for new data and simply prints the message when data is received. Unlike more complex tools, it doesn't need to parse a specific data structure.

receiver thread 会持续轮询 channel 获取新数据，并在收到数据时直接打印消息。与更复杂的工具不同，它不需要解析特定数据结构。

## How It Works: Device Side (inject_funcs.cu)

The device-side code formats and sends messages:

```cpp
extern "C" __device__ __noinline__ void instrument_mem(int pred, int opcode_id,
                                                      uint64_t addr,
                                                      uint64_t grid_launch_id,
                                                      uint64_t pchannel_dev) {
    /* If thread is predicated off, return */
    if (!pred) {
        return;
    }
    
    /* Format a simple message */
    char formatted_msg[] = "your formatted message\n";
    
    /* Could be replaced with sprintf-like functionality */
    // formatted_msg = your_sprintf("opcode: %d, addr %x\n", opcode_id, addr);
    
    /* Send the message through the channel */
    ((ChannelDev*)pchannel_dev)->push(formatted_msg, sizeof(formatted_msg));
}
```

Key aspects of the device function: we check if the thread is predicated (should execute), create a simple message (which could be customized), and push the message to the channel for transmission to the host.

该 device function 的关键点是：先检查 thread 是否被 predicated（即是否应执行），然后构造简单消息（可自定义），并将消息 push 到 channel 以传输到 host。

## Building the Tool

The build process follows the standard pattern for NVBit tools:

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
   $(NVCC) -arch=$(ARCH) $(NVCC_OPT) $(OBJECTS) $(LIBS) $(NVCC_PATH) -lcuda -lcudart_static -shared -o mem_printf2.so
   ```

## Running the Tool

Launch your CUDA application with the tool preloaded:

通过预加载该工具来启动 CUDA application：

```bash
env CUDA_INJECTION64_PATH=./tools/mem_printf2/mem_printf2.so ./test-apps/vectoradd/vectoradd
```

## Sample Output

The output is simply the messages pushed from the GPU:

输出内容就是从 GPU push 过来的消息：

```
PRINTF2: Memory address 0x7f1234567890 accessed by thread (0,0,5)
PRINTF2: Value loaded: 3.14159
PRINTF2: Entering branch at block (2,1,0)
```

## Extending the Tool for Real Debugging

While the example shows a simple fixed message, you can extend it for powerful debugging. Implement a GPU-side formatting function to include thread and block indices, memory addresses and values, variable values and state information, and execution paths and conditional branches. Modify the host-side code to only instrument specific functions or kernels, particular regions of interest, or instructions matching certain patterns. Add conditions in the device function to only print messages when specific values are encountered, errors or boundary conditions occur, or execution reaches particular code paths.

虽然示例只展示了固定消息，但你可以将其扩展为更强大的 debugging 工具。可以实现 GPU-side formatting function，输出 thread/block 索引、memory 地址和值、变量值与状态信息、执行路径与条件分支；也可以修改 host-side code，仅对特定 functions 或 kernels、特定关注区域、或匹配特定模式的 instructions 进行 instrumentation；还可在 device function 中增加条件，仅在出现特定数值、错误/边界条件或到达特定代码路径时打印消息。

## Applications

This simple printf-like functionality has numerous applications: debugging complex kernels (print internal state at key points), algorithm verification (trace execution paths and intermediate results), performance analysis (track memory access patterns and execution flow), and error detection (identify when and where invalid values appear).

这种简单的 printf-like 功能有很多应用场景：调试复杂 kernels（在关键点打印内部状态）、算法验证（跟踪执行路径和中间结果）、性能分析（追踪 memory access pattern 与执行流程）以及错误检测（定位无效值出现的时间与位置）。

## Advantages Over Traditional Methods

Compared to other debugging approaches, this tool offers several advantages: non-invasive (doesn't require modifying application source code), selective (can be applied to specific instructions), low overhead (minimal impact when not actively printing), and thread-specific (can identify which thread generated each message).

与其他 debugging 方法相比，该工具有多个优势：non-invasive（不需要修改 application source code）、selective（可针对特定 instructions 应用）、low overhead（在不主动打印时影响较小）、thread-specific（可识别每条消息由哪个 thread 产生）。

## Performance Considerations

While useful for debugging, consider these performance implications: channel congestion (too many messages can overflow the channel), execution overhead (each instrumented instruction takes longer), and memory overhead (large messages consume more bandwidth). For optimal use, be selective about which instructions trigger messages, keep messages concise, and consider filtering messages on the device side.

尽管它对 debugging 很有用，但需要考虑性能影响：channel congestion（消息过多可能导致 channel 溢出）、execution overhead（每条被 instrumented 的 instruction 执行更慢）以及 memory overhead（大消息消耗更多带宽）。为了更优使用，建议选择性触发消息、保持消息简洁，并考虑在 device side 先做过滤。

## Building Your Own Printf Tool

You can customize this tool for your specific needs: custom data structures (send structured data instead of text), advanced filtering (only report interesting events), integration with analysis (process messages for automatic analysis), and pattern detection (look for specific sequences of events).

你可以按自身需求定制该工具：custom data structures（发送结构化数据而非纯文本）、advanced filtering（仅上报关键事件）、integration with analysis（处理消息以便自动分析）、pattern detection（识别特定事件序列）。

## Next Steps

After mastering basic GPU-to-CPU communication with `mem_printf2`, consider implementing a more sophisticated printf with formatting support, creating a conditional debugging system that triggers on specific events, building a hybrid analysis tool that combines printf with other instrumentation, or developing a real-time visualization of GPU execution based on the messages. The ability to send messages from GPU to CPU opens up numerous possibilities for understanding and debugging GPU code that would otherwise be difficult to inspect.

在掌握 `mem_printf2` 的基础 GPU-to-CPU communication 后，你可以考虑实现支持 formatting 的更完整 printf、构建基于特定事件触发的 conditional debugging system、开发将 printf 与其他 instrumentation 结合的 hybrid analysis 工具，或基于消息流实现 GPU execution 的实时可视化。GPU 到 CPU 的消息传输能力为理解和调试原本难以观察的 GPU code 打开了很多可能性。
