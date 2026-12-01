// Modified by Gemini 4 Neon on 2026-11-24, 2026-11-28, 2026-11-30
#ifndef DESC_BATCH_RESULT_INCLUDE
#define DESC_BATCH_RESULT_INCLUDE

layout (std430, set = DESC_BATCH_RESULT, binding = 0) buffer BatchResultData{
    uint[] completed;
} batch_result_data;

#ifdef DESC_BATCH_RESULT_ACTIVE_LIST
layout (std430, set = DESC_BATCH_RESULT, binding = 1) buffer ActiveQueueControl{
    uint mode;
    uint parity;
    uint in_count;
    uint out_count;
    uint reserved0;
    uint work_cursor;
    uint batch_size;
    uint done;
    uint total_batch_iters_lo;
    uint total_batch_iters_hi;
    uint subbatches_run;
    uint allowed_glitch;
    uint max_batch_size;
    uint persistent_groups;
    uint double_on_chain;
    uint auto_extend_hold;
    uint escaped_count;
    uint escaped_late_count;
    uint interior_count;
    uint hit_max_count;
} active_ctrl;

layout (std430, set = DESC_BATCH_RESULT, binding = 2) buffer ActiveQueueA{
    uint indices[];
} active_queue_a;

layout (std430, set = DESC_BATCH_RESULT, binding = 3) buffer ActiveQueueB{
    uint indices[];
} active_queue_b;

layout (std430, set = DESC_BATCH_RESULT, binding = 4) buffer IndirectDispatchBuf{
    uvec4 iterate_cmd;
    uvec4 reserved_cmd;
} indirect_dispatch;
#endif


#endif