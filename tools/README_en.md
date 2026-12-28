# AscendTimer Instrumentation Tool

A high-precision NPU instrumentation timing system based on the Huawei CANN `GetSystemCycle`, used to precisely measure the execution time of each AIC/AIV stage and automatically generate a pipeline visualization timeline.

## Contents

- [Quick Start](#quick-start)
- [Build and Run](#build-and-run)
- [Output File Description](#output-file-description)
- [Pipeline Visualization](#pipeline-visualization)
- [Timing Items and Two Modes](#timing-items-and-two-modes)
- [Adding New Timing Items](#adding-new-timing-items)
- [Kernel Integration Guide](#kernel-integration-guide)
- [File List](#file-list)

---

## Quick Start

```bash
# Taking the matmul_reduce_scatter sample as an example, execute in the repository root directory

# 1. Enable instrumentation at build time
bash examples/matmul_reduce_scatter/scripts/build.sh -DENABLE_TIMER=ON

# 2. Run the program; the parameter is a comma-separated device_list
#    After completion, output_timer/ is generated in the sample directory
bash examples/matmul_reduce_scatter/scripts/run.sh 0,1

# 3. Post-process to generate the visualization timeline
python3 tests/dynamic_tiling/utils/process.py examples/matmul_reduce_scatter/output_timer/ mmrs
```

Open the Chrome browser and visit `chrome://tracing`, then click Load to load the generated JSON file to view the pipeline arrangement.

---

## Build and Run

### Build Options

| Option | Description |
|------|------|
| `-DENABLE_TIMER=ON` | Enables instrumentation and adds `-DENABLE_TIMER --cce-aicore-block-local-init` |

When disabled (default OFF), all instrumentation code is compiled into no-ops through the `TIMER_BLOCK` macro, with zero overhead.

### Run Flow

After the program runs, it automatically performs:

1. `aclrtMalloc` allocates the timing buffer
2. The device side records cycles while the kernel executes
3. After `aclrtSynchronizeStream`, the Host side automatically copies the data and outputs the CSV
4. The CSV files are written to the `output_timer/` directory

---

## Output File Description

After the run, the following are generated under `output_timer/`:

```text
output_timer/
├── timer_rank_0.csv                        # Duration CSV: only duration(us) per core per item
├── timer_rank_1.csv
└── data/
    ├── timer_rank_0_timeline.csv           # Raw CSV: contains start_cycle, end_cycle, duration_us
    └── timer_rank_1_timeline.csv
```

### Duration CSV Format

```text
group_id,core_type,sub_group_id,KERNEL_TIMING_duration(us),AIC_0_duration(us),AIC_1_duration(us),AIV_0_duration(us),AIV_1_duration(us),AIC_IterCount,AIV_IterCount
0,AIC,0,1234.56,100.0,105.0,0,0,2,0
0,AIV,0,1234.56,0,0,95.0,98.0,0,2
0,AIV,1,1234.56,0,0,93.0,96.0,0,2
```

### Raw CSV Format

Compared with the Duration CSV, it has extra start_cycle and end_cycle columns, used by post-processing to generate the timeline:

```text
group_id,core_type,sub_group_id,KERNEL_TIMING_start_cycle,KERNEL_TIMING_end_cycle,KERNEL_TIMING_duration_us,AIC_0_start_cycle,AIC_0_end_cycle,AIC_0_duration_us,...
```

### Column Name Rules

| Timing item type | Column name format | Example |
|-----------|---------|------|
| Fixed item | `NAME_duration(us)` | `KERNEL_TIMING_duration(us)` |
| Dynamic item (Overwrite mode) | `NAME_iter_duration(us)` | `AIC_0_duration(us)`, `AIV_RS_1_duration(us)` |
| Dynamic item (Accumulate mode) | `NAME_duration(us)` | `SYNPIC_TIME_duration(us)` (no iteration suffix) |

---

## Pipeline Visualization

Use `process.py` to convert the Raw CSV into Chrome Tracing JSON, and visualize the pipeline arrangement in `chrome://tracing`.

### Usage

```bash
python3 process.py <output_dir> [op_name]
```

| Parameter | Description |
|------|------|
| `output_dir` | Path of the `output_timer/` directory, default `./output_timer/` |
| `op_name` | Operator name, used only for the `pid` of the generated JSON and the output file name |

### Timestamp Mode

`process.py` fully uses the real `start_cycle` / `end_cycle` in the Raw CSV to arrange the pipeline:

Arrangement rules:

- No longer infers `aic_first` / `aiv_first` from the operator name
- No longer forcibly aligns events of the same Step to the same barrier time
- First scans all positive `*_start_cycle` values in the Raw CSV, and takes the minimum as the 0 point
- Event time is converted to us by `(start_cycle - min_start_cycle) / 50`, preserving the real relative time offsets
- `dur` prefers the `duration_us` in the CSV, and falls back to the conversion of `end_cycle - start_cycle` when missing
- The tracks of the same `group_id` are fixed together, ordered top-down as `AIC`, `AIV_0`, `AIV_1`
- Tracks are sorted by `group_id` from small to large, that is, the three tracks of `group 0` are followed by the three tracks of `group 1`
- What is seen in Chrome Tracing is the real timestamp relationships collected, including natural overlaps, gaps, and waits
- `AIC` and `AIV` use fixed colors; `AIV_RS`, `AIV_AG`, and later-added `AIV_*` / `AIC_*` labels are assigned different colors by label name prefix

### Which Events Enter the Pipeline Arrangement

**All dynamic timing items starting with `AIC` or `AIV`** participate in the pipeline arrangement. For example:

| Timing item name | Participates in pipeline | Track |
|-----------|--------------|------|
| `AIC` | Yes | AIC track |
| `AIV` | Yes | AIV track |
| `AIV_RS` | Yes | AIV track (ReduceScatter stage) |
| `AIV_AG` | Yes | AIV track (AllGather stage) |
| `SYNPIC_TIME` | No | Does not start with AIC/AIV, appears only in CSV value columns |

Events such as `AIV`, `AIV_RS`, and `AIV_AG` on the same track are displayed according to their real `start_cycle`; if they overlap or wait on the device side, Chrome Tracing shows it directly. The `args` of events keep `group_id`, `core_type`, `sub_group_id`, `start_cycle`, `end_cycle`, and the label prefix, making it easy to trace back to the original CSV.

---

## Timing Items and Two Modes

### Fixed Items vs Dynamic Items

| Type | Characteristics | Purpose |
|------|------|------|
| Fixed item | Recorded only once during the whole kernel lifecycle | Total kernel duration |
| Dynamic item | Tik/Tok can be called multiple times per loop round, with the iteration number auto-incrementing | Loop stages such as AIC computation and AIV communication |

### Overwrite Mode (Default)

Each iteration is **recorded independently** into a different slot, and `TYPE_0`, `TYPE_1`, `TYPE_2`, ... appear in the CSV.

```cpp
// AIC stage: recorded independently for each loop
timer.Tik(AscendTimer::AIC);
// ... AIC work ...
timer.Tok<Overwrite>(AscendTimer::AIC);   // The default template parameter can be omitted
```

Output: `AIC_0=120us, AIC_1=115us, AIC_2=118us, ...`

### Accumulate Mode

The durations of all iterations are **accumulated** into the same slot, and the CSV has only one column `NAME` (no iteration suffix).

```cpp
// Communication wait duration: accumulates all iterations
timer.Tik(AscendTimer::SYNPIC_TIME);
// ... waiting ...
timer.Tok<Accumulate>(AscendTimer::SYNPIC_TIME);
```

Output: `SYNPIC_TIME=350us` (the sum of the wait times of all iterations)

**Applicable scenario**: You do not care about the independent duration of each iteration and only need the total duration. Saves storage space (occupies 1 slot instead of N).

### Comparison of the Two Modes

| | Overwrite | Accumulate |
|---|-----------|------------|
| Storage | Each iteration occupies 1 slot | All iterations share 1 slot |
| CSV column name | `TYPE_0`, `TYPE_1`, ... | `TYPE` (no suffix) |
| Pipeline visualization | Supported (arranged per iteration) | Does not participate in the pipeline arrangement |
| Applicable to | Stages whose per-iteration duration needs analysis | Statistical items that only need the total duration |

---

## Adding New Timing Items

### Step 1: Register in AscendTimer.hpp

Open `tools/AscendTimer.hpp` and add a line `X(YOUR_NAME)` at the end of the corresponding list:

**Fixed item** (once per whole run):
```cpp
#define ASCEND_TIMER_FIXED_LIST \
    X(KERNEL_TIMING_IDX)    \
    X(YOUR_FIXED_NAME)      \   // Newly added
    //Keep adding
```

**Dynamic item** (multiple times per iteration round):
```cpp
#define ASCEND_TIMER_DYNAMIC_LIST \
    X(AIC)    \
    X(AIV)    \
    X(AIV_RS) \
    X(AIV_AG) \
    X(YOUR_DYNAMIC_NAME) \   // Newly added
    //Keep adding
```

After adding, the enum values and CSV name mappings are generated automatically, and no other files need to be modified.

### Step 2: Use It in the Kernel

```cpp
// Fixed item
timer.Tik();                                         // Record the start point
// ... working code ...
timer.Tok<Overwrite>(AscendTimer::YOUR_FIXED_NAME);  // Record the end point

// Dynamic item (Overwrite mode)
timer.Tik(AscendTimer::YOUR_DYNAMIC_NAME);
// ... working code ...
timer.Tok<Overwrite>(AscendTimer::YOUR_DYNAMIC_NAME);

// Dynamic item (Accumulate mode)
timer.Tik(AscendTimer::YOUR_DYNAMIC_NAME);
// ... working code ...
timer.Tok<Accumulate>(AscendTimer::YOUR_DYNAMIC_NAME);
```

### Naming Conventions

| Rule | Description |
|------|------|
| Only letters/digits/underscores | Do not add commas or semicolons |
| Starts with `AIC` | The item enters the pipeline AIC track |
| Starts with `AIV` | The item enters the pipeline AIV track |
| Other prefixes | Appears only in CSV value columns, not participating in the pipeline arrangement |
| Fixed items need no prefix | Fixed items do not participate in the pipeline; the name is free |

### Precautions

- Each dynamic item supports at most **150 iterations** (`MAX_DYNAMIC_ITER`); the excess is discarded
- Each newly added dynamic item increases the storage per core by `MAX_DYNAMIC_ITER * 2 * sizeof(int64_t)` = 2400 Bytes
- The core count is obtained through the Ascend C platform interface `GetCoreNum()`; this value is equivalent to the original `BLOCK_NUM`, and the timer internally expands the storage rows by `AIC + 2*AIV`
- Instrumentation inserts `PipeBarrier<PIPE_ALL>()`, which affects the pipeline to some extent; disable `ENABLE_TIMER` for formal performance tests

---

## Kernel Integration Guide

### Standard Mode (Recommended)

Each kernel class only needs one `AscendTimerDevice timer` member:

```cpp
class MyKernel {
public:
    CATLASS_DEVICE MyKernel() {
    #ifdef ENABLE_TIMER
        __gm__ uint8_t* timer_buffer = GetTimerBuffer();
        if (timer_buffer != nullptr) {
            timer.Init(timer_buffer);
            timer.Tik();                     // Kernel start
        }
    #endif
    }

    CATLASS_DEVICE ~MyKernel() {
    #ifdef ENABLE_TIMER
        timer.Tok<Overwrite>(AscendTimer::KERNEL_TIMING_IDX);  // Kernel end
    #endif
    }

    // AIC path
    CATLASS_DEVICE void runAic(Params &params) {
        for (uint32_t i = 0; i < loops; ++i) {
    #ifdef ENABLE_TIMER
            timer.Tik(AscendTimer::AIC);
    #endif
            // ... AIC working code ...
    #ifdef ENABLE_TIMER
            timer.Tok<Overwrite>(AscendTimer::AIC);
    #endif
        }
    }

    // AIV path
    CATLASS_DEVICE void runAiv(Params &params) {
        for (uint32_t i = 0; i < loops; ++i) {
    #ifdef ENABLE_TIMER
            timer.Tik(AscendTimer::AIV);
    #endif
            // ... AIV working code ...
    #ifdef ENABLE_TIMER
            timer.Tok<Overwrite>(AscendTimer::AIV);
    #endif
        }
    }

private:
    // ... other members ...
#ifdef ENABLE_TIMER
    AscendTimerDevice timer;
#endif
};
```

### DeviceDGemm Side (Automatic)

`DeviceDGemm` has built-in instrumentation support, requiring no manual modification:

1. `Run()` automatically allocates the timer buffer and passes it to the kernel
2. After `aclrtSynchronizeStream`, `ExportTimerCsv()` is automatically called to output the CSV
3. The timer buffer is automatically freed with `aclrtFree` at destruction

---

## File List

| File | Purpose |
|------|------|
| `tools/AscendTimer.hpp` | Common definitions: enums, constants, macro switches, and the timing item registration entry |
| `tools/AscendTimer_device.hpp` | NPU device-side timer class `AscendTimerDevice` |
| `tools/AscendTimer_host.hpp` | Host side: data copy and CSV output |
| `tests/dynamic_tiling/utils/process.py` | Post-processing: CSV → Chrome Tracing JSON pipeline visualization |
| `include/catccos/dgemm/device/kernel_adapter.hpp` | Kernel launch adaptation: sets the timer buffer |
| `include/catccos/dgemm/device/device_dgemm.hpp` | Device-side wrapper: allocates/frees/exports timing data |
