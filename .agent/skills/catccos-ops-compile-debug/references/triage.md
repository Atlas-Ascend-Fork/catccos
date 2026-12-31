# 故障定位与恢复

### 从首个失败现象缩小范围

| 首个证据 | 下一次检查 | 什么能区分根因 |
|---|---|---|
| 编译器报模板或 unregistered op | C++ 对照候选 _device.h、子模块真实签名、SoC 宏；Python CATLASS 保存对应最小 IR 和 compiler 诊断 | 用相同工具链编译原样例；只改一处 dtype/布局再复现 |
| 首个错误来自 ACL/SHMEM 初始化，随后 heap 未初始化 | 记录两边 SoC、CANN、链接到的 SHMEM、rank/world、设备映射和首个非零状态 | `ldd <实际二进制>` 与安装的 version.info；各 rank 输出最后成功的初始化步骤 |
| 进程正常退出但输出全 0 | 检查 kernel launch、stream 完成、写回的是哪个 rank 的新文件 | 选非零确定性输入；记录输出字节数及 sentinel 是否被覆盖，单独核对 D2H/write |
| 第一次成功、第三轮开始挂住 | 检查槽位 reuse、最后一块的条件分支、全体 barrier 与超时 rank | 今次只改变通信轮数；从 1、2 调到 3，逐 rank 记录最后一个 ready/release 事件 |
| 数量对、顺序错，或只有一张卡错 | 以错误的首个 (rank,row,col) 反推源 rank、tile 坐标与实际 stride | 回放 rank 可区分输入；核对本地块和远端块的各一条地址轨迹 |
| 只在大 shape 或低精度失败 | 核对每级容量、变量位宽、字节/元素单位、累加与最终 cast 时机 | 对齐 case 与最小尾块 case 成对运行，记录最大误差、首错坐标、偏置和非有限值 |

### 从初始化到排空逐段取证

1. **版本和依赖。** 在实际运行环境从仓根保存 `git rev-parse HEAD`、`git submodule status 3rdparty/catlass 3rdparty/shmem`、编译器路径、CANN 版本及 Python 可执行文件。按选定环境加载 CANN 和同版本 SHMEM 的 `set_env.sh`。在 Linux 下对实际二进制、扩展和依赖库查 `ldd`，对照编译日志中的 include/lib 路径，排除旧安装抢先加载。保留原有动态库路径。
2. **启动边界。** 一次任务分配独立且所有 rank 一致的 bootstrap 地址、端口或作业标识。每个进程记录 rank、world、物理卡和可见卡内编号。核对可见设备是否已重映射。启用容器时在同一容器检查设备可见性、库和工作目录。发现某个 rank 未启动时先处理它，其他 rank 的等待通常是后果。
3. **日志。** 按下文的日志开关和阶段检查定位。在一次诊断子进程内用 `SHMEM_LOG_LEVEL=DEBUG SHMEM_LOG_TO_STDOUT=1` 启动，分别保存各 rank 的 stdout/stderr。从初始化前的第一处错误看 bootstrap、UID、通信用库、设备绑定和 heap 配额。挂起时为本次进程组设超时，保留最后完成的阶段，不影响其他任务。
4. **数据和时序。** 用固定 rank 标记输入。从首错坐标反算 `rank → stage → tile → 有效行列 → 字节偏移`。先记录本地计算输出，再查对称区发布前、远端读取后、最终归约后。对照 `(rank, logical_core, subcore, round, slot, peer, valid_extent, event)`。事件到达次数匹配仍可能有提前覆盖，需比较同槽首次复用的时序。
5. **设备侧诊断。** 在支持的 Ascend C 版本中用条件编译保护 dump，核对 host 申请大小、kernel 参数、InitDump 和同步后回收。限制到单核、单块、首尾轮，避免 dump 挤占待测缓冲。Python CATLASS 优先比较 IR、临时导出的有效块和最小通信测试。不要在仅部分核进入的调试分支内添加全体 barrier。
6. **复测。** 原 case、相邻边界和反复启动各跑一次。保留修复前后差异。若只在额外同步或日志开启时通过，继续查数据竞争。移除临时同步与 dump 后用正式版本重新跑矩阵。

### 初始化失败的分界点

以 `aclshmemi_sync_init failed → Memory Heap Not Initialized` 为例，在所有 rank 对齐下表的最后成功点。错误码以实际链接版本为准。

### 日志开关与检查顺序

- `SHMEM_LOG_LEVEL` 默认 ERROR，诊断可用 INFO 或 DEBUG。`SHMEM_LOG_TO_STDOUT=1` 时为各 rank 保存进程输出。文件模式可用 `SHMEM_LOG_PATH` 指向已有可写目录，默认路径是 `$HOME/shmem/log`。
- 对齐各 rank 的 PID 与时间，依次查 bootstrap 开始、网口与绑定地址、peer 连接、bootstrap 完成、运行时初始化、对称分配、kernel 完成与 finalize。保留每个 rank 的首错，其他 rank 的超时可能由首错引起。
- 互访数据异常且没有首错时，记录各 rank 每次对称分配的序号、字节数、对齐和释放顺序。逐项对比后，再用本地和单 peer 小例定位偏移或可见性。
- UID 自动选网失败时确认容器内实际可达网卡，用当前运行库支持的会话和网卡设置。DEFAULT 模式复用端口前确认前一实例已完成 finalize，或给独立进程组分配不同端口。控制面 rendezvous 和设备通信应分别验证。

| 现象 | 先查 | 最小区分实验 |
|---|---|---|
| 没有 SHMEM 日志 | 实际加载路径、日志级别、是否启用控制台 | 单次开启 DEBUG。若用文件，按 SHMEM_LOG_PATH 或 HOME 下 shmem/log 的 PID 和时间查本批文件 |
| 地址占用、连接超时或少 rank | 启动器、共享端点、控制通道、插件加载和可见设备 | 全组使用同一个新端点，只跑初始化和退出。勿让每个 rank 自选端口 |
| local size diffs | 各 rank 的 heap 字节、单位和初始化选项 | 打印归一化后的整数及每次申请顺序，变长消息按统一上限申请 |
| 初始化成功但首笔通信失败 | 源和目的是否对称、实际使用后端、DMA 能力和支持的 dtype | 双卡单向小块，先普通复制后 ADD，先单队列后多队列 |
| 小规模通过，大规模挂起 | 字节乘法、请求上限、队列回压和尾段事件 | 把消息切到限制值前、等于、后一单位，各跑一次并记录最后成功 chunk |

### 设备侧取证

仅在支持的调试构建中，沿对应 example 的 device 入口检查 dump 宏、编译参数、host 分配与 kernel 参数是否同时接通。以本仓 [Dispatch FFN Combine 的设备入口](../../../../examples/ascend950_dispatch_ffn_combine/ascend950_dispatch_ffn_combine_device.h) 为例，先从 `ENABLE_ASCENDC_DUMP` 下的 `InitDump` 追到调用方分配的 dump 缓冲区，再核对目标的编译选项、参数布局和缓冲容量。使用 `DumpTensor` 时只打印已完成写入、且落在已分配范围内的片段。Python CATLASS 优先通过最小 IR、独立通信测试和调试输出张量隔离。

1. 缩到能复现的最小 rank、tile 和轮数。限制某个 rank、核、轮、槽、前几个元素。标签携带步骤和来源。先算每条记录大小、总核数和调用次数，避免 dump 缓冲溢出。
2. 取四个断面。先看计算前输入与 stride，再看 FIX 后局部积，接着看远端搬入后且 UB 复用前的数据，最后看归约、cast 后结果。访问前确保对应 pipe 已完成。不要把调试用同步永久留在正式路径。
3. 若加打印就恢复，重点查事件提前发布、同槽覆盖、尾轮空任务与跨次状态。换成稀疏时间戳或每核独占进度字。删除打点后反复回放原失败版本与修复版，记录首个差异和剩余风险。
