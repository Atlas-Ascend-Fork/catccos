# Ascend C 构建与调试

## 1. 先定位参与构建的四个目录

| 目录 | 怎么确认 | 容易混淆的地方 |
|---|---|---|
| CATCCOS 工作树 | `git rev-parse --show-toplevel`，查 examples 和 include/catccos | Skill 可能从其他位置加载，目标源码与产物按本次工作树解析 |
| CANN | 用户指定的 set_env.sh 优先，在实际编译 shell 确认 ASCEND_HOME_PATH、编译器路径与版本 | 多版本共存时检查运行库是否来自同一套环境。不要因系统存在默认链接就覆盖已选版本 |
| SHMEM / CATLASS 源码 | `git submodule status 3rdparty/catlass 3rdparty/shmem`，对照 gitlink 与本地改动 | 前缀减号表示未初始化，加号表示检出版本不同。独立 SHMEM 仓可查文档，不能据此推断运行时版本 |
| SHMEM 安装与目标产物 | 检查 SHMEM_HOME_PATH、CMakeCache、真实 include 路径、二进制和动态依赖 | 安装头存在仍可能是另一架构的库。Python CATLASS 还需核对 Python 模块与 bitcode |

限定容器时，通过指定容器执行探测、落盘、编译、采集、清理和测试。每个新 shell 重新加载同一环境。以下为已有容器的调用模板，变量由 Phase 0 产生，工作目录须已存在。若用户指定远程，整个 docker 调用在目标连接上执行。传输可经标准输入送进容器，避免在宿主机建中转目录。仅本地任务直接在工作区执行适用步骤。

```bash
docker exec -i -w "$WORKDIR" -e CANN_SET_ENV="$CANN_SET_ENV" "$CONTAINER" bash -s <<'BASH'
source "$CANN_SET_ENV" || exit 1
git rev-parse HEAD
git submodule status 3rdparty/catlass 3rdparty/shmem
printf 'CANN=%s SHMEM=%s\n' "$ASCEND_HOME_PATH" "$SHMEM_HOME_PATH"
command -v cmake
command -v bisheng
BASH
```

### 环境复现与动态端点

在执行容器内记录实际工作树、CANN 脚本、SHMEM 源码与安装前缀、工具和 Python 位置。下列检查只打印路径与版本信息，不导出完整环境。

```bash
printf 'CANN=%s OPP=%s SHMEM=%s\n' "$ASCEND_HOME_PATH" "$ASCEND_OPP_PATH" "$SHMEM_HOME_PATH"
printf '%s\n' "$LD_LIBRARY_PATH" | tr ':' '\n'
command -v python3
python3 -c 'import sys,importlib.util as u; print(sys.executable); print(u.find_spec("shmem"))'
git submodule status 3rdparty/shmem 3rdparty/catlass
```

- 只在本次进程内加载匹配版本。查 `ldd`、RPATH 和实际 bootstrap 插件所在目录，避免把另一套 SHMEM 的 build/lib 无条件放到搜索路径最前。环境切换后重新配置关联的 CMake 缓存和 Python CATLASS 设备编译。
- 识别控制面。torchrun 的 MASTER_PORT 与算子另开的 TCP 端点应分开。若实际 UID 插件读取 `SHMEM_UID_SESSION_ID`，由外层为每批生成一次，所有 rank 使用同一值。若应用只接受 IPPORT 参数，传统一可达端点。每 rank 分别生成端口或 session 会造成分组不一致。
- 并发任务用独立 rendezvous 和产物目录。探测空闲端口后仍可能被抢占，若绑定失败，保留首错并整组换端点重启。不要停止无关进程或持久改写系统环境。

## 2. 建立一个可信的原例

核实 [setup.sh](../../../../examples/utils/setup.sh) 的行为。它可能初始化子模块、构建缺失的 SHMEM 并加载安装环境。核对目标架构和写入目录，保留已有修改。需要外部安装时先加载目标版本，检查 `$SHMEM_HOME_PATH/shmem/include/shmem.h`。切换架构时使用匹配的独立构建目录或重新配置目标依赖，避免跨架构复用旧缓存。

在仓根已加载目标 CANN 的 shell 中，以 [950 MMRS](../../../../examples/ascend950_matmul_reduce_scatter/scripts/build.sh) 为例。默认脚本可能重建输出目录，先检查写入范围并在独立运行目录保留日志。选择本任务可用设备。

```bash
set -o pipefail
LOG=$(mktemp -d)
bash examples/ascend950_matmul_reduce_scatter/scripts/build.sh 2>&1 | tee "$LOG/build.log" || exit 1
exe=build/bin/ascend950_matmul_reduce_scatter
test -x "$exe" || exit 1
source examples/utils/setup.sh -soc_type Ascend950 || exit 1
ldd "$exe" | tee "$LOG/linked.log"
timeout -k 30s 300s bash examples/ascend950_matmul_reduce_scatter/scripts/run.sh 0,1 2>&1 | tee "$LOG/run.log"
```

构建脚本以 a5 配置 CMake，再编译指定 target。新例检查父目录 add_subdirectory、SoC 条件、同名 target、device 源文件、include 与 link 依赖。独立依赖工程沿本仓 target 引入安装库，勿照搬 SHMEM 仓自己的 examples 构建参数。若目标被跳过，即使 CMake 成功也可能运行到旧二进制。记录目标路径、修改时间和摘要。

## 3. 启动与回收

- 每个进程只处理自己的 rank。外层为同批分配唯一 rendezvous 地址或 UID，所有 rank 收到同一值，逻辑 rank 映射到可见设备。并发批次隔离端口、输出、缓存和日志。
- 启动全部 rank 后按 PID 分别 wait 并保留返回值。一个无参数 wait 的状态不足以证明所有进程成功。超时后只处理本次任务进程，查失败 rank 的首错。复跑前核对端口和设备占用。
- 按 [故障手册](triage.md) 区分 init、分配、launch、同步和导出。检查每卡生成了新结果，最后执行独立 checker。示例脚本返回成功仍需查看实际数值结论。
