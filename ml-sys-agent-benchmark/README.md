# ML Systems Agent Benchmark

面向 ML 系统工程与小规模研究任务的 Agent 评测与方法论实验框架（基于 **Inspect AI** 与隔离 GPU 容器）。本仓库旨在建立一套**零泄漏、可复现、成本透明且统计严谨**的探索性研究闭环，用于评估 Harness 机制、模型能力与计算预算策略在真实 ML 工程/研究任务上的表现与权衡。

> **研究定位声明：** 第一阶段任务集规模为 $N = 16$（按 `Tier-1 : Tier-2 : Tier-3 = 6 : 6 : 4` 分层，单卡实验环境），适合作为探索性研究与机制对照闭环，**不用于宣称普遍的模型能力排行榜**。

---

## 一、仓库目录概览

```text
ml-sys-agent-benchmark/
├── Dockerfile                          # 离线 GPU 容器镜像 (CUDA 12.4.1-devel + PyTorch 2.5.1 + Triton 3.1.0)
├── compose.yaml                        # 单卡独占、断网 (network_mode: none)、8GB 独立 /dev/shm 沙箱编排
├── pyproject.toml                      # 宿主机包声明与依赖清单
├── Makefile                            # 串联环境预检、资产自检、W1-W4 评测与统计绘图的编排入口
├── solvers/
│   ├── pvr_harness.py                  # Week 2: 参数化 H0_Baseline / H1_Plan_Only / H2_Full_PVR
│   └── budgeted_pvr_harness.py         # Week 3: 零泄漏探针 + 单轮预算切片 + 三级动态预算/熔断控制器
├── scorers/
│   └── ml_sys_scorer.py                # 哈希防篡改 + 随机目录注入隐藏评测 + 三维布尔归因锚点
├── tasks/
│   ├── sandbox_check.py                # 零大模型调用 (mockllm/model) 的 6 项沙箱与 GPU 预检任务
│   └── ml_sys_suite.py                 # T01-T16 任务注册表与 workspace Git 快照初始化
├── scripts/
│   ├── build_benchmark_assets.py       # T01 / T03 / T05 / T06 资产构造与双重不变量自检
│   ├── tier12_remaining_builders.py    # T02 / T04 / T07 / T09 资产构造与自检
│   ├── tier23_builders.py              # T08 / T12 / T13 / T15 资产构造与自检
│   ├── tier23_final4_builders.py       # T10 / T11 / T14 / T16 资产构造与自检
│   ├── verify_full_suite.py            # 全量 16 题目录、workspace/hidden 隔离与 manifest 哈希校验
│   ├── run_week3_paired.py             # 双模型 × 三预算策略 (B0/B1/B2) 断点续跑配对启动器
│   ├── analyze_week2.py                # 轨迹导出、缓存 Token 成本拆解与五类失败标签归因
│   ├── analyze_week3_paired.py         # CPS (单成功题成本)、失败沉没占比与熔断误伤审计
│   ├── analyze_week4_stats.py          # 同步分层两阶段 Bootstrap BCa 区间、方差拆解、McNemar/置换检验
│   ├── plot_week4_pareto.py            # 质量-成本帕累托前沿 + 配对效应森林图
│   ├── analyze_failure_transitions.py  # 失败消长堆叠图 + 沉没成本折线 + 6x6 条件迁移热力图
│   ├── summarize_by_tier.py            # 跨 Tier-1 / Tier-2 / Tier-3 横向对比汇总
│   ├── render_tech_report.py           # 自动填充 reports/TECH_REPORT_TEMPLATE.md (含 5.4 跨层对比表)
│   └── test_analysis_pipeline.py       # 零 API 成本端到端分析流水线自检脚本
├── benchmark_assets/                   # 本地生成资产 (Git 仅追踪 manifest.json)
├── artifacts/                          # 统计 CSV、NPZ 抽样矩阵、分层切片与环境指纹
└── reports/                            # 技术报告模板、渲染报告与图表
```

---

## 二、环境前置条件（宿主机与容器）

### 1. CUDA 12.4 与离线基础镜像构建
- 宿主机安装支持 NVIDIA Container Toolkit 的 Docker 与兼容 CUDA 12.4 的驱动（建议 ≥ 550.x）。
- 安装宿主机包并构建锁定摘要的离线镜像：
  ```bash
  pip install -e .
  make docker-build
  ```

### 2. CUPTI 性能计数器权限放行
```bash
sudo rmmod nvidia_uvm nvidia_drm nvidia_modeset nvidia 2>/dev/null || true
sudo modprobe nvidia NVreg_RestrictProfilingToAdminUsers=0
sudo modprobe nvidia_uvm nvidia_modeset nvidia_drm
echo "options nvidia NVreg_RestrictProfilingToAdminUsers=0" | sudo tee /etc/modprobe.d/nvidia-profiling.conf
```

### 3. 显卡频率锁定（降低吞吐评测噪声）
```bash
nvidia-smi --query-gpu=index,name,clocks.current.graphics,clocks.max.graphics --format=csv
sudo nvidia-smi -i 0 -pm 1
sudo nvidia-smi -i 0 -lgc 1410,1410
```

---

## 三、一键自检命令（零 API 成本）

```bash
make doctor
inspect eval tasks/sandbox_check.py --max-sandboxes 1 --log-dir ./logs/preflight
make assets
make verify-suite
make test-pipeline
```
或直接运行一体化门禁：`make pipeline-ci`。

---

## 四、Week 1–4 完整操作流程

- **Week 1 Baseline：** `make eval-week1-baseline`
- **Week 2 Harness 消融与轨迹分析：** `make eval-week2-ablation && make analyze-week2`
- **Week 3 双模型 × 三预算配对实验：** `make eval-week3-paired && make analyze-week3`
- **Week 4 多随机种子重复、统计图表、跨层汇总与报告渲染：**
  ```bash
  make eval-week4-repeats EPOCHS_W4=3
  make analyze-all
  PYTHONPATH=. python3 scripts/summarize_by_tier.py --by-tier-dir ./artifacts/by_tier
  PYTHONPATH=. python3 scripts/render_tech_report.py --template ./reports/TECH_REPORT_TEMPLATE.md --artifacts-dir ./artifacts --out ./reports/TECH_REPORT.md --allow-partial
  ```
