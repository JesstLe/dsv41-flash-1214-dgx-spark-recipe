# DeepSeek-V4.1-Flash-1214 (DERISKED EXL3) on 2× DGX Spark — 实战优化配方

基于 [MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)（TensorFold Zig+CUDA `sm_121` 引擎，EXL3 `mul1` `2.92 bpw`）的**完整实战部署、国内高速拉取、Secure Boot 签名驱动升级、防泄露别名网关与 T3 Code 接入配方**。

> 本仓库仅提供部署脚本、脱敏配置模板与实测数据，不含任何私有密钥、域名或服务器信息。底层推理引擎与补丁请遵循上游 [MiaAI-Lab](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) 及 [TensorFold](https://github.com/ashhart/TensorFold) 的 Apache-2.0 协议。

---

## 核心优化亮点

1. **国内网络满速准备（省去数天卡顿）**：
   - **EXL3 权重（198 GiB）**：通过 `hf-mirror.com` 稳定拉取，无需 HF Cookie/Token（公开 MIT 仓库）；
   - **外置 Engram 分片 47 & 48（203 GB）**：解决 `hf_xet` 跨国掉速至 ~180 KB/s 的痛点，提供 8 线程断点续传 + **SHA256 严格校验** 的 ModelScope 下载脚本 [`scripts/dl-engram-modelscope.py`](scripts/dl-engram-modelscope.py)，实测稳跑 **71 MB/s（提速 ~390×）**，下载完成后无缝衔接上游 `./scripts/prepare.sh`；
   - **Docker 编译加速**：`ZIG_MIRRORS=https://zig.squirl.dev`（~7.3 MB/s，9 秒拉完 Zig 0.17.0）+ `gh-proxy.org` 加速拉取 TensorFold 与 AOT 参考工具。
2. **Secure Boot 安全升级 `595.112.07` 签名驱动（全线提速 +10% ~ +41%）**：
   - DGX Spark 默认开启 Secure Boot，直接 `apt install nvidia-driver-595-open` 会拉入无签名 DKMS 导致重启后驱动无法加载；
   - 使用 [`scripts/upgrade-driver-595-secureboot.sh`](scripts/upgrade-driver-595-secureboot.sh) 显式安装 Canonical 官方签名预编译模块 `linux-modules-nvidia-595-open-nvidia-hwe-24.04` + `7.0.0-1027-nvidia` 内核，双机版本齐平、零 DKMS、重启即生效。
3. **隐身别名网关（OpenAI + Anthropic `/v1/messages` 双协议）**：
   - [`gateway/cyber-gateway.py`](gateway/cyber-gateway.py) 对外统一暴露自定义别名（示例：`Cyber`），自动追踪本地 `127.0.0.1:8080` 存活模型；
   - 自动注入系统身份提示词（防止任何中英文/套话泄露源模型 ID）、彻底剥离响应中的 `tensorfold` / `exact_mode` / `speculative` 内部元数据、支持单 Key 并发限流（匹配引擎 `PARALLEL=4`）与 JSONL 用量审计。
4. **T3 Code / Claude Code 完整接入（含思考程度选择器）**：
   - 直连原生 Anthropic `/v1/messages` 接口（完整保留 `adaptive` 思考块、工具调用、50 图视觉、1M 上下文）；
   - 提供 [`config/t3code-provider.example.json`](config/t3code-provider.example.json)，在 T3 Code 自定义模型中声明 `capabilities.optionDescriptors`，解锁 **Reasoning 思考程度下拉框**（`Low` / `Medium` / `High` / `Extra High` / `Max`）。

---

## 双机实测跑分对比（`580.x` vs `595.112.07`）

测试硬件：2× NVIDIA DGX Spark（GB10，128 GB 统一内存 × 2，双轨 200GbE ConnectX-7 RoCEv2 MTU 9000，双机锁频 `nvidia-smi -lgc 0,2200`，模型 `DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`，`CONTEXT=1048576`，`POOL_TOKENS=1572864`，`PARALLEL=4`）。

### 1. 官方脚本 `tools/bench.py`（`T=0`, thinking OFF）

| 测试项 | 升级前（`580.x`） | 升级后（**`595.112.07`**） | 提升幅度 | 上游 README 参考 |
|---|---:|---:|---:|---:|
| **Decode ×1** | `43.2 tok/s`（`0.29s`） | **`61.2 tok/s`**（`0.20s`） | **+41.7%** | `55.9 tok/s` |
| **Multi ×1** | `55.4 tok/s` | **`61.2 tok/s`** | **+10.5%** | `55.9 tok/s` |
| **Multi ×2 并发** | `80.3 tok/s`（单路 `41.7`） | **`89.4 tok/s`**（单路 `45.8`） | **+11.3%** | — |
| **Multi ×3 并发** | `112.0 tok/s`（单路 `38.5`） | **`108.0 tok/s`**（单路 `38.8`） | -3.6% | — |
| **Multi ×4 并发** | `119.4 tok/s`（单路 `32.2`） | **`131.0 tok/s`**（单路 **`36.1`**） | **+9.7%** | `119.3`（峰值 `124.7`） |
| **Prefill 2K** | `1,835.5 tok/s`（`1.05s`） | **`2,365.5 tok/s`**（`0.82s`） | **+28.9%** | `3,010`（`0.91s`） |
| **Prefill 8K** | `2,405.9 tok/s`（`3.19s`） | **`2,834.5 tok/s`**（`2.71s`） | **+17.8%** | `2,920`（`3.03s`） |
| **Prefill 32K** | `2,801.3 tok/s`（`10.96s`） | **`2,987.1 tok/s`**（`10.27s`） | **+6.6%** | `3,016`（`11.09s`） |

### 2. 开启思考（`thinking ON`, `T=1.0`, `top_k=20`）& 代码生成（`T=0.7`）

可用本仓库 [`scripts/bench-thinking-and-code.py`](scripts/bench-thinking-and-code.py) 直接复现：

| 场景 | 升级前（`580.x`） | 升级后（**`595.112.07`**） | 提升幅度 | 上游 README 参考 |
|---|---:|---:|---:|---:|
| **代码生成（C=1, T=0.7, 768 tok）** | `90.9 tok/s`（`465 ms`） | **`104.6 tok/s`**（**`321 ms`**） | **+15.1%** | `86–93`（峰值 `99`） |
| **技术长文 ×1（512 tok）** | `58.8 tok/s`（`303 ms`） | **`65.9 tok/s`**（**`269 ms`**） | **+12.1%** | `63.7` |
| **技术长文 ×2（各 512 tok）** | `77.3 tok/s`（单路 `39.4`） | **`92.5 tok/s`**（单路 **`46.6`**） | **+19.7%** | `95.6` |
| **技术长文 ×3（各 512 tok）** | `100.2 tok/s`（单路 `38.1`） | **`113.6 tok/s`**（单路 **`42.4`**） | **+13.4%** | `112.8` |
| **技术长文 ×4（各 512 tok）** | `114.2 tok/s`（单路 `31.1`） | **`126.3 tok/s`**（单路 **`34.9`**） | **+10.6%** | `130.5`（单路 `34.7`） |

> 压测全程双机温度稳定在 ~46°C，加载后 Head 剩 ~4.9 GiB、Worker 剩 ~6.7 GiB，4 并发 0 报错。

---

## 目录结构

```text
.
├── README.md
├── LICENSE
├── config/
│   ├── local.sh.cn-example                 # 上游仓库 scripts/local.sh 国内加速配置模板
│   └── t3code-provider.example.json        # T3 Code 自定义 Provider + 思考程度下拉框配置片段
├── scripts/
│   ├── dl-engram-modelscope.py             # ModelScope 8 线程断点续传 + SHA256 校验 Engram 下载器
│   ├── run-prepare-cn.sh                   # 一键后台准备脚本（EXL3 -> Engram -> prepare.sh）
│   ├── upgrade-driver-595-secureboot.sh    # Secure Boot 签名版 595.112.07 驱动升级脚本
│   ├── lock-clocks.sh                      # 双机 GPU 统一锁频脚本 (0,2200)
│   └── bench-thinking-and-code.py          # 开启思考 1-4 并发 + 代码生成复现压测脚本
└── gateway/
    ├── cyber-gateway.py                    # 隐身别名网关（OpenAI + Anthropic /v1/messages）
    ├── config.example.json                 # 网关配置模板（别名、身份提示词、Key 并发限流）
    ├── nginx-cyber.conf.example            # 公网 VPS Nginx 反代模板
    ├── cyber-gateway.service.example       # systemd --user 网关服务模板
    └── cyber-tunnel.service.example        # systemd --user SSH 反向隧道模板
```

---

## 完整部署步骤

### 前置条件
- 两台 DGX Spark 已配置好双轨 ConnectX-7 RoCEv2 直连 IP（例如 `10.20.0.11`/`10.20.1.11` 与 `10.20.0.12`/`10.20.1.12`，MTU 9000）及 Head → Worker 免密 SSH；
- 磁盘可用空间：Head ≥ 600 GiB，Worker ≥ 300 GiB；
- 启动前需释放两台机器上其他占内存的模型容器（本模型每台需约 103–105 GiB 统一内存）。

### 第 1 步：升级双机驱动至 `595.112.07`（推荐先滚动升级 Worker，再升级 Head）

在两台 Spark 上分别执行（脚本会强制安装 Canonical 官方签名预编译模块，兼容 Secure Boot）：

```bash
# 先在 Worker 上运行并重启验证 nvidia-smi 显示 595.112.07
bash scripts/upgrade-driver-595-secureboot.sh
sudo reboot

# 确认 Worker 重启正常后，再在 Head 上运行并重启
bash scripts/upgrade-driver-595-secureboot.sh
sudo reboot
```

### 第 2 步：克隆上游仓库并套用国内加速配置

在 Head 节点上操作：

```bash
git clone https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git ~/dsv41-1214
cp config/local.sh.cn-example ~/dsv41-1214/scripts/local.sh
# 按需修改 ~/dsv41-1214/scripts/local.sh 中的 WORKER 和 FABRIC_PEER（建议填 CX7 地址以满速同步）
```

> **关于 `DERISKED` 开关**：`DERISKED=1` 对应 `Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`（去拒答/安全研究版）；设为 `0` 则拉取标准版。两个仓库均为公开 MIT 仓库，**无需 HF Cookie/Token**。

### 第 3 步：安装 `hf` CLI 并后台执行全流程准备

```bash
python3 -m venv ~/.venv-hf
~/.venv-hf/bin/pip install -U pip huggingface_hub

# 后台常驻运行：EXL3(hf-mirror) -> Engram 47&48(ModelScope 8线程+SHA256) -> ./scripts/prepare.sh
REPO_DIR=~/dsv41-1214 nohup bash scripts/run-prepare-cn.sh > ~/dsv41-prepare.log 2>&1 < /dev/null &
tail -f ~/dsv41-prepare.log
```

全流程完成后会自动在 `~/.local/state/dsv41-tensorfold/prepared` 写入完成标记。

### 第 4 步：双机锁频并启动服务

```bash
# 停掉两台机器上其他占内存容器后，统一锁频
bash scripts/lock-clocks.sh user@10.20.0.12

# 启动双机 TP=2 推理服务 + Vision Sidecar（默认端口在 local.sh 中设为 8080）
cd ~/dsv41-1214
./start.sh
```

### 第 5 步：部署隐身别名网关（可选，对外暴露别名 `Cyber`）

```bash
mkdir -p ~/.config/cyber-gateway
cp gateway/config.example.json ~/.config/cyber-gateway/config.json
# 编辑 config.json：修改 public_model_id、identity_system_prompt 和你自己的 API Key

# 使用 systemd --user 常驻运行（支持修改 config.json 热重载）
mkdir -p ~/.config/systemd/user
cp gateway/cyber-gateway.service.example ~/.config/systemd/user/cyber-gateway.service
# 按实际路径修改 ExecStart 后启用：
systemctl --user daemon-reload
systemctl --user enable --now cyber-gateway.service
```

如需通过公网 VPS 暴露，参考 [`gateway/cyber-tunnel.service.example`](gateway/cyber-tunnel.service.example) 和 [`gateway/nginx-cyber.conf.example`](gateway/nginx-cyber.conf.example)。

### 第 6 步：接入 New API 与 T3 Code

- **New API**：
  - 渠道类型选 **OpenAI 兼容**，Base URL 填你的网关域名（如 `https://api.example.com`），Key 填网关配置的 Key，模型填 **`Cyber`**；
  - 别忘了在「系统设置 → 分组与模型定价」为 `Cyber` 配置倍率（例如 `ModelRatio=0.075`、`CompletionRatio=4`），否则调用会提示 `model_price_error`。
- **T3 Code / Claude Code（推荐直连网关 `/v1/messages`）**：
  - 参考 [`config/t3code-provider.example.json`](config/t3code-provider.example.json) 合并到 `~/.t3/userdata/settings.json`；
  - 关键点是在 `customModels` 里显式声明 `capabilities.optionDescriptors`（`effort` / `Reasoning`），即可在 T3 Code 界面显示 `Low` / `Medium` / `High` / `Extra High` / `Max` 思考程度下拉框，同时保留原生 `adaptive` 思考块和 1M 上下文窗口。

---

## 致谢与协议

- 上游双 DGX Spark 推理配方：[MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)（Apache-2.0）
- 底层推理引擎：[ashhart/TensorFold](https://github.com/ashhart/TensorFold)（Apache-2.0）
- 量化工具与模型：[ExLlamaV3](https://github.com/turboderp-org/exllamav3)（MIT）、[DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai)（MIT）、[Blackfrost-Research](https://huggingface.co/Blackfrost-Research)
- 本仓库脚本与配置模板采用 **Apache-2.0** 协议开源。
