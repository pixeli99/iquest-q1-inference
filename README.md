# IQuest-Q1 Inference

[English](README.en.md) · [运行环境](RUN.md) · [基准与对照实验](benchmarks/README.md) · [来源与许可](ATTRIBUTION.md)

一个为**最多两条并发请求**设计的 IQuest-Q1 数学推理服务。它在单机 8 张 H200 上运行，用六位专家权重减少访存，用官方 MTP 一次提出三个候选词元。两条请求各自推进，哪条先完成就先返回、先补入下一题。

这是我们参加[九坤大模型性能优化挑战赛决赛](https://github.com/chenwenxiaolive/iquest-inference-challenge/blob/787987be5dc4574a933678248f1593da64085d33/docs/problem-statement.zh-CN.md)的交付实现。2026 年 12 月 13 日的**实时评测在 600 秒内答对 1,386 题**，最后一次答对出现在第 599.904 秒。官方另行审查代码和隔离复跑。仓库未包含模型权重、比赛数据或评测系统。

## 两路并发为什么值得单独优化

一条长推理可以占用一个位置数百个词元。若始终等两题一起结束，另一条请求答完后就只能空等。这里为每个位置保留独立的目标模型和草稿模型 KV 视图。下面是一次可能的调度顺序。

| 步骤 | 位置 0 | 位置 1 | 客户端 |
| --- | --- | --- | --- |
| 1 | A 与 B 一起预填充 | B 与 A 一起预填充 | 发出 A、B |
| 2 | A 接受三个草稿和一个目标预测 | B 在第一个草稿处就发生分歧，只提交目标预测 | 两条请求都在进行 |
| 3 | A 生成完整整数，释放位置 | B 保留当前状态 | 收到 A，发出 C |
| 4 | C 单独预填充 | B 的缓存和位置保持不变 | 等待 B、C |
| 5 | C 验证 | B 接着验证 | 先完成的请求先返回 |

- [调度器](starter/scheduler.py)把回复与位置绑定。[流水线](starter/pipeline.py)在首次分歧处停止接受草稿，[单路图](starter/rows.py)只写空闲位置。短预算和长输入会走普通解码路径。
- [门控与上投影](starter/sixgate.py)每 1,024 列使用一个比例系数，[下投影](starter/sixdown.py)每行一个。四个六位整数打包为三个字节。分组预填充复用门控权重，短块验证用 DP4A，普通单步保留 BF16 路径。
- [跨卡归约](starter/multicast.py)在硬件支持时交替使用两组对称缓冲区，把归约、残差和下一次归一化放在同一算子中。
- [输出策略](starter/policy.py)针对带框整数题。首词由目标模型在五个英文候选中选择，随后对叙述词施加固定偏置。第 60 个验证块可试算整数段，最多 120 块。所有返回词元都经过本次模型打分，提示词原样输入。完整规则见 [RUN.md](RUN.md#decoding)。

## 不下载权重也能试

在仓库根目录运行。第一条命令只需 Python 标准库，会生成 710 道自编题并核对四组摘要。第二条运行 CPU 单测，需要 PyTorch、Triton、tokenizers 和 safetensors。

```sh
python3 -m benchmarks.run
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python3 -m unittest discover -s tests -v
```

## 启动推理

需要独占的八卡环境。实测使用 Linux、Python 3.12、NVIDIA 26.11 PyTorch 构建和 Triton 3.9。依赖包括 NCCL、`torch._grouped_mm` 和 CUDA Graph。只验证过单机 8 × H200 配置。请准备[指定版本的原始 BF16 模型](https://huggingface.co/IQuestLab/IQuest-Q1/tree/5c21b0630586ef77d38cff1094b8cf37a417fcd8)及同目录下的 `mtp/`。

```sh
export MODEL=/path/to/IQuest-Q1
python3 tools/check_setup.py --model "$MODEL"
./start.sh --model "$MODEL" --host 127.0.0.1
```

在另一个终端等 `/health` 返回 200，再跑两题或全部四组。启动时会从原始权重完成转换、编译和图捕获。

```sh
curl -fsS http://127.0.0.1:8000/health
python3 -m benchmarks.run --run --suite mixed-140 --limit 2
python3 -m benchmarks.run --run
```

服务兼容 `POST /v1/completions`，接收已经套好模板的 `prompt`。[请求示例](benchmarks/README.md#request)展示了完整格式。默认入口监听所有网卡，不设 `API_KEY` 时无需认证。本地试用请保留上面的回环地址。服务端与基准客户端支持同一环境变量。

## 一处改动的影响

在同一套自编题上，仅改变推理首词候选，观察双路连续补题下的端到端表现。

| 首词集合 | 答对 | 可提取整数 | 每对平均耗时 |
| --- | ---: | ---: | ---: |
| 七词对照 | 490 / 710 | 710 / 710 | 608.22 ms |
| 五词交付版 | 509 / 710 | 710 / 710 | 557.01 ms |

在这次对照中多答对 19 道，单位题量耗时下降 8.42%。其中一组少答对 6 题，详见[分组结果与复验方法](benchmarks/README.md)。这是开发集上的单次观察，无法据此推算盲测准确率。重复填充的长输入可能答错，单路和双路结果也可能不同。该解码策略仅适用于整数答案任务。

## 许可

代码采用 [Apache-2.0](LICENSE)，基于官方 starter，保留 [NOTICE](NOTICE)。权重、分词器和赛事数据适用各自的条款。
