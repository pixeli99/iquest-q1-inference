# IQuest-Q1 Inference

[English](README.en.md) · [运行环境](RUN.md) · [Benchmark](benchmarks/README.md) · [代码来源](ATTRIBUTION.md)

在[九坤大模型性能优化挑战赛决赛](https://github.com/chenwenxiaolive/iquest-inference-challenge/blob/787987be5dc4574a933678248f1593da64085d33/docs/problem-statement.zh-CN.md)的实时评测中，我们的 IQuest-Q1 推理引擎 **10 分钟答对了 1,386 道数学题**（2026 年 12 月 13 日）。

比赛限定单机 8 × H200，评测端最多同时发来两道题。很难靠增大 batch size 提升吞吐，我们就从调度、解码和显存带宽三个方面入手。

- **Continuous batching** 让每道题算完就返回，空出的 slot 立即接收下一题。
- **MTP speculative decoding** 让一次 target forward 最多生成 4 个 token。
- **6-bit MoE** 将 4 个 BF16 权重量化后打包成 3 字节（不含 scale），减少显存读取量。

## 并发只有 2，怎么跑得更快？

### Continuous batching

假设 A 和 B 一起开始，A 已经答完，B 还要生成几百个 token。评测端收到 A 的答案才会发来 C。如果等整个 batch 结束再返回，C 就得一直等着 B。

我们的[调度器](starter/scheduler.py)会先返回 A。C 到达后，直接复用 A 的 slot 做 prefill，B 的 KV cache 和当前位置保持不变。下一轮，B 和 C 就能一起 decode。为此，我们给两个 slot 分别保留了 target 和 draft 的 [KV cache 视图](starter/rows.py)，并为单请求和双请求分别录制了 [CUDA Graph](starter/specgraph.py)。

### 一次 target forward 最多生成 4 个 token

官方 MTP 模块递归预测 3 个 draft token，target model 在一次 forward 中并行验证。两条请求可以在同一轮里接受不同数量的 draft token。

| MTP 预测 | Target 预测 | 本轮写入序列的 token |
| --- | --- | --- |
| `a b c` | `a b c d` | `a b c d` |
| `a b c` | `a x …` | `a x` |
| `a b c` | `x …` | `x` |

遇到第一个不匹配的位置，就采用 target 的预测并结束这一轮。[这条路径](starter/pipeline.py)适用于输入不超过 2,048 个 token、剩余输出预算至少为 32 个 token 的请求。其他请求走[常规解码](starter/decode.py)。

### 减少 MoE 权重读取和跨卡通信开销

做 MTP verification 时，target model 每次读入当前 token 和 3 个 draft token。即使两条请求一起跑，在 TP=8 下每张卡也只处理 8 个 token。我们为这个小 batch 单独写了 Triton kernel。

- **6-bit MoE** 的 [Gate / Up](starter/sixgate.py) 每行按 1,024 列分组，每组一个 scale，[Down](starter/sixdown.py) 每行一个 scale。Verification 用 DP4A，grouped prefill 复用相同的 Gate / Up 权重，Down 使用 INT8。常规单步 decode 保留 BF16。
- 硬件支持 NVLink multicast 时，我们用 **Fused All-Reduce** 在[同一个 Triton kernel](starter/multicast.py) 中完成跨卡求和、residual add 和 RMSNorm。Attention 和 FFN 交替写入两组 buffer，避免覆盖其他 GPU 还在读取的数据。

## 只改第一个 token 的候选集合，结果如何？

我们在 710 道自编数学题上做了一组对照实验。两版推理代码只改了 [`RELATIONS`](starter/policy.py)，也就是模型开始推理时可选的第一个 token。

| 首个 token 的候选集合 | 答对题数 | 平均每两题耗时 |
| --- | ---: | ---: |
| `Since`、`By`、`Because`、`As`、`From`、`Given`、`Using` | 490 / 710 | 608.22 ms |
| `By`、`Using`、`Applying`、`From`、`According`（决赛版） | 509 / 710 | 557.01 ms |

两版都输出了 710 个格式正确的整数答案。决赛版总计多答对 19 题，平均每两题耗时下降 8.42%，但在 `mixed-140` 上少答对了 6 题。这是两次开发集实测。首个 token 会改变后续推理的内容和长度，因此这组数据不能单独衡量 kernel 加速效果，也不能用来推算盲测准确率。[查看分组结果和计时方法](benchmarks/README.md)

这套解码策略针对答案为 `\boxed{整数}` 的数学题。模型收到原始 prompt 后，我们对部分[叙述性 token](starter/narration.py) 施加固定的 logit bias，并在第 60 轮 verification 时尝试提前输出答案。触发条件、长度上限和回退逻辑见 [Decoding](RUN.md#decoding)。

## 快速开始

### 在 CPU 上检查题集和运行测试

在仓库根目录运行。第一条命令只依赖 Python 标准库，生成 710 道题并校验四组 SHA-256。第二条命令运行 CPU 测试，需要 PyTorch、Triton、tokenizers 和 safetensors。两者都不需要下载模型。

```sh
python3 -m benchmarks.run
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python3 -m unittest discover -s tests -v
```

### 在 8 × H200 上启动推理服务

我们只在单机 8 × H200 上验证过完整推理流程。测试环境为 Linux、Python 3.12、PyTorch（NVIDIA 26.11）和 Triton 3.9，依赖 NCCL、`torch._grouped_mm` 和 CUDA Graph。请准备[指定版本的 BF16 checkpoint](https://huggingface.co/IQuestLab/IQuest-Q1/tree/5c21b0630586ef77d38cff1094b8cf37a417fcd8)，包括同一版本的 `mtp/` 目录。

```sh
export MODEL=/path/to/IQuest-Q1
python3 tools/check_setup.py --model "$MODEL"
./start.sh --model "$MODEL" --host 127.0.0.1
```

服务启动时会量化权重、编译 kernel 并完成 CUDA Graph capture。在另一个终端等 `/health` 返回 200 后，可以先跑两道题，再跑完整 benchmark。

```sh
curl -fsS http://127.0.0.1:8000/health
python3 -m benchmarks.run --run --suite mixed-140 --limit 2
python3 -m benchmarks.run --run
```

`POST /v1/completions` 接收已应用 chat template 的 `prompt`，详见[请求示例](benchmarks/README.md#request)。本地运行请保留 `--host 127.0.0.1`。省略该参数时服务会监听所有网卡，未设置 `API_KEY` 时无需认证。服务端和 benchmark 客户端读取同一个环境变量。

## 许可

代码基于官方 starter，采用 [Apache-2.0](LICENSE)，保留上游 [NOTICE](NOTICE)。仓库不含模型权重、赛事数据或官方评测系统。模型和 tokenizer 适用各自的许可条款。
