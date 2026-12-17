# improving-nano-vllm

在分页 KV 的离线推理代码上继续改的引擎。包名是 `nanovllm_improving`。上游是 [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)，那边的基准和模型范围留在原仓库，这里只写我自己的改动。

笔记在 `study_document/计划书.md` 和 `study_document/qwen35手搓.md`。

## H100 单卡推理

`dev_lu_h100` 已实测 Qwen3.5-9B 文本生成。详见 [自 7fd82ba 以来的代码改动、测试条件与性能数据](study_document/H100.md)。

在配好 PyTorch、FlashAttention 2 和 [H100 可选依赖](pyproject.toml) 的环境中执行以下命令。将模型路径换成本地包含配置、分词器和权重分片的目录。

```bash
MODEL=/workspace/models/Qwen3.5-9B
python run_9b.py --model "$MODEL" "请简要解释分页 KV 缓存。"
python run_9b.py --model "$MODEL" --kv-cache-dtype int8 --batch-size 768 --prompts-file prompts.txt
```

`prompts.txt` 每个非空行是一条请求。默认使用模型原生 KV 精度，添加 `--eager` 可关闭解码图。并发上限会根据实际请求数和显存预算下调。

## 调度：decode 优先的分块 prefill

原来的 `schedule` 一轮只做一件事。`waiting` 里还有没算完的 prompt，就只排 prefill 并返回；空了才排 decode。长 prompt 会把正在生成的短请求整轮挡住。

现在同一轮先给 `running` 里的每条序列排 1 个新 token，这些 token 计入 `max_num_batched_tokens`。剩下的预算再交给原来的分块 prefill。队首 prompt 比剩余预算长，并且本轮 prefill 名单还是空的，就只算放得下的那一段，没算完的留在 `waiting`。正在 decode 的序列不算进「已经排过别人」，否则长 prompt 在有人生成时永远拆不开。

Prefill 和 decode 仍然分两次前向。先 `call("run", decode_seqs, False)`，再 `call("run", prefill_seqs, True)`。两种注意力不合成一个 kernel。CUDA graph 只服务 decode。一条 decode 占 1 个 token 预算，判断写在 `popleft` 之前。本轮排上的序列用 `extendleft(reversed(decode_seqs))` 放回 `running` 队头，放在整个 decode 循环结束之后，只放一次。

纸面验收在 `check_schedule.py`。预算为 8，两条正在生成的序列各得到 1 个 token，一条还剩 12 个 token 的 prompt 只 prefill 6 个，并留在等待队列。

进度条按这一轮真正跑过的阶段更新。`step` 分开返回 prefill 的 token 数、decode 的序列数和各自的耗时。只跑了一种时，另一行保持上一次的值。

## 模型：Qwen3.5 文本主干

`example.py` 使用 `Qwen/Qwen3.5-4B`，`run_9b.py` 使用本地 Qwen3.5-9B。仓库名不是本地目录时，用 `snapshot_download` 拉到缓存，再读 safetensors。配置取外层的 `text_config`。

文本部分 32 层，每 3 层 Gated DeltaNet 再接 1 层完整注意力，一共 24 层线性注意力、8 层完整注意力。完整注意力的 Q 是 16 头、KV 是 4 头，`head_dim` 是 256，只旋转 head 维的四分之一，并带输出门。分页 KV 只分给这 8 层。DeltaNet 不用块表，卷积尾巴和递推状态记在序列上。`lm_head` 是否与词嵌入共享权重由 `tie_word_embeddings` 决定，9B 使用独立输出层。`model.visual` 和 `mtp` 的权重加载时跳过。

线性注意力的 prefill 在 CUDA 上优先用 Qwen 的 FlashQLA（`flash_qla.chunk_gated_delta_rule`）。逐步生成优先使用 FLA 0.6.1 的原地递推接口，缺少相应算子时走兼容路径。

## 运行

需要 Python 3.10–3.12 和 CUDA。Qwen3.5-4B 的 bf16 权重大约 8GB，再加上 8 层 KV，8GB 卡放不下。

```bash
conda activate nanovllm
pip install torch transformers huggingface_hub safetensors xxhash flash-attn
pip install flash-qla flash-linear-attention
python example.py
```

`example.py` 使用 `Qwen/Qwen3.5-4B`，`enforce_eager=True`。第一次运行会从 Hugging Face 下载权重。

只检查调度：

```bash
PYTHONPATH=. python check_schedule.py
```

## 还在做的部分

这些写在 `study_document/` 里，代码还没作为可运行的结果收进上面的路径。

- 视觉输入。图像先过视觉塔，再按 `image_token_id` 填进语言嵌入。decode 不再跑视觉塔。Qwen3.5-4B 的 deepstack 索引是空的，先不做。视频和 MTP 先不做。
- 采样截断、前缀钉住、按已生成长度选择抢占对象、空闲块按最近使用淘汰、写时复制、抢占时把 KV 换到 CPU、投机解码。块大小保持 256。
