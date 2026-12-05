# improving-nano-vllm

在一份分页 KV 的离线推理代码上继续改出来的引擎。包名是 `nanovllm_improving`，目标模型是 Qwen3.5-4B 的文本部分。

上游仓库是 [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)。那边的接口、基准和模型范围留在原项目里，这里不重复。

## 这个仓库改了什么

- 调度改成同一轮先给正在生成的序列各算 1 个 token，再用剩下的 token 预算做分块 prefill。长 prompt 不会把短请求整轮挡住。Prefill 和 decode 仍然分两次前向。
- 文本模型按 Qwen3.5 的权重来写。32 层里 24 层是 Gated DeltaNet，8 层是带输出门的完整注意力。分页 KV 只分给那 8 层。DeltaNet 的卷积尾巴和递推状态记在序列上。
- 模型名可以直接写 Hugging Face 仓库 `Qwen/Qwen3.5-4B`。配置从 `text_config` 读，权重从下载后的 safetensors 填进自己的模块。视觉塔和 MTP 的权重会跳过。
- 线性注意力的 prefill 在 CUDA 上优先用 Qwen 的 FlashQLA。decode 走 `flash-linear-attention` 的逐步递推核。两个包都没装时，退回 PyTorch 参考实现。

学习笔记在 `study_document/`。

## 运行

需要 Python 3.10–3.12、CUDA，以及放得下 Qwen3.5-4B 权重和 KV 的显卡。bf16 权重本身大约 8GB。

```bash
conda activate nanovllm
pip install torch transformers huggingface_hub safetensors xxhash flash-attn
pip install flash-qla flash-linear-attention
python example.py
```

`example.py` 里模型名是 `Qwen/Qwen3.5-4B`，`enforce_eager=True`。第一次运行会从 Hugging Face 把仓库拉到本地缓存。

调度器的纸面例子：

```bash
PYTHONPATH=. python check_schedule.py
```

预算为 8 时，两条正在生成的序列各得到 1 个 token，一条还剩 12 个 token 的 prompt 只 prefill 6 个，并留在等待队列。

## 还没接上的部分

图像输入还没有写进模型。`step` 里有几处名字还对不上 `schedule` 的返回值，正式生成前需要先改那一处。CUDA graph 先不要开，DeltaNet 的状态不在图里。
