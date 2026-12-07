## 3. Part 1：Multimodal Data Processing of Autonomous Driving Images

### Step 1 · 加载 `.env`（重启 Kernel 后需要执行）

***相对于20张图的参数，mini全量数据需要新增这些变量在.env里面填写***

```
USE_FULL_MINI=true                 # 启用完整 mini CAM_FRONT 数据；false 使用原 20 张小样本实验

FULL_MINI_VALIDATION_RATIO=0.2     # 验证集约占 Scene 总数的 20%，不是按图片随机抽取 20%
FULL_MINI_COMPARISON_SAMPLES=10    # 从验证集中固定选择最多 10 张图片，进行 Base 与 LoRA 推理对比

TRAIN_EPOCHS=1                    # 完整遍历训练集的轮数，默认训练 1 轮
GRADIENT_ACCUMULATION_STEPS=4      # 每累积 4 个单图片样本的梯度更新一次参数，末尾不足 4 个也更新
LEARNING_RATE=1e-4                # 优化器学习率，即 0.0001，用于更新可训练的 LoRA 参数
TRAIN_MAX_STEPS=0                 # 优化器更新次数上限；0 不额外限制，正数可用于短程训练测试
```

![Notion 原文配图 12](images/notion-12.png)

### Step 2 · 参数与环境检查

确认这里用的数据是全量的mini前视数据就好

![](images/full-mini-01.png)

### Step 3 · 获取 nuScenes mini，按配置选择 CAMFRONT 帧

![](images/full-mini-02.png)

### Step 4 · DSW 连接 DLF 2.0 REST Catalog / Paimon

创建了一些工具函数，用来连接dlf，还有对paimon表的读写工具函数

### Step 5 · 写入原始 Paimon 表并回读图片

![](images/full-mini-03.png)

**可调参数**：`RUN_RAW_WRITE=True` 写入 Step 3 选中的图片，`False` 跳过写入并读取已有表；`.env` 中 `PAIMON_RAW_TABLE` 指定表名，数据范围由 `USE_FULL_MINI` 决定。

这里2342张图片，耗时约十分钟：

逐张读取本地图片二进制数据，并通过 PIL 检查图片完整性。

连接 DLF，检查并创建全量 Paimon 表。

将全部图片二进制数据转换成 Arrow Table。

将数据写入 Paimon，提交数据快照。

从 Paimon 回读全量图片，检查写入数量。Step 5 外层代码还会再次回读。

因为是一次性读取读取完图片后再转成arrow table的方式，所以本地内存明显线性增加。

### Step 6 · 调用视觉 LLM 生成 Caption 和 Metadata

![](images/full-mini-04.png)

![](images/full-mini-05.png)

这里调用视觉模型获取caption，一次调用耗时8s左右，两千张图片需要5个小时。这里用并行调用，实现下来

16个线程最合适，再打会导致上游限速，不只是上游中转限制并行，openai官方的api也有rpm限制，过高会导致官方调用速度超限。16并行，大致每秒完成2个图片处理，总计大概20min。我这里用的gpt6.1sol模型gpt 5h的额度只处理了1000张图片，看起来需要用至少2次5h的额度才能处理完。

### Step 7 · 创建多模态增强表并写入

`camfront_ai_enriched` 包含图片、GPT Caption、Metadata、`vector` 字段和 `dataset_tag=1`。这是**无主键的 Parquet Append 表**，只在空表时写入。这里其实还差embedding vector还没写进入。

**将原始图片的二进制数据连同 Caption、Metadata 一起重新写入一张新的 Paimon 表。**

**可以观察到两次明显的 内容线性升高**

**第一次内存上升：原始图片读取、数据合并和 Arrow 转换**

**第二次内存上升：增强表全量回读**

![](images/full-mini-06.png)

### Step 8 · 生成 1152 维图像/文本 Embedding

**可调参数**：`RUN_SAMPLE_EMBEDDING=True` 对增强表第一张图片生成或读取缓存向量，`False` 跳过单图验证

这里用的百炼的embedding，耗时约10分钟。后面如果不做图搜图，文搜图，只是训练的话，其实可以不生成这个embedding。

![](images/full-mini-07.png)

### Step 9 · embedding回填 Paimon 向量字段

无主键 Append 表不支持通过追加同 ID 行来更新。先将**整表备份为 Parquet**，计算向量，再明确 Overwrite，最后重新读取校验。期间不要并发写入。把embedding回填到Paimon表里面，至此，enrichment table就完成了

[Notebook 01 - Step 9](notebooks/01_multimodal_data_processing.ipynb#step-9--安全回填-paimon-向量字段)

![Notion 原文配图 20](images/notion-20.png)

### Step 10 · 以图搜图 / 以文搜图：余弦 Top-5

#### Step 10.1 · 以图搜图（下一个 Code Cell）

因为图片来源是视频抽帧的，所以用图搜图，基本上找到的都是目标图前后几帧的图片。

![](images/full-mini-08.png)

![](images/full-mini-09.png)

#### Step 10.2 · 以文搜图：自然语言查询 Top-5

使用：目标+行为+道路结构+天气的方式进行文搜图

1.行人穿越斑马线

2.施工锥桶占用车道

3.夜间行人穿越斑马线

4.急弯

文搜图的相似度普遍在20-30之间，但整体可用。从数据的角度看，这些图片使用视频抽帧生成的，所以相邻几帧图片会存在高度相似，这也就导致搜到图片通常是同一地点，另外夜间行人穿过斑马线的数据可能没有，所以找到的图片里面没有行人。

感觉文搜图方式在描述精简的情况下效果很不错，比如只搜斑马线，锥桶之类的。

![](images/full-mini-10.png)

![](images/full-mini-11.png)

![](images/full-mini-12.png)

![](images/full-mini-13.png)

## 4. Part 2：Multimodal Model Training & Inference Pipeline

### Step 0 · 环境准备 / Restart Kernel

### Step 1 · 加载 `.env` 并检查 A10 GPU

### Step 2 · 从本地 JSONL

设置`RUN_EXPORT_FROM_PAIMON=True`。训练数据处理完整实现：有效行筛选 → 稳定划分 → 数据导出 → 旧数据校验

划分训练集和验证集，这里划分不是随机，而是按照不同场景化分，因为同一段驾驶片段中的相邻帧可能同时出现在训练集和验证集中，存在数据泄漏风险。所以选择整个 Scene 只能进入其中一个数据集。

![](images/full-mini-14.png)

![](images/full-mini-15.png)

### Step 3 · 可视化样本、Caption 统计与数据集分布

预览图片与 Caption，检查样本数量及 Caption 长度分布。主要用于训练前的数据检查，例如观察描述是否普遍过长、过短，或者有没有长度明显异常的样本。

![](images/full-mini-16.png)

![](images/full-mini-17.png)

### Step 4 · ModelScope 模型缓存与 NF4/FP16 量化加载

### Step 5 · 基础模型同图推理：固定 Prompt + 解码参数

使用未加载 LoRA 的基础模型生成基线，保存为 `baseline_prediction.json`。记录验证图片、Prompt 和生成参数，后续微调推理使用相同配置。

先装填processor需要的对话模板，主要是将提示词塞进去，然后把图片和文本通过列表的形式转换为PyTorch的张量类型，移到GPU

```python
    # 按模型的对话模板组织文本，并添加供模型续写回答的起始标记。
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # 将文字和图片转换为模型输入张量，并移到 GPU。
    inputs = processor(text=[prompt_text], images=[image], return_tensors="pt").to("cuda")
    # 切换到评估模式，并关闭梯度记录；这里只推理，不更新权重。
    model.eval()
    # 关闭梯度追踪
    with torch.inference_mode():
        # 不进行随机采样，按当前生成配置生成最多 max_new_tokens 个文本 Token。
        ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    # Decoder-only 生成式架构，其返回序列包含输入前缀；切掉前缀，只解码新生成的回答。
    new_ids = ids[:, inputs["input_ids"].shape[1]:]
```

eval模式主要控制 Dropout、BatchNorm 等层的工作方式，

inference_mode使用推理模式，不会进行梯度更新

这里用的是Qwen2-VL Instruct，它的语言模型是自回归Decoder-only ，所以输出的结果包含输入和输出，所以需要把结果包含的输入内容（这里面包括input里面的，像image和文本信息）截断。

自指的是模型自己之前生成的结果，也成为后续预测的依据

![Part 2 Step 5 - 1](images/part2-step-05-01.png)

### Step 6 · QLoRA：参数高效微调与 Adapter 防重复挂载

`adapter_config.json`：保存 `r`、`lora_alpha`、目标层等配置，加载时据此重新计算缩放系数。

```python
    # 冻结基础权重并准备量化模型训练；梯度检查点以额外计算换取更少的激活显存。
    base_model = prepare_model_for_kbit_training(base_model, use_gradien_checkpointing=True)
    # 训练时关闭生成用的 KV 缓存，配合梯度检查点使用。
    base_model.config.use_cache = False

```

PEFT 库提供的辅助函数，冻结基模权重，准备低比特模型微调

- 冻结现有的基础模型参数
- 调整部分非量化参数的精度
- use_gradient_checkpointing=True
  - 在 Forward 时少保存一些中间激活值，等到 Backward 时再重新计算
- Gradient Checkpointing 主要针对训练阶段需要反向传播、保存激活值的特点，用重计算降低显存；
- KV Cache 主要针对自回归推理阶段反复使用历史 Token 的特点，通过缓存历史 K、V 减少重复计算，提高推理效率。
- 所以这两种通常配合使用，训练阶段使用梯度检查点，用增加计算量的代价来降低显存消耗；推理阶段用缓存KV的代价来提高推理效率

```python
def train(records: list[dict], model, processor, *, epochs: int = 1,
          accumulation: int = 4, learning_rate: float = 1e-4, seed: int = 20260520,
          max_steps: int = 0) -> list[float]:
```

- `train_records`：训练样本列表，本次小样本流程是 19 张图片及其 Caption。
- `model`：已经挂载 LoRA 的模型。
- `processor`：模型配套的文本和图像处理器。
- `epochs=1`：训练集遍历一轮。
- `accumulation=4`：每处理一个样本累积梯度，通常每 4 个样本更新一次参数；最后不足 4 个的剩余样本也会触发一次更新。
- `learning_rate=1e-4`：学习率。
- `seed=settings.seed`：使用配置中的随机种子。
- 没有传 `max_steps`，因此采用默认值 `0`，不额外限制优化器更新次数。

### Step 7 · 监督标签检查：只对 Assistant Caption 计算 Loss

![](images/full-mini-18.png)

### Step 8 · 单样本 Forward / Loss / Backward（不更新权重）

按需开启 `RUN_GRADIENT_SMOKE_TEST`，这里就不再检查了。

### Step 9 · 使用全量图片执行 QLoRA，并保存 Adapter

手动设置 `RUN_TRAINING=True`。

训练完一轮之后，发现loss还可以继续降低；所以再训练两轮，观察有效loss趋势，发现训练2轮最合适。

![](images/full-mini-19.png)

![](images/full-mini-20.png)

![](images/full-mini-21.png)

### Step 10 · 同图、同 Prompt 微调后推理与结果对比

保存 LoRA Adapter 后，使用相同图片、Prompt 和生成参数执行微调后推理，保存 `inference_comparison.json`。对照参考 Caption、Base 和 LoRA 输出，记录具体变化。已经非常接近gpt生成的参考caption了。

![](images/full-mini-22.png)

## 5. 实测结果与评价边界

微调之后，caption的风格 已经从原先qwen-vl-2b-instruct的逐个说明的风格变成了一句话风格了。

qwen 2b参数微调时只用训练2m参数，约为原来参数量的千分之一

| 项目        | 本次 DSW 实验                                         |
| --------- | ------------------------------------------------- |
| 图片        | 全量mini nuScenes CAM_FRONT 相似连续帧                   |
| 划分        | 按不同场景 2：8                                         |
| Embedding | tongyi-embedding-vision-plus；1152 维               |
| 基础模型      | Qwen2-VL-2B-Instruct                              |
| 训练        | A10 24GB；4-bit NF4 + FP16；QLoRA `r=8`, `alpha=16` |
| 可训练参数     | 2,179,072（约 0.0985%）                              |
| 训练配置      | 2 Epoch，梯度累积 4，`1e-4` 学习率                         |
