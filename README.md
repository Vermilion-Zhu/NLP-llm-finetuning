# 工具调用 SFT 冒烟测试与交接

实验设计见[实验计划](实验计划.md)。训练入口使用 `Qwen/Qwen2.5-0.5B` Base，固定 Hugging Face revision `060db6499f32faf8b98477b0a26969ef7d8b9987`。Kaggle 冒烟配置取发放训练集前 32 条和验证集前 8 条，运行 4 个优化步，每 2 步验证并保存检查点，按最低验证损失导出 LoRA 适配器。 [Qwen Base](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)

## ModelScope 备用入口

在魔搭社区的「我的 Notebook」里启动一个 **NVIDIA GPU** 实例，选用自带 CUDA 和 PyTorch 2.6 或以上的 Python 镜像。GPU 规格、额度和可选镜像以实例页面为准。 [魔搭 Notebook 入口](https://modelscope.cn/my/mynotebook) · [官方 Notebook 指南](https://www.modelscope.cn/posts/434591)

1. 在 JupyterLab 上传并解压项目到 `/mnt/workspace/llm-finetuning`。保留 `scripts/`、`configs/`、`notebooks/`、`requirements-modelscope.txt` 和 `train/` 的层级。`train/` 包含三份训练 JSONL 及各自的 `*_ids.csv`。需要跑诊断推理时再上传 `benchmark/` 的 dev 与提示文件。
2. 打开 [modelscope_run.ipynb](notebooks/modelscope_run.ipynb)。按实际位置修改 `PROJECT_ROOT` 和 `TRAIN_DIR`，保持 `RUN_MODE = 'check'` 跑全部单元格。检查成功时默认在 `runs/modelscope/check/` 生成 `env.json`（`errors` 为空且 `tensor_check` 为 `true`）和 `model_source.json`。这一模式只下载 tokenizer 和配置，复用实例自带 PyTorch，并检查单卡 CUDA 与选定精度。
3. 把模式改为 `smoke` 再执行全部单元格。首次训练下载约 0.99 GB 的 Base 权重，默认存入 `/mnt/workspace/model-cache/Qwen2.5-0.5B`。用 `runs/modelscope/smoke/metrics.json` 确认四个优化步和有限的验证损失，并检查 `adapter/adapter_model.safetensors` 与 `encoding_preview.json`。已有同版本模型快照时，可填写 `MODEL_DIR` 并设 `DOWNLOAD_MODEL = False`，本地文件一样会校验。离线装依赖可填 `WHEEL_DIR`；依赖已齐备时也可设 `INSTALL_REQUIREMENTS = False`。 [魔搭官方 Base](https://modelscope.cn/models/Qwen/Qwen2.5-0.5B)
4. 冒烟通过后切换 `train`。默认加载 `configs/train_initial.json`，用全部 2,000 条初始训练和 200 条验证样本，训练 2 轮，有效 batch 16，每 125 个优化步验证并保存，输出到 `runs/modelscope/sft_initial/`。阶段三根据 dev 结果准备调整集后，设置 `TRAIN_FILE` 指向调整后的 JSONL，旁边保留同名 `*_ids.csv`，默认输出到 `sft_adjusted/`。

备用入口从魔搭提交 `e332bac62ed3c70fed5412a1cb5883c36efc4015` 下载文件，对权重、配置及 tokenizer 的 SHA-256 逐项核验。这七个文件与 Kaggle 入口使用的 Hugging Face revision 一致。`model_source.json` 会记录快照来源与本次实测校验的文件。 [魔搭模型版本](https://modelscope.cn/models/Qwen/Qwen2.5-0.5B/files) · [Hugging Face 模型版本](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)

**保存与交接。** 在停止或释放实例前，用 JupyterLab 下载对应运行目录。也可在项目根目录的终端打包正式训练目录。

```bash
tar -czf sft_initial.tar.gz -C runs/modelscope sft_initial
```

同一次 ModelScope 实验续训时，保留原运行目录和模型目录路径，填 `RESUME_CHECKPOINT` 指向其中完整的 `checkpoint-*`。从 Kaggle 切换到魔搭时，可以把已导出的 `adapter/` 交给 B，配合已校验的 Base 做推理；训练从魔搭的 Base 启动新运行。B 的推理命令应加 `--model-path /mnt/workspace/model-cache/Qwen2.5-0.5B --offline`，并将 `--adapter` 指向魔搭输出目录。

## Kaggle 上传与运行

1. 建立两个私有输入。代码输入保留 `scripts/`、`configs/` 和 `requirements-kaggle.txt` 的目录层级。数据输入保留 `train/` 以及其中三组 JSONL 和 `*_ids.csv`。如需联调 B，另附 `benchmark/` 中的 `dev_*`、`quick100_ids.csv` 和两个提示文件。正式测试材料留到最终评测。
2. 导入 [kaggle_run.ipynb](notebooks/kaggle_run.ipynb)，附加输入并在 Settings 选择 GPU。首个代码单元格填写 `PROJECT_ROOT` 和 `TRAIN_DIR`，对应实际挂载目录，分别包含 `configs/smoke.json` 和 `initial_train.jsonl`。Notebook 只使用第一张可见 GPU，沿用镜像自带的 PyTorch。联网时可直接安装依赖和读取官方模型。离线时填写本地模型挂载 `MODEL_DIR`，并在 `WHEEL_DIR` 提供与镜像相容的 wheel；依赖已齐备时可设 `INSTALL_REQUIREMENTS = False`。 [Kaggle Notebooks 文档](https://www.kaggle.com/docs/notebooks)
3. 保持 `RUN_MODE = 'check'` 执行 Notebook。通过时输出 `Environment check passed`，并写入 `/kaggle/working/runs/check/env.json`，其中包含 GPU、精度、实际张量运算结果、依赖版本和 tokenizer 检查。`errors` 应为空；缺包、CUDA 不可用或输入不全会使检查失败。
4. 改为 `RUN_MODE = 'smoke'` 执行。成功条件为 `runs/smoke/metrics.json` 的 `optimizer_steps` 等于 4、`best_validation_loss` 为有限数值、`adapter/adapter_model.safetensors` 存在。审阅 `encoding_preview.json` 中用于训练的提示与 `supervised_text`，JSON 目标应完整并以 `<|im_end|>` 结束。用 Notebook 的 **Save & Run All** 保存版本输出。交互会话内重新开跑时可改 `RUN_NAME`，从已有检查点继续则设置 `RESUME_CHECKPOINT`。 [Kaggle Notebooks 文档](https://www.kaggle.com/docs/notebooks)

## A 的脚本与产物

在代码根目录执行。Kaggle 用户可直接运行上述 Notebook。

```bash
python -m scripts.check_env --data-dir train --output-dir runs/check --check-tokenizer
python -m scripts.prepare_data --data-dir train --output-dir runs/audit --tokenize --max-length 4096
python -m scripts.train_sft --data-dir train --output-dir runs/smoke --config configs/smoke.json
```

| 产物 | 用途 |
| --- | --- |
| `check/env.json` | 检查实际运行镜像、GPU 和依赖 |
| `audit/data_stats.json` | 行数、调用数量分布、数据 SHA-256。开启 `--tokenize` 后含训练与验证长度、监督 token 数及超长行号 |
| `smoke/encoding_preview.json` | 抽检实际喂给模型的提示、监督目标和结束 token |
| `smoke/run_config.json`、`metrics.json` | 训练配置、数据指纹、实际训练与验证记录、参数比例、耗时和显存 |
| `smoke/adapter/` | 选定的适配器和 tokenizer，供 B 和同一 Base 加载 |
| `smoke/checkpoint-*` | 同一次实验的 Trainer 状态、适配器、优化器与调度器，可用于恢复 |

跨 Kaggle 会话恢复时，把上一次保存的完整运行目录复制到相同的可写输出路径，随后设置 `RESUME_CHECKPOINT` 指向其中的 `checkpoint-*`。恢复使用同一模型来源、精度、数据内容与训练配置。阶段三用新的输出目录从原始 Base 启动，使用 `--train-file` 指向审核完成的数据；同目录附同名 `*_ids.csv` 以核查与验证集的来源隔离。具体数据选取规则由诊断集错例决定。

本地已用随机初始化的小型 Qwen2 模型、官方 tokenizer 和课程数据跑通四步训练、验证与适配器导出，并用独立试跑核对续训结果。Kaggle 上的官方 0.5B 权重、GPU 精度和环境依赖以 Notebook 实跑结果为准。

## B 的交接接口

以下示例在代码根目录运行，使用训练产生的适配器。Base 冒烟使用同样命令并省略 `--adapter`，输出到另一目录。三个模型的正式解码参数须统一。

```bash
python -m scripts.predict --benchmark-dir benchmark --split dev --ids benchmark/quick100_ids.csv --limit 2 --max-new-tokens 32 --adapter runs/smoke/adapter --output runs/demo/predictions.jsonl
python -m scripts.score --benchmark-dir benchmark --split dev --predictions runs/demo/predictions.jsonl --output-dir runs/demo --allow-subset
python -m scripts.compare_runs --run base runs/base_demo/scores.jsonl --run smoke runs/demo/scores.jsonl --output runs/comparison.jsonl
```

- `predict.py` 已可载入 Base 或 LoRA，使用与训练相同的模板，从题目文件拼接提示并生成逐题 JSONL。字段含 `id`、`category`、`prompt`、`raw_output`、权重来源、精度和 token 预算。B 可在此扩展正式批处理和分段续跑。
- `score.py` 核对问答和预测 ID，解析答案开头完整调用数组。B 在 `inspect_prediction()` 实现课程判分，包括名称对齐、候选值、参数类型、多调用匹配和无需调用。当前 `correct` 为 `null`，`summary.json` 的 `format_only` 只报告格式检查。
- `compare_runs.py` 校验同题覆盖并对齐多个运行的逐题结果。B 补充准确率、错误分布和跨阶段变化统计。
