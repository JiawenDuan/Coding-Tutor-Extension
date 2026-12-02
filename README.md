# Coding-Tutor-Extension

本轮实验包含 4 个 OPD 训练和 10 个评测。两个原始模型和四个 SFT-200 teacher 参考评测可先运行，四个 OPD student 评测使用训练完成后保存的 adapter。

所有命令都在集群上、项目根目录 `/data/wangjian/Coding-Tutor-Extension` 下执行。

## 1. 提交 OPD 训练

每个 backbone 分别提交 task-aware 和 level-aware 两个训练作业。student 从原始 backbone 加一个新的 LoRA 开始训练。teacher 加载对应的 SFT-200 adapter 并冻结权重，在 task 模式下获得任务参考知识，在 level 模式下获得按模拟学生水平构造的缺失信息。

以下四次 `sbatch` 各提交一个训练作业。

```bash
cd /data/wangjian/Coding-Tutor-Extension
# Qwen3-8B
OPD_MODE=task  DATA_PATH=output/opd/Qwen3-8B/train.jsonl sbatch opd/opd_training.sh
OPD_MODE=level DATA_PATH=output/opd/Qwen3-8B/train.jsonl sbatch opd/opd_training.sh

# Llama-3.1-8B-Instruct
OPD_MODE=task \
BACKBONE_PATH=/data_old/models/Llama-3.1-8B-Instruct \
TEACHER_ADAPTER_PATH=/data/wangjian/Coding-Tutor-Extension-old/checkpoints/sft-Llama-3.1-8B-Instruct/checkpoint-200 \
DATA_PATH=output/opd/Llama-3.1-8B-Instruct/train.jsonl \
sbatch opd/opd_training.sh

OPD_MODE=level \
BACKBONE_PATH=/data_old/models/Llama-3.1-8B-Instruct \
TEACHER_ADAPTER_PATH=/data/wangjian/Coding-Tutor-Extension-old/checkpoints/sft-Llama-3.1-8B-Instruct/checkpoint-200 \
DATA_PATH=output/opd/Llama-3.1-8B-Instruct/train.jsonl \
sbatch opd/opd_training.sh
```

### 变量

| 变量 | 必填 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `OPD_MODE` | 是 | 无 | `task`（teacher 看到任务相关的 privileged 信息）或 `level`（teacher 看到学生水平信息） |
| `DATA_PATH` | 是 | 无 | 训练数据，`output/opd/<backbone>/train.jsonl` |
| `BACKBONE_PATH` | 否 | `/data/models/Qwen3-8B` | student 的 base 模型 |
| `TEACHER_ADAPTER_PATH` | 否 | `/data/wangjian/Coding-Tutor-Extension-old/checkpoints/sft-Qwen3-8B/checkpoint-200` | teacher 的 SFT adapter，必须和 backbone 配套 |
| `OUTPUT_DIR` | 否 | `checkpoints/OPD/<backbone 目录名>-opd-<OPD_MODE>` | 模型保存位置 |

`sbatch opd/opd_training.sh` 后面写的参数会原样传给 `opd/train_opd.py`。先用少量数据试跑时，记得换一个输出目录：

```bash
OPD_MODE=task DATA_PATH=output/opd/Qwen3-8B/train.jsonl OUTPUT_DIR=checkpoints/OPD/debug \
sbatch opd/opd_training.sh --max_train_samples 16
```

### 产出

```text
checkpoints/OPD/
  Qwen3-8B-opd-task/                 # 已完成，作业 3312，train_loss 0.1791
  Qwen3-8B-opd-level/                # 失败，待 debug，作业 3313
  Llama-3.1-8B-Instruct-opd-task/    # 已完成，作业 3314，train_loss 0.06971
  Llama-3.1-8B-Instruct-opd-level/   # 失败，待 debug，作业 3315
```

每个目录的根下是训练结束时的最终 adapter，另外每 100 步存一个 `checkpoint-N/`。level 两个目录目前没有 adapter。

### 异常（待 debug）

两个 level 训练都失败，task 训练用同一套代码跑完了。报错是 `vectorized_gather_kernel`：embedding 查表时 token id 超出词表。日志堆栈停在 `create_causal_mask`，这是 CUDA 异步报错，真正出错的是前面的 `embed_tokens`。Qwen（作业 3313）第 1 步就退出，Llama（作业 3315）跑到第 24 步退出。离线把 level 文本重新编码后，token id 都在词表内，非法 id 是运行时拼 batch 时出现的。日志在 `slurm-logs/tutor-opd-3313.err` 和 `slurm-logs/tutor-opd-3315.err`。复现时加 `CUDA_LAUNCH_BLOCKING=1`，并在进模型前打印 `input_ids` 里越界的值。

### 注意

- 必须在项目根目录下提交，脚本里用的是相对路径。
- 每个作业申请 2 张卡：student 在第一张，teacher 在第二张。
- Slurm 日志在 `slurm-logs/`，文件名是 `tutor-opd-<作业号>.out` 和同名的 `.err`。目录不存在时要先建好，否则作业提交后写不开日志。
- 同名目录已存在时重新提交，不会接着训练，而是从头再训一遍并写进同一个目录。
- `output/` 不进 git，所以 `output/opd/` 要单独拷到集群上。重新生成用 `python opd/prepare_dialogues.py`，它读的是 `output/dialogue/vanilla/first_iter/` 下的 SFT-200 对话；如果那个目录已经改名成 `vanilla0`，要先改脚本里的 `FIRST_ITER`。
- 训练数据只包含 80 个任务，另外 20 个任务在 `test.jsonl` 里，没有参与训练。

## 2. 提交评测

脚本：`scripts/run/submit_opd_eval.sh`。每个运行提交两个 Slurm 作业：

1. `dlg-<运行名>`：起 tutor 和 student 的 vLLM，生成对话（2 张卡）。
2. `post-<运行名>`：student 根据对话写代码，然后跑测试（1 张卡）。对话作业成功后才开始。

评测跑全部 100 个任务、三个学生水平（`low_level`、`med_level`、`high_level`）。

### 本轮的 10 个评测

每行包含两个运行，分别对应 Qwen3-8B 和 Llama-3.1-8B-Instruct。运行名也是结果目录名。

| 类别 | Qwen 运行名 | Llama 运行名 | 评测时的 tutor prompt | 状态 |
| --- | --- | --- | --- | --- |
| 原始模型基线（无 adapter） | `Qwen3-8B` | `Llama-3.1-8B-Instruct` | `base` | 已完成（对话、code gen、coding test） |
| SFT-200 teacher，任务参考信息 | `Qwen3-8B-sft-200-task-prompt` | `Llama-3.1-8B-Instruct-sft-200-task-prompt` | `task_teacher` | Qwen 和 Llama 都已完成 |
| SFT-200 teacher，学生缺失信息 | `Qwen3-8B-sft-200-level-prompt` | `Llama-3.1-8B-Instruct-sft-200-level-prompt` | `level_teacher` | Qwen 和 Llama 都已完成 |
| OPD student，task-aware 训练 | `Qwen3-8B-opd-task` | `Llama-3.1-8B-Instruct-opd-task` | `base` | 已完成（对话、code gen、coding test） |
| OPD student，level-aware 训练 | `Qwen3-8B-opd-level` | `Llama-3.1-8B-Instruct-opd-level` | `base` | 未跑（训练失败，还没有 adapter） |

结果在 `output/dialogue/vanilla_base/` 和 `output/student_posttest/vanilla_base/` 下，按组名 `backbone`、`teacher`、`opd` 再分运行名。

按下面的顺序分组提交。基线按运行名选中两个模型；脚本的整个 `backbone` 组还包含四个给原始模型加特权提示的额外运行（`Qwen3-8B-task-prompt`、`Qwen3-8B-level-prompt`、`Llama-3.1-8B-Instruct-task-prompt`、`Llama-3.1-8B-Instruct-level-prompt`），这四个也还没跑。

```bash
# 2 个原始模型基线
bash scripts/run/submit_opd_eval.sh Qwen3-8B Llama-3.1-8B-Instruct

# 4 个 teacher 参考评测，使用已有的两个 SFT-200 adapter
bash scripts/run/submit_opd_eval.sh teacher

# 4 个 student 评测，等四个 OPD 训练完成后提交
bash scripts/run/submit_opd_eval.sh opd
```

预定义运行找不到所需的 `adapter_config.json` 时，提交脚本会提示并跳过该运行。

### 测一个 checkpoint

```bash
bash scripts/run/submit_opd_eval.sh \
  --adapter checkpoints/OPD/Qwen3-8B-opd-task \
  --base /data_old/models/Qwen3-8B
```

| 选项 | 默认值 | 含义 |
| --- | --- | --- |
| `--adapter` | 必填 | LoRA adapter 目录，里面要有 `adapter_config.json` |
| `--base` | 必填 | adapter 对应的 base 模型目录 |
| `--name` | adapter 目录名 | 运行名，也是结果目录名。adapter 是 `…/X/checkpoint-100` 时默认为 `X-checkpoint-100` |
| `--group` | `opd` | 结果放在哪个组下 |
| `--prompt` | `base` | tutor 用的 prompt：`base`、`task_teacher`、`level_teacher` 等 |
| `--backend` | 从 base 目录名判断 | `qwen` 或 `llama` |

### 先看会提交什么

```bash
DRY_RUN=1 bash scripts/run/submit_opd_eval.sh Qwen3-8B Llama-3.1-8B-Instruct teacher opd
DRY_RUN=1 bash scripts/run/submit_opd_eval.sh --adapter <adapter 目录> --base <base 模型目录>
```

只打印每个运行的设置，不提交作业。第一次用建议先这样看一眼，再只提交一个运行试跑。

### 结果在哪

```text
output/dialogue/vanilla_base/<组>/<运行名>/<level>/simulated_dialogs.jsonl
output/student_posttest/vanilla_base/<组>/<运行名>/<level>/
  completion_lm.jsonl        student 的原始输出
  completion.jsonl           提取出来的代码
  dependency_results.jsonl   Recall 结果
  test_results.jsonl         Pass 结果
output/student_posttest/vanilla_base/<组>/<运行名>/test_progress.log
```

结果目录不用提前建。Slurm 日志在 `slurm-logs/`，文件名是 `dlg-<运行名>-<作业号>.out` 和 `post-<运行名>-<作业号>.out`；同一目录下的 `<作业号>-tutor.log` 和 `<作业号>-student.log` 是两个 vLLM 的日志。

### 注意

- **已有结果不会重跑。** 对话、代码生成、测试都是断点续跑的。同一个运行名下如果已经有结果，会直接沿用。重训后复测要换运行名（`--name`），或者先移走 `output/dialogue` 和 `output/student_posttest` 下的同名目录。脚本发现同名目录时会提示。
- **post 作业是排队跑的。** 跑测试会原地改写 EvoCodeBench 的源码目录，两个 post 作业同时跑会互相污染结果。脚本会把新的 post 作业排在你队列里已有的 post 作业之后。不要绕过脚本手动同时跑两个。
- **adapter 和 base 必须配套。** Qwen3-8B 和 Llama-3.1-8B 的 LoRA 形状相同，挂错了也能加载，只会得到一个错的模型。`--adapter` 模式下，adapter 记录的 base 和 `--base` 的目录名不一致时会拒绝提交；确认是同一个模型只是目录不同，加 `ALLOW_BASE_MISMATCH=1`。

### 路径设置

脚本里的默认路径可以用环境变量覆盖：

| 变量 | 默认值 |
| --- | --- |
| `QWEN_BASE` | `/data_old/models/Qwen3-8B` |
| `LLAMA_BASE` | `/data_old/models/Llama-3.1-8B-Instruct` |
| `QWEN_SFT` | `/data/wangjian/Coding-Tutor-Extension-old/checkpoints/sft-Qwen3-8B/checkpoint-200` |
| `LLAMA_SFT` | `/data/wangjian/Coding-Tutor-Extension-old/checkpoints/sft-Llama-3.1-8B-Instruct/checkpoint-200` |
| `OPD_DIR` | `checkpoints/OPD` |
| `STUDENT_MODEL_PATH` | `/data_old/models/Mixtral-8x7B-Instruct-v0.1-AWQ` |

项目根目录 `/data/wangjian/Coding-Tutor-Extension` 写死在脚本开头的 `ROOT` 里，换位置要改这一行。

训练脚本的 Qwen 默认路径是 `/data/models/Qwen3-8B`，评测脚本是 `/data_old/models/Qwen3-8B`。提交前确认集群上实际用的是哪一个，另一个用环境变量改掉。
