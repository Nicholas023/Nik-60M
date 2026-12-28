# Nik-60M｜从零训练的 59.49M 参数中文语言模型

Nik-60M 是一个稠密、仅解码器的 Transformer。主预训练使用 **12 亿 token**，随后用约 **1 亿 token** 将上下文从 1,024 扩展到 4,096。另从 8192 上下文扩展基座训练 R2。公开的 18 个检查点覆盖基座、对话、短推理、多轮回忆、向量检索与多任务分类。

[训练报告](https://huggingface.co/NicholasKin/Nik-60M/blob/main/REPORT.md) · [GitHub 源码](https://github.com/Nicholas023/Nik-60M) · [全部权重](https://huggingface.co/NicholasKin/Nik-60M/tree/main) · [短推理 Release](https://github.com/Nicholas023/Nik-60M/releases/tag/v1.1.0-preview.3) · [24K 分词器](https://huggingface.co/NicholasKin/Nik-60M/resolve/main/tokenizer/nik24k.model)

## R2.1-Context · 收官研究版

[权重](https://huggingface.co/NicholasKin/Nik-60M/resolve/main/context-v1.1.0-preview.5/nik60m-r21-context.pt) · [更新脚本与评测](https://github.com/Nicholas023/Nik-60M/releases/tag/v1.1.0-preview.5)

从 R2-Long 续训 616 步，20,010 条合成样本，1,796,535 个非填充 token。对比原版与新版（含系统提示）：多轮信息更新从 1/16 提升到 16/16，24 项核验的过程与答案均保持 4/4。面对正确和错误的算术质疑，新版分别仅答对 3/16、2/16。插入 1200、4200、7200 token 干扰后各找回一次目标物品，不代表稳定的通用 8K 记忆。

使用方法：解压 [preview.4 完整包](https://github.com/Nicholas023/Nik-60M/releases/tag/v1.1.0-preview.4) 到新目录，按包内说明安装依赖。将本版的 `nik_engine.py`、`nik_studio.py` 替换到该副本根目录，并放入 `nik60m-r21-context.pt`。运行 `python -X utf8 nik_studio.py --context --device auto`；不加 `--context` 仍用 R2-Long。沿用非商业许可和第三方署名要求。

## R2 · 原生思考标签与 8192 上下文

[R2-Long（默认）](https://huggingface.co/NicholasKin/Nik-60M/resolve/main/studio-v1.1.0-preview.4/nik60m-r2-long.pt) · [R2-Short](https://huggingface.co/NicholasKin/Nik-60M/resolve/main/studio-v1.1.0-preview.4/nik60m-r2-short.pt) · [Studio 完整包](https://github.com/Nicholas023/Nik-60M/releases/tag/v1.1.0-preview.4)

8K 基座（RoPE θ=400000）→ Short → Long。两版在 704 道合成留出题上均完整生成 `<think>...</think>` 和正文，Short 答对 254 题，Long 答对 252 题。Long 在 16 道同模板新记录核验题上均生成 480 token 的正确过程和答案；普通短题思考中位数仅 11 token，不代表通用长推理。

新版 Studio 默认 R2-Long，思考折叠，历史只回传问答。下载 Nik-Studio-R2.zip 并解压到新目录，按 STUDIO.md 安装依赖。权重仅限非商业研究，沿用模型许可与第三方署名要求。

## 01　模型架构与训练

| 组件 | 配置 |
|---|---|
| 主干 | 59,489,792 参数，15 层，隐藏维度 512，RMSNorm，因果自注意力 |
| GQA | 8 个查询头共享 4 组 K/V，每头 64 维 |
| 前馈层 | SwiGLU，中间维度 1,536 |
| 词表 | SentencePiece BPE，24,000 项，byte fallback |
| 权重共享 | 输入词嵌入与输出投影绑定，24,000 × 512 = 12.288M 参数，约占 20.7% |
| 位置编码 | RoPE，主训练 θ = 10,000，4K 扩展 θ = 100,000 |

主训练分广谱预训练（75%）、提高质量及逻辑与代码占比（15%）、偏对话退火（10%）。按计划混合比例，中文约 85%，英文约 9.3%，代码与配置约 5.8%。在单张 RTX 3050 Ti Laptop（4 GB）上使用 BF16、梯度检查点和 AdamW 训练。

| 权重下载 | 训练量 | 验证窗口 | Loss ↓ | PPL ↓ |
|---|---:|---:|---:|---:|
| [Base](https://huggingface.co/NicholasKin/Nik-60M/resolve/main/nik60m-base-1.2b.pt) | 24,415 步 · 1,200,046,080 token | 1,024 | 3.48803 | 32.721 |
| [Context 4K](https://huggingface.co/NicholasKin/Nik-60M/resolve/main/nik60m-ctx4k.pt) | 续训 3,051 步 · 99,975,168 token | 4,096 | 2.82422 | 16.848 |

**扩窗的收益与代价。** 上表两行的验证窗口不同。固定在同一 4K 验证集，扩展前后 loss 从 5.02416 降到 2.82422；回到原 1K 验证集，loss 从 3.48803 升到 3.59029。公开的长上下文基座是 4K，不是 8K。

## 02　短思维链：写出中间步骤能改善答案吗？

从 Chat v2.1 出发，两个分支使用相同的程序合成问题。[direct](https://huggingface.co/NicholasKin/Nik-60M/resolve/main/reasoning-v1.1.0-preview.3/nik60m-r1-direct.pt) 只监督最终答案，[short](https://huggingface.co/NicholasKin/Nik-60M/resolve/main/reasoning-v1.1.0-preview.3/nik60m-r1-short.pt) 在答案前增加简短的计算、证据或判断依据。两者都用 ChatML，不依赖 `<think>` 标签。

**同一条输入的本机贪心解码实录**

```text
用户    小明带了手表，小红带了雨伞，小林带了水杯。请找出小红携带的物品。
Direct  答案：手表。
Short   记录中写着小红带了雨伞。答案：雨伞。
```

这个样例展示了证据提取，不代表算术可靠。另一次输入“计算：2+3”，Short 输出了 `2+3=7。答案：7。`。过程与结论一致，也可能一起出错。

### 704 题同题对照

| 检查点 | 答对 | 严格准确率 | 平均生成 token | 达到上限 | 通用对话验证 loss ↓ |
|---|---:|---:|---:|---:|---:|
| Chat v2.1 | 0 | 0.00% | 21.82 | 184 | 3.2422 |
| R1-Direct | 137 | 19.46% | 5.78 | 0 | 3.3563 |
| R1-Short | 242 | **34.38%** | 15.76 | 3 | 3.3623 |

测试集先于训练集生成，保留测试题及构造键，11 类各 64 题。贪心解码最多 48 token；取最后一个“答案：”之后的文本，没有标记则取整段，去除首尾空白和末尾指定标点后精确匹配。达到上限判错，不给过程分。Chat v2.1 未针对答案格式微调，0 分不等于完全没有答题能力。

| 任务（每项 64 题） | Direct 答对 | Short 答对 | 差值 |
|---|---:|---:|---:|
| 四则运算 | 3 | 5 | +2 |
| 物品增减 | 0 | 4 | +4 |
| 传递排序 | 64 | 44 | -20 |
| 时刻推算 | 2 | 1 | -1 |
| 阈值规则 | 2 | 44 | +42 |
| 单位换算 | 9 | 13 | +4 |
| 记录提取 | 26 | 59 | +33 |
| 信息不足判断 | 22 | 64 | +42 |
| 算式组合留出 | 5 | 7 | +2 |
| 数值范围外推 | 0 | 0 | 0 |
| 增加运算步骤 | 4 | 1 | -3 |

Short 比 Direct 多答对 **105 题**，平均输出长度约为 2.7 倍。规则、信息不足判断、记录提取三项合计多答对 117 题，其余八项合计少答对 12 题。特别是传递排序从 64 降到 44，数值外推两者均为 0。这里测的是同一生成器下的模板迁移，不是开放域推理基准。

## 03　对话、证据与跨轮回忆

| 权重下载 | 训练目标与观测 |
|---|---|
| [Chat v1](https://huggingface.co/NicholasKin/Nik-60M/resolve/main/nik60m-chat-sft.pt) | 角色对话 SFT；通用验证 loss 4.0248。 |
| [Chat v2](https://huggingface.co/NicholasKin/Nik-60M/resolve/main/nik60m-chat-sft-v2.pt) | 混入通用问答与寒暄；第二轮通用 loss 3.1678，角色对话 3.1515。 |
| [Chat v2.1](https://huggingface.co/NicholasKin/Nik-60M/resolve/main/nik60m-chat-sft-v2.1.pt) | 清理 2,312 条拒绝风格样本，增加 2,418 条身份与能力问法。通用 loss 3.2421，角色对话 3.1252。旧版聊天模型针对常见问法改善，并非通用 loss 最低。 |
| [ev31](https://huggingface.co/NicholasKin/Nik-60M/resolve/main/reasoning-v1.1.0-preview.3/nik60m-r1-ev31.pt) | 从 Short 继续微调，根据输入记录提取指定实体的值，目标是只回答案。 |
| [rec160](https://huggingface.co/NicholasKin/Nik-60M/resolve/main/reasoning-v1.1.0-preview.3/nik60m-r1-rec160.pt) | 两轮购买物品回忆；新物品专项严格匹配 48/48。 |
| [dual162](https://huggingface.co/NicholasKin/Nik-60M/resolve/main/reasoning-v1.1.0-preview.3/nik60m-r1-dual162.pt) | 双向回忆；历史成对测试 33/36，新措辞 3/12。 |
| [mix167](https://huggingface.co/NicholasKin/Nik-60M/resolve/main/reasoning-v1.1.0-preview.3/nik60m-r1-mix167.pt) | 混合问法与代词；普通追问中 22/24 仍只复述物品。 |

后三项是不同的开发回归任务，不能按分数直接排名。它们从当前输入的历史轮次中回忆信息，不具备跨会话持久记忆。R1 系列中需要显式过程时请选择 Short。

## 04　向量检索与决策分类

初版 [Embedding](https://huggingface.co/NicholasKin/Nik-60M/resolve/main/nik60m-embedding.pt) 使用 512 维均值池化，同源验证 R@1 为 98.75%，但外部课本检索 Top-1 只有 17.5%（BM25：70%）。同源样本的词面重叠会高估迁移能力。v4 使用中文推断、问句匹配等监督，v5a 从 v4 继续训练。

| 权重下载 | 直接问法 | 间接问法 | CMRC 纯向量 Top-1 | 与 BM25 混合 Top-1 |
|---|---:|---:|---:|---:|
| [Embedding v4](https://huggingface.co/NicholasKin/Nik-60M/resolve/main/studio-v1.1.0-preview.2/nik60m-embedding-v4.pt) | 22/24 | **18/24** | 38.57% | 73.48% |
| [Embedding v5a](https://huggingface.co/NicholasKin/Nik-60M/resolve/main/studio-v1.1.0-preview.2/nik60m-embedding-v5a.pt) | 22/24 | 16/24 | **42.21%** | **74.08%** |

日常记忆集为 24 条记录、48 条开发查询。CMRC 2018 使用开发集固定窗口，衡量正确窗口是否排第一，不是生成答案的准确率。混合检索仅为离线实验。

[Decision](https://huggingface.co/NicholasKin/Nik-60M/resolve/main/nik60m-decision.pt) 在共享主干上接 9 个分类头，预测语气、策略、视角等弱标签。同源验证中语气准确率 38.87%、策略 45.05%；60 条新场景分别为 33.3%、48.3%。部分世界设定标签接近随机，不能把 softmax 分数当作校准置信度。

## 05　本地推理与文件格式

权重采用自定义 PyTorch GPT 结构，不是 Transformers 的 `AutoModel` 目录。下面用 [Hugging Face 仓库根目录](https://huggingface.co/NicholasKin/Nik-60M/tree/main) 的 `src/`、`config.py` 和 `tokenizer/nik24k.model`，将 Short 权重下载到根目录。

```bash
python -m pip install torch sentencepiece==0.2.3
python -X utf8 src/chat.py --ckpt nik60m-r1-short.pt --max-context 1024 --temperature 0 --prompt "小明带了手表，小红带了雨伞，小林带了水杯。请找出小红携带的物品。"
```

[Nik Studio 完整包](https://github.com/Nicholas023/Nik-60M/releases/tag/v1.1.0-preview.4) 默认 R2-Long，保留纯向量检索。[安装说明](https://huggingface.co/NicholasKin/Nik-60M/blob/main/studio-v1.1.0-preview.4/STUDIO.md)。

## 许可与来源

Studio [原创软件](https://huggingface.co/NicholasKin/Nik-60M/blob/main/studio-v1.1.0-preview.2/LICENSE)、[精选模型及分词器](https://huggingface.co/NicholasKin/Nik-60M/blob/main/studio-v1.1.0-preview.2/MODEL_LICENSE.md) 与上述六个 R1 实验权重仅供非商业研究，商用须另行取得书面许可。历史版本沿用原有条款，不追溯变更。参见[第三方数据来源、署名与限制](https://huggingface.co/NicholasKin/Nik-60M/blob/main/studio-v1.1.0-preview.2/THIRD_PARTY.md)。
