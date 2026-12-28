# Nik-60M · Nik Studio

**新增 · Nik-60M-Reasoning v1.1.0-preview.3**：[GitHub 下载](https://github.com/Nicholas023/Nik-60M/releases/tag/v1.1.0-preview.3) · [Hugging Face 权重与用法](https://huggingface.co/NicholasKin/Nik-60M/tree/main/reasoning-v1.1.0-preview.3)。六个非商业研究检查点，想看短思考请选 `short`；普通聊天仍用下方 Studio 完整包。

**一个可以在普通个人电脑上离线运行的中文小模型，以及自带聊天与语义记忆检索的本地 Web 工作台。**

59.5M 参数（d=512 / 15 层 / 8Q·4KV GQA / FFN 1536 / SwiGLU / RMSNorm / RoPE / 权重绑定 / 24K SentencePiece）。模型训练已经冻结，不再追加训练；项目进入产品交付阶段。

## 立即下载

| 平台 | 版本 | 内容 |
|---|---|---|
| [GitHub Release v1.1.0-preview.2](https://github.com/Nicholas023/Nik-60M/releases/tag/v1.1.0-preview.2) | 完整离线预览版 | `Nik-Studio-v1.1.0-preview.2-full.zip`：Web UI、启动器、Chat v2.1、Embedding v4/v5a、24K 分词器、许可与说明 |
| [Hugging Face · studio-v1.1.0-preview.2](https://huggingface.co/NicholasKin/Nik-60M/tree/main/studio-v1.1.0-preview.2) | 同版本独立目录 | 同上文件的目录形式，可单独下载精选推理权重与分词器 |
| [GitHub Release v1.1.0-preview.1](https://github.com/Nicholas023/Nik-60M/releases/tag/v1.1.0-preview.1) | 纯软件预览版 | 旧版 Web UI 候选包，不含模型；历史版本保留 |
| [GitHub Release v1.0.0](https://github.com/Nicholas023/Nik-60M/releases/tag/v1.0.0) | 历史研究预览 | Base 1.2B、Context 4K、旧 Chat/Embedding/Decision 权重，保留不覆盖 |

三个模型权重均为**重新导出的推理检查点**（只含推理权重与配置），与早期 238MB 训练检查点同名但字节不同；请以各版本目录内的清单为准，不要混放覆盖。

## Nik Studio Web UI

- **聊天**：默认 Chat v2.1，多轮对话、新建对话、32/64/128 生成长度。
- **记忆库**：手动保存、查看、删除；按向量相似度检索并显示原始记忆文本。
- **双检索模型**：Embedding v4 定位日常记忆，v5a 为文档检索候选。
- **本地优先**：服务只监听 `127.0.0.1`，记忆写入当前用户目录的明文 SQLite（`~/.nik-studio.sqlite3`），不调用外部 API。
- **CPU / CUDA**：支持自动选择，也可显式指定。

### 快速启动

1. 解压完整包，进入 `Nik-Studio-v1.1.0-preview.2` 目录。
2. 安装 Python 3.12、PyTorch（本机测试 2.11.0+cu130，CPU 版亦可）和 SentencePiece：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install sentencepiece==0.2.3
.\Start-Nik.cmd --device cpu
```

也可以直接运行 `python -X utf8 nik_studio.py --device auto`。Windows 下双击 `Start-Nik.cmd` 即可；启动器优先使用同目录 `.venv`。程序会打印本机访问地址并尝试打开默认浏览器。首次安装依赖需要网络，之后可离线推理。详细说明见 [STUDIO.md](https://huggingface.co/NicholasKin/Nik-60M/blob/main/studio-v1.1.0-preview.2/STUDIO.md)。

### Python API

在完整包目录中：

```python
from nik_engine import Nik

nik = Nik(device="auto")
print(nik.chat("你叫什么名字？"))
notes = ["我喜欢咖啡。", "备用钥匙在鞋柜。"]
print(nik.search("备用钥匙在哪？", notes, version="4"))
print(nik.embed(["你好", "很高兴认识你"]).shape)
```

Studio 的检索只做向量排序，**不是 BM25 混合检索**；相似度分数只用于排序，不代表事实正确概率。聊天与记忆库相互独立，不会自动把聊天内容写入长期记忆或把检索结果注入对话。

## 精选检查点与实测

| 模型 | 权重文件 | 产品定位 | 已验证表现 |
|---|---|---|---|
| Chat v2.1 | `nik60m-chat-sft-v2.1.pt` | 默认聊天 | general-only val loss 3.24210；能回答自我介绍等常见问法，但知识问答、指令跟随与多轮事实复述仍不稳定 |
| Embedding v4 | `nik60m-embedding-v4.pt` | 日常语义记忆 | 开发集日常记忆直接问法 22/24、间接问法 18/24；CMRC 固定窗口纯向量 Top1 38.57%，与 BM25 混合 73.48% |
| Embedding v5a | `nik60m-embedding-v5a.pt` | 文档检索候选 | 日常直接 22/24、间接 16/24；CMRC 纯向量 Top1 42.21%，与 BM25 混合 74.08%（Top5 93.33%） |
| Nik-24K | `tokenizer/nik24k.model` | 分词器 | 24,000 词表，SentencePiece BPE + byte fallback |

说明：

- 24 条日常记忆及 48 条查询是开发回归集，不是独立盲测；CMRC 2018 成绩是公开开发集检索指标，不是生成式问答准确率。
- Studio 只使用纯向量检索，因此不宣称上述混合检索成绩；混合结果用于说明模型与字面检索的互补价值。
- 8K 长上下文、Decision 分支与第193号权重均不在本次发布清单；未验收或未发布的权重保留在本地。

## 许可与来源

- 原创软件代码：[Nik Studio 非商业软件许可](https://huggingface.co/NicholasKin/Nik-60M/blob/main/studio-v1.1.0-preview.2/LICENSE)，自定义源码可见许可，仅限非商业用途，商业使用需另行书面许可。
- 本次精选权重及分词器：[模型与分词器许可](https://huggingface.co/NicholasKin/Nik-60M/blob/main/studio-v1.1.0-preview.2/MODEL_LICENSE.md)，按非商业条件发布；不改变第三方条款。
- 数据来源、署名及已知第三方条款：[THIRD_PARTY.md](https://huggingface.co/NicholasKin/Nik-60M/blob/main/studio-v1.1.0-preview.2/THIRD_PARTY.md)。项目权利人已确认训练数据获取与使用符合其适用条件并授权本次发布；不代表独立第三方审查结论。
- 不打包训练语料、评测原文、私人记忆、运行环境或密钥；PyTorch、SentencePiece 等依赖适用各自许可。

## 局限

这是研究预览级的 59.5M 模型，不是通用大模型。它可能答错、重复或提前结束；请不要用于医疗、法律、金融等高风险决策。记忆库为本地明文存储，不要保存密码等秘密。

## 历史研发资料

早期研究过程、详细指标、长上下文扩展与实验记录仍在 [REPORT.md](REPORT.md)、[STATUS.md](STATUS.md)、[DESIGN_PROPOSAL.md](DESIGN_PROPOSAL.md) 和 [branches/README.md](branches/README.md)。这些记录描述的是相应历史版本，不代表当前产品已包含全部实验能力；模型训练已停止，旧权重不再覆盖。
