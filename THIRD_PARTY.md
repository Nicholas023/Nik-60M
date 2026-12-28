# Nik Studio · 许可与第三方来源

原创软件按 [Nik Studio 非商业软件许可](LICENSE) 提供，精选权重和分词器按[模型许可说明](MODEL_LICENSE.md)提供。本文件保留第三方来源、署名与已知条款，旧版本的既有权利和义务不变。

项目权利人确认：训练数据的获取和使用已按适用条件自行核实，符合其合规要求，并已授权发布本次精选检查点。该确认由权利人作出，本仓库不将其表述为独立的第三方法律审查或授权证明。

## 来源与已知第三方条款

- **Embedding v4、v5a**：v4 使用 OCNLI，v5a 从 v4 继续训练。Hu 等，OCNLI: Original Chinese Natural Language Inference（2020）。[原项目](https://github.com/CLUEbenchmark/OCNLI#license)声明 [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/)。使用镜像 suolyer/ocnli 和 dirtycomputer/OCNLI，按原文核验标签、筛选并构造训练对。保留署名与来源说明。
- **LCQMC**：Liu 等，2018，[论文](https://aclanthology.org/C18-1166/)。数据提供方为 Intelligent Computing Research Center, Harbin Institute of Technology, Shenzhen。[原始发布页](https://icrc.hitsz.edu.cn/info/1037/1146.htm)要求尊重隐私、在研究成果中注明提供方，数据仅限指定申请人或研究组用于研究，未经许可不得商用，条款以在线最新版为准。原文版权归百度知道作者；[镜像](https://huggingface.co/datasets/Tongjilibo/LCQMC)的 Apache-2.0 标签不能替代原始条款。
- **Chat v2.1**：使用中文 Alpaca GPT-4、[COIG-CQIA](https://huggingface.co/datasets/m-a-p/COIG-CQIA)、百科和角色对话等。COIG-CQIA 数据卡许可栏未明确；知乎、wikiHow 等子来源各有条款。中文指令数据按文件名对应 [GPT-4-LLM](https://github.com/Instruction-Tuning-with-GPT-4/GPT-4-LLM) 的 alpaca_gpt4_data_zh.json（未核对版本哈希）。其 Usage and License Notices 将数据标为 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)并限制研究用途；使用者应自行核对适用条件。
- **共享基座及 24K 分词器**：混合网页、百科、文学、对话、代码及项目资料，涉及 15 类输入。三阶段基座混合清单与分词器采样记录均覆盖中文网页、行业、百科、文学、开放角色对话、合成对话、网文、长篇小说、逻辑结构化、英文网页、英文文学、英文结构化、Python、JS/TS、配置与脚本。分词器输入统计为 192,595 行、150,340,063 字符；15 个非空分片合计与合并输入均为 365,383,238 字节。采样按各类文件顺序取至字符目标后打乱，训练器另设行长限制；以上为输入统计，不代表逐行均被采用。
- **CMRC 2018**（Cui 等，[论文](https://aclanthology.org/D19-1600/)）：用于检索评测；使用它训练的第193号权重不在本次发布清单。

## 分发边界

不打包训练语料、评测原文、私人记忆、运行环境或密钥。PyTorch 和 SentencePiece 由用户另行安装，分别适用上游许可。原始数据条款不当然等同于训练权重的条款，具体适用范围应结合对应条款判断。
