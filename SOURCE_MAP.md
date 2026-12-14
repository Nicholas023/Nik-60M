# Nik-60M 数据来源映射（源盘点）

> 本文档落实 `DATA_PLAN.md` 中"尚未决定"的第一条：**预训练各大类对应的具体文件与子类细分**。
> 盘点对象：只读项目 `D:/DSH-Files-v2/15-模型训练/RP-300M`（rp_pretrain_pipeline）。
> 盘点时间：2026-12-14。**本文件只做盘点与对照，不改动 DATA_PLAN 的任何目标比例。**

## 一、口径说明

- 表中体积是**磁盘字节数**（JSONL 含字段包装，不是纯正文字符数）。
- RP-300M 的 `manifest.json` 里记录的 token 数是 **48K 词表**下测得的，**不能当作 Nik-60M 的 24K token 数**。
  24K 词表下同样文本的 token 数会明显偏多，两者不可直接比较。
- 因此本表只用于判断**"够不够、缺不缺"**，不用来算最终采样量。

## 二、DATA_PLAN 类别 → 源文件对照

| DATA_PLAN 类别 | 占总样本 | RP-300M 可用源 | 体积 | 状态 |
|---|---:|---|---:|---|
| Wiki / 百科 20% | 20% | `cleaned/wiki_clean.jsonl` | 1.88 GB | ✅ 有 |
| 行业资料、科普、长文 16% | 16% | `normalized/cn_industry.jsonl`<br>`normalized/cn_web.jsonl` | 4.41 GB<br>11.44 GB | ✅ 有 |
| 文学、散文及较高质量自然文本 16% | 16% | `cleaned/lit_clean.jsonl` | 3.81 GB | ⚠️ 见风险 R2 |
| 开源 RP 10% | 10% | `cleaned/open_rp_clean.jsonl` | 741 MB | ✅ 有 |
| 合成对话 10% | 10% | `dialogues/final_train.jsonl`（60.9 万条） | 3.38 GB | ✅ 有 |
| 网文 4% | 4% | `longdocs/webnovel_0.jsonl`<br>`longdocs/stitched_books.jsonl` | 1.08 GB<br>1.04 GB | ✅ 有 |
| 逻辑、格式化等其他 4% | 4% | `cleaned/logic_clean.jsonl` | 7.3 MB | ⚠️ 见风险 R3 |
| 英文网页 / 说明文 6% | 6% | `normalized/en_web.jsonl` | 7.35 GB | ✅ 有 |
| 英文小说 / 自然叙事 3% | 3% | `normalized/en_fiction.jsonl` | 346 MB | ⚠️ 见风险 R4 |
| 英文提示 / 字段名 / 结构化 3% | 3% | **无现成语料** | — | ❌ **缺** |
| Python 4% | 4% | `cleaned/code_clean.jsonl` | 74 MB | ✅ 有 |
| JavaScript / TypeScript 2% | 2% | **无现成语料** | — | ❌ **缺** |
| Shell / JSON / YAML / 正则 / 配置 2% | 2% | **无现成语料** | — | ❌ **缺** |

合计缺口：**7% 的 tokenizer 样本没有任何现成语料**（英文结构化 3% + JS/TS 2% + Shell/配置 2%）。

## 三、RP-300M 有、但 DATA_PLAN 没有对应的类别

| RP-300M 类别 | 体积 / 48K token | 问题 |
|---|---|---|
| `cn_web` | 11.44 GB / 2.06 B | Fineweb-Edu-Chinese 教育向网页，**是"行业/科普/长文"最对口的料**，但方案里没有独立槽位 |
| `cn_intimate` | 6.70 GB / 1.50 B | 中文言情/亲密向长文，方案 13 个类别里**完全无归属** |
| `en_fanfic` | 0（空目录） | 拉取失败，无数据 |

## 四、风险项

**R1｜`longdocs` 类别名不副实，且内嵌 RP 数据**
`pack` 把 `longdocs/*.jsonl` 整体当一个类别，但实际三份文件性质完全不同：

- `s2_stitched_32k.jsonl`（2.73 GB）＝ **RP 对话 32K 拼接**，属于对话类，不是长文档；
- `stitched_books.jsonl`（1.04 GB）＝ 长篇网文（样例为《种田文系列·无尽相思风》）；
- `webnovel_0.jsonl`（1.08 GB）＝ 网文。

若 Nik-60M 直接沿用这个类别当"行业科普长文"，会把**大量 RP 对话和网文错判成科普长文**，
并与"开源 RP / 合成对话"两类重复计数。→ Nik-60M 必须**逐文件重新归类**，不能按目录整体映射。

**R2｜`lit` 混入网文**
`lit_clean.jsonl` 的样例（`source=novel_text`）是"穿越+系统"网文，不是"文学/散文"。
`lit_clean` 由 `.lit_parts` 下 8 个来源混合而成，其中 `novel_text`、`pretrain_zh` 偏网文，
与方案中单列的"网文 4%"存在**分类串味**。→ 需要做来源级拆分，不能整文件归入文学。

**R3｜逻辑/格式化语料体量偏小**
`logic_clean.jsonl` 仅 7.3 MB（样例为公务员行测题）。对 tokenizer 训练而言绝对量够用，
但内容单一（几乎只有行测题库），代表性不足，缺少表格、公式、Markdown 结构、代码外的格式化文本。

**R4｜英文小说只有公版古典**
`en_fiction` 来自 `manu/project_gutenberg`，是公版经典文学，**不是现代英语自然叙事**。
语域与聊天机器人实际要用的现代英文差距较大。

**R5｜代码语料是纯 Python**
`code` 类别来自 `jon-tow/starcoderdata-python-edu` 与 `codeparrot-clean`，**100% 是 Python**。
方案的 JS/TS 2% 与 Shell/JSON/YAML/正则/配置 2% 完全无来源。

## 五、结论

1. **13 个类别里 10 个有可用源**，中文侧（Wiki、RP、合成对话、网文、行业）覆盖良好。
2. **3 个类别零来源**，缺口占 7%：英文提示/结构化、JS/TS、Shell/配置。
   这三类恰好都是**小体积、易采集**的（项目自身的 prompts、chat template、配置文件、仓库里的 .ts/.json/.yaml 即可）。
3. **2 个类别需要重新归类**（R1 longdocs、R2 lit），否则会把 RP 和网文算进科普长文/文学。
4. **cn_web 与 cn_intimate 无归属**，需你决定是否在方案里加槽位，还是并入现有类别。

按 `DATA_PLAN.md` 原则"若数据实际构成不符，应回来讨论，不要静默改变目标比例"，
以下三点需要你拍板后再继续：

- **A. cn_web（11.4 GB 教育向网页）**：并入"行业/科普/长文"，还是单列一类？
- **B. cn_intimate（6.7 GB 亲密向长文）**：并入"文学/散文"，并入"对话与 RP"，还是单列？
- **C. 7% 缺口**：同意用"项目自身素材 + 仓库配置/前端代码"补齐，还是另行指定来源？
