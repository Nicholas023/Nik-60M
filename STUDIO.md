# Nik Studio · v1.1.0-preview.4

使用 Python 3.12。先按 PyTorch 官网说明安装适合 CPU 或 CUDA 的 torch（测试版本 2.11.0），再运行 `python -m pip install sentencepiece==0.2.3`。Windows 双击 `Start-Nik.cmd`，其他平台运行 `python -X utf8 nik_studio.py`。可附加 `--device cpu` 或 `--no-browser`。程序仅监听本机，按 Ctrl+C 退出。

发布包分为纯软件包和完整离线包。纯软件包不含模型或分词器，需自行提供；完整包已包含本次发布的三个推理权重与分词器。使用时保留 `tokenizer/nik24k.model` 的相对位置，权重与启动脚本放在同一目录：

- `nik60m-r2-long.pt`：默认聊天，8192 上下文，默认生成上限 704 token，点击“查看思考”展开。只有最终答案进入历史。
- `nik60m-embedding-v4.pt`：日常记忆。
- `nik60m-embedding-v5a.pt`：文档检索候选。

首次安装依赖和获取文件需要网络，运行时无需联网。聊天只保留在当前网页。记忆仅手动保存，明文数据库位于 `~/.nik-studio.sqlite3`，不要保存秘密。搜索只按向量相似度返回原文，不会自动注入聊天，也不使用 BM25；分数不是可信度。模型可能答错、重复或提前结束。仅在可信的个人设备使用。

Windows 推荐先在解压目录运行 `python -m venv .venv`，用 `.venv\Scripts\python.exe -m pip` 安装上述依赖。启动器优先使用该环境，否则使用 PATH 中的 Python。可先用 `Start-Nik.cmd --help` 检查环境，再运行 `Start-Nik.cmd --device cpu --no-browser` 并打开终端显示的本机地址。

原创代码仅限非商业用途，详见 [软件许可](LICENSE)；精选权重和分词器按[模型许可说明](MODEL_LICENSE.md)提供。第三方来源与已知条款见[来源说明](THIRD_PARTY.md)。

## R2.1-Context · 收官研究版

[权重](https://huggingface.co/NicholasKin/Nik-60M/resolve/main/context-v1.1.0-preview.5/nik60m-r21-context.pt) · [更新脚本与评测](https://github.com/Nicholas023/Nik-60M/releases/tag/v1.1.0-preview.5)

从 R2-Long 续训 616 步，20,010 条合成样本，1,796,535 个非填充 token。对比原版与新版（含系统提示）：多轮信息更新从 1/16 提升到 16/16，24 项核验的过程与答案均保持 4/4。面对正确和错误的算术质疑，新版分别仅答对 3/16、2/16。插入 1200、4200、7200 token 干扰后各找回一次目标物品，不代表稳定的通用 8K 记忆。

使用方法：解压 [preview.4 完整包](https://github.com/Nicholas023/Nik-60M/releases/tag/v1.1.0-preview.4) 到新目录，按包内说明安装依赖。将本版的 `nik_engine.py`、`nik_studio.py` 替换到该副本根目录，并放入 `nik60m-r21-context.pt`。运行 `python -X utf8 nik_studio.py --context --device auto`；不加 `--context` 仍用 R2-Long。沿用非商业许可和第三方署名要求。
