# Nik-60M 进度日志（自动执行）

> 最近更新：2026-12-14 22:15（Asia/Shanghai）

## 已完成
- [x] 工作区检查、源盘点、设计提案（DESIGN_PROPOSAL v1.1）
- [x] 本机环境安装到工作区 `env/`（Python 3.12.14 + torch 2.11.0+cu130），60M 基准：12,337 tok/s @ 2.83 GB（seq1024, mb12, 梯度检查点）
- [x] git 仓库初始化；`.gitignore` 排除 env/data/ckpt/logs 等大文件
- [x] 数据决策定稿（`pipeline/DECISIONS.md`）
- [x] 语料构建管线（`pipeline/01_build_corpus.py`）：15 类 + 验证集 + NSFW 段落过滤 + MinHash/哈希去重
- [ ] 语料构建完成（进行中）
- [ ] 24K 分词器训练
- [ ] tokenize + 三阶段混合打包
- [ ] 60M 模型训练（smoke → 1.2B 主跑）
- [ ] 基座评测
- [ ] Embedding 分支
- [ ] 决策分支

## 关键事实（实测）
- 语料构建目标：~2.26B 字符（15 类，含 10% 余量）；
- 训练目标：24,415 步 × 49,152 token = 1.200B token；按 12.3k tok/s ≈ 27h；
- 环境/数据/ckpt 都在工作区内；git 只跟踪代码与文档/小结果。