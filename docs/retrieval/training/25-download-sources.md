# 模型与数据集下载来源总表

**用途**：记录检索任务用到的每个模型和数据集**从哪个仓库、用什么命令下的、落在哪**，
避免重复下载和"这台机器上没有"的反复排查。

> 曾经踩过：`BAAI/bge-m3` 早在 2026-09-02 就在盘上，却又下了一次 4.3 GB。
> **动手下载前先 `ls -l /flagos-retrieval-models/` 和 `/flagos-retrieval-datasets/`。**

---

## 一、总体原则

| 项 | 约定 |
|---|---|
| **下载源** | 模型优先 ModelScope；ModelScope 没有的走 hf-mirror（HuggingFace 国内镜像） |
| **落盘路径** | `/flagos-retrieval-models/<name>/<name>`、`/flagos-retrieval-datasets/<name>/` |
| **为什么两级同名** | 训练配置里写死了 `/flagos-retrieval-models/bge-m3/bge-m3`，少一层就找不到 |
| **长任务** | 一律 `tmux`，不用 `ssh 'nohup ...'`（SSH 断开会被 systemd 清理 cgroup） |
| **并发下载** | ModelScope 单连接限速 ~130-155 kB/s，用 `tools/modelscope_parallel_download.py --workers 10` |

---

## 二、模型

### 2.1 三个检索模型（上游原始权重）

| 模型 | ModelScope ID | 大小 | 落盘路径 | 状态 |
|---|---|---|---|---|
| **Qwen3-Reranker-8B** | `Qwen/Qwen3-Reranker-8B` | 16 G | `.../Qwen3-Reranker-8B/Qwen3-Reranker-8B` | ✅ 09-02 已有 |
| **BGE-M3** | `BAAI/bge-m3` | 4.3 G | `.../bge-m3/bge-m3` | ✅ 09-02 已有 |
| **CLIP ViT-L/14** | `AI-ModelScope/clip-vit-large-patch14` | 6.4 G | `.../clip-vit-large-patch14/clip-vit-large-patch14` | ✅ 09-03 已有 |

```bash
# 单次下载（ModelScope 官方 CLI）
pip install -U modelscope
modelscope download --model BAAI/bge-m3 \
    --local_dir /flagos-retrieval-models/bge-m3/bge-m3

# 并发下载（推荐，10 连接）
python tools/modelscope_parallel_download.py BAAI/bge-m3 \
    --kind models --dest /flagos-retrieval-models/bge-m3/bge-m3 --workers 10
```

### 2.2 BGE-M3 三阶段检查点（复现论文三阶段必需）

论文的三阶段各有对应的发布权重，**这三份是复现/对齐论文的起点**：

| 阶段 | 仓库 | 含义 | 大小 | 落盘路径 |
|---|---|---|---|---|
| ① RetroMAE 之后 | `BAAI/bge-m3-retromae` | XLM-R 扩到 8192 + RetroMAE 预训练 | 1.2 G | `.../bge-m3-retromae/bge-m3-retromae` |
| ② 对比预训练之后 | `BAAI/bge-m3-unsupervised` | 1.2B 对比学习后的 dense-only | 4.6 G | `.../bge-m3-unsupervised/bge-m3-unsupervised` |
| ③ 统一微调之后 | `BAAI/bge-m3` | 三路（dense+sparse+multi-vector）最终模型 | 4.3 G | `.../bge-m3/bge-m3` |

```bash
python tools/modelscope_parallel_download.py BAAI/bge-m3-retromae \
    --kind models --dest /flagos-retrieval-models/bge-m3-retromae/bge-m3-retromae --workers 10

python tools/modelscope_parallel_download.py BAAI/bge-m3-unsupervised \
    --kind models --dest /flagos-retrieval-models/bge-m3-unsupervised/bge-m3-unsupervised --workers 10
```

> **`bge-m3-retromae` 里有个 `bge-m3-with-deocder/` 子目录**（BAAI 把 decoder 拼错了），
> 那是带 RetroMAE decoder 的版本，阶段① 训练要用它；不带 decoder 的
> `pytorch_model.bin` 是纯 encoder，给阶段②③ 用。

---

## 三、数据集

### 3.1 验收/训练用的检索数据集（ModelScope）

| 数据集 | ModelScope ID | 大小 | 落盘路径 |
|---|---|---|---|
| **T²-Ranking**（BGE 微调 + reranker 训练 + 评测） | `sentence-transformers/t2ranking` | 2.4 G | `/flagos-retrieval-datasets/t2ranking/t2ranking` |
| **MSCOCO Captions**（CLIP 训练） | `clip-benchmark/wds_mscoco_captions2017` | 20 G | `.../wds_mscoco_captions2017/wds_mscoco_captions2017` |
| **LCQMC**（BGE 继续预训练） | `C-MTEB/LCQMC` | 1.2 G | `/flagos-retrieval-datasets/lcqmc` |
| **Flickr30K**（CLIP 继续预训练） | `lmms-lab/Flickr30K` | 4.4 G | `/flagos-retrieval-datasets/flickr30k` |
| **MS MARCO**（reranker 继续预训练） | `mteb/MSMARCO` | 3.4 G | `/flagos-retrieval-datasets/msmarco` |
| **LAION CC12M**（CLIP 预训练，替代 WIT） | `laion/conceptual-captions-12m-webdataset` | **109.8 G** | `/flagos-retrieval-datasets/laion-cc12m/data` |

> **LAION CC12M 说明**（2026-11-23 加入）
>
> | 项 | 值 |
> |---|---|
> | 规模 | **1200 万图文对**，97 个 `.tar` 分片（每个约 1.1 GB）|
> | 格式 | **WebDataset**（`data/NNNNN.tar`，内含 jpg + txt 成对成员）|
> | **不要解压** | `ClipTarDataset` 直接流式读 tar；解压只会多占 110 GB 且更慢 |
> | 替代什么 | CLIP 论文的 **WIT 4 亿对**（未公开、连 URL 清单都没有）|
> | **差距** | **CC12M 只有 WIT 的 3%**（1200 万 vs 4 亿）|
>
> ⚠️ 用 CC12M 预训练出的 CLIP，**零样本指标不能和论文的 58.4% 对标**。
> 论文 WIT 是 4 亿对且由 OpenAI 自建；CC12M 是公开可得的最大替代之一。
> 结果只能声称"链路可跑通 + 跨平台一致"。
>
> ```bash
> python tools/modelscope_parallel_download.py \
>     laion/conceptual-captions-12m-webdataset \
>     --kind datasets --dest /flagos-retrieval-datasets/laion-cc12m --workers 12
> ```
>
> 97 个分片可做**文件级并发**，实测 **~36 MB/s**，远快于单文件顺序下载。

```bash
# 批量（推荐，含排队与重试）
bash examples/retrieval/download-continual-pretrain.sh

# 单个 + 并发
python tools/modelscope_parallel_download.py lmms-lab/Flickr30K \
    --dest /flagos-retrieval-datasets/flickr30k --workers 8
```

> MS MARCO 是 MTEB 的三张表（corpus/queries/qrels），**不是三元组**，
> 要先转格式：
> ```bash
> python tools/mteb_to_triplets.py \
>     --dataset-dir /flagos-retrieval-datasets/msmarco \
>     --out /flagos-retrieval-datasets/msmarco/triplets --max-queries 20000
> ```

### 3.2 BGE-M3 阶段③ 的 17 个微调数据集（**只能用 hf-mirror**）

| 项 | 值 |
|---|---|
| 仓库 | `Shitao/bge-m3-data`（HuggingFace **dataset**） |
| 内容 | `bge-m3-data.tar.gz`（**23.99 GB**）+ `MKQA_test-data.zip` |
| 覆盖 | 论文表 8 点名的 17 个数据集：MS MARCO、NQ、HotpotQA、TriviaQA、SQuAD、COLIEE、PubMedQA、SimCSE-NLI、DuReader、mMARCO-zh、**T2Ranking**、Law-GPT、cMedQAv2、NLI-zh、LeCaRDv2、Mr.TyDi、MIRACL、MLDR |
| ModelScope | ❌ **不存在**（试过 `Shitao/`、`BAAI/`、`AI-ModelScope/`、`Xorbits/` 四个命名，全 404） |
| 落盘 | `/flagos-retrieval-datasets/bge-m3-data` |

**下载步骤**：

```bash
# 1. 装 hfd（hf-mirror 提供的 aria2 封装）
wget https://hf-mirror.com/hfd/hfd.sh -O /tmp/hfd.sh
chmod a+x /tmp/hfd.sh

# 2. 指向镜像
export HF_ENDPOINT=https://hf-mirror.com

# 3. 下数据集（24 GB，必须用 aria2c 多连接；wget 单连接实测只有 ~700 kB/s）
cd /flagos-retrieval-datasets/bge-m3-data
bash /tmp/hfd.sh Shitao/bge-m3-data --dataset --tool aria2c -x 8

# 如果机器没有 aria2c，先装：
apt-get update && apt-get install -y aria2
# 或用 conda：
conda install -c conda-forge aria2
```

> ⚠️ **`--tool wget` 不够用**：2026-11-23 实测 wget 单连接只有 ~700 kB/s，
> 24 GB 要 390+ 小时。必须 aria2c 的 `-x 8`（8 连接）。

### 3.3 BGE-M3 阶段① 的 Wudao 语料（**hf-mirror**）

| 项 | 值 |
|---|---|
| 仓库 | `mdokl/WuDaoCorpora2.0-RefinedEdition60GTXT`（HuggingFace **dataset**） |
| 主文件 | `high_data.zip`，**28.92 GB**（`x-linked-size: 28919675591`） |
| 内容 | 约 **1200 万条**中文长文本 |
| 许可 | apache-2.0 |
| 落盘 | `/flagos-retrieval-datasets/wudao/wudao` |
| 用途 | **阶段① RetroMAE** 的 Wudao 部分（Pile/Wudao/mC4 三件套之一） |

**来历**：官方原始包 `WuDaoCorporaText-2.0-open.rar` 在中国科技情报网（Scidb），
需要机构账号。这份是该语料的**社区清洗版**——从原始压缩包提取纯文本、逐行哈希去重
（处理工具见 [LLM_from_tokenizer_to_sft](https://github.com/xizhang123/LLM_from_tokenizer_to_sft)）。

```bash
export HF_ENDPOINT=https://hf-mirror.com
mkdir -p /flagos-retrieval-datasets/wudao && cd /flagos-retrieval-datasets/wudao
bash /tmp/hfd.sh mdokl/WuDaoCorpora2.0-RefinedEdition60GTXT \
    --dataset --tool aria2c -x 8 --local-dir /flagos-retrieval-datasets/wudao/wudao
```

> ⚠️ **这不是论文那份数据**。论文从 Pile+Wudao+mC4 **共采样 1.84 亿条**且
> 比例未公布；这份只有 1200 万条中文。用它能把阶段① 跑通，但结论只能声称
> "链路对齐"，不能声称"数据对齐"。

---

## 四、断点续传：所有大文件下载都必须能续

> **28 GB 量级的下载一定会中断**（限流、网络抖动、SSH 断线、磁盘写满）。
> 每条下载命令都必须可重跑续传，**不能每次从 0 开始**。

### 4.1 hfd 的续传机制（实测确认）

hfd 靠 **`.aria2` 边车文件**判断进度，不是靠文件大小：

```
bge-m3-data.tar.gz          21.5 GB   ← 已下部分
bge-m3-data.tar.gz.aria2     3.0 KB   ← 续传控制文件（记录已完成的块）
```

**中断后重跑同一条命令即可**，aria2c 读取 `.aria2` 边车跳过已完成的块。

### 4.2 但有两个会毁掉续传的坑

**坑 1：`.aria2` 边车丢了 → 残缺文件被删掉重下**

hfd 的逻辑（`hfd.sh:265-276`）：

```awk
if (p ~ /\.aria2$/) { sub(/\.aria2$/,"",p); part[p]=1 }  # 有边车 = 在传中，保留
else have[p]=$1                                           # 无边车 = 已完成，比大小
...
[[ -e "$path" && ! -e "$path.aria2" ]] && rm -f "$path"   # 无边车的错尺寸文件，删
```

**所以：不要手动删 `.aria2` 文件，也不要 `mv` 走主文件后留下边车。**

**坑 2：`.hfd/filelist_stats` 缓存让 hfd 误判"已完成"**

2026-11-23 实测：残留一个 388 MB 的残缺文件（占 23.98 GB 的 1.6%），
hfd 报 **"Up to date. 0 files"** 直接跳过——因为缺 `jq` 时它用 grep/awk 解析清单，
大小校验失效。

**修复**：

```bash
apt-get install -y jq                     # 让 hfd 能正确比对大小
rm -f <dest>/.hfd/filelist_stats          # 清掉误判缓存
# 然后重跑 hfd，它会重新 Fetching metadata 并列出真实大小
```

### 4.3 手动续传（不用 hfd 时）

```bash
# aria2c 直接续传
aria2c -c -x 8 -d /path/to/dir \
  "https://hf-mirror.com/datasets/<repo>/resolve/main/<file>"

# wget 续传（慢，仅应急）
wget -c "<url>"
```

`-c` = continue。aria2c 若已有 `.aria2` 控制文件会自动续，不需要额外参数。

### 4.4 下载中的自检命令

```bash
# 进度百分比（对照 Content-Length）
sz=$(stat -c %s <file>); tgt=23980827921; echo "$((sz*100/tgt))%"

# 边车是否还在（在 = 可续传）
ls -la <file>.aria2

# 下载进程是否活着
pgrep -c aria2c

# 用 tmux 而不是 ssh+nohup，断线不会杀下载
tmux ls
```

### 4.5 撞 429 限流

hf-mirror 对**共享出口 IP** 限 10000 次 API 请求 / 5 分钟。实测报错：

```
HTTP status code: 429
{"error":"We had to rate limit you...", "retryAfter":11}
```

**不是配置错，等 `retryAfter` 秒后重跑同一条命令即可**（有 `.aria2` 边车，不会重下）。

---

## 五、没有被发布的（下载不到）

| 数据 | 缺什么 | 依据 |
|---|---|---|
| **BGE-M3 阶段② 的 1.2B 文本对** | 构造后的数据从未发布；只公布语料清单和一条段序打乱规则 | 见 [`papers/01-bge-m3.md`](../papers/01-bge-m3.md) 的缺口块 |
| **BGE-M3 阶段① 的 Pile/Wudao/mC4 采样** | 语料公开，但**三者的采样比例未公布**（只给合计 1.84 亿条） | `main.tex:830` |
| **MultiLongDoc**（阶段③ 合成数据 41.4K） | 只给了 GPT-3.5 prompt 原文，数据未发布 | `main.tex:794` |
| **CLIP 的 WIT 4 亿图文对** | 整份语料从未公开，连 URL 清单都没有 | `clip_paper.tex:174` |
| **Qwen3-Reranker 的 1200 万合成数据** | 占微调数据 63.2%，未发布 | — |

---

## 六、快速自检

```bash
# 模型齐不齐
ls -l /flagos-retrieval-models/

# 数据集齐不齐
ls /flagos-retrieval-datasets/

# 某个目录多大、什么时候下的
du -sh /flagos-retrieval-models/bge-m3*
ls -ld --time-style=+%m-%d_%H:%M /flagos-retrieval-models/*/
```
