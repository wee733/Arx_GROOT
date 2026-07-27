# 无代理服务器的离线工件传输

当前服务器可以访问 PyPI/PyTorch/NVIDIA wheel 源，但不能稳定访问 GitHub 官方附件和 `huggingface.co`。因此普通 Python 依赖可在服务器准备，GitHub release 附件与 Hugging Face 模型需要额外的离线或校验后镜像方案。

当前服务器的锁定 wheelhouse、已校验 flash-attn wheel 和 FFmpeg 6 运行库均已就绪并通过完整 runtime 验证。因此本次 5090 **实际必须传输的只剩 N1.7 base 与 Cosmos 两个完整 Hugging Face cache**；下面的 flash-attn 步骤保留作以后重建或迁移备用。

## 0. 服务器锁定 wheelhouse

服务器已为当前 `uv.lock` 中尚未缓存的大型 x86_64 wheel 建立本地 wheelhouse。重新生成或复核：

```bash
cd /home/buaalibozhao/Arx_GROOT
python3 scripts/fetch_locked_wheelhouse.py \
  /data2/buaalibozhao/gr00t-n1.7/Isaac-GR00T/uv.lock \
  /data2/buaalibozhao/gr00t-n1.7/wheelhouse

python3 scripts/fetch_locked_wheelhouse.py \
  /data2/buaalibozhao/gr00t-n1.7/Isaac-GR00T/uv.lock \
  /data2/buaalibozhao/gr00t-n1.7/wheelhouse \
  --verify-only
```

在 `.env` 设置：

```bash
GR00T_WHEELHOUSE=${GR00T_ARTIFACT_ROOT}/wheelhouse
```

`make setup` 会先按 `uv.lock` 复核每个文件的 SHA-256，以 `uv --offline` 安装已有缓存中的其余锁定包，再从本地 wheelhouse 安装这些大型 wheel。由于 `uv.lock` 记录的是精确官方文件 URL，单独使用 `--find-links` 不会替换这些 URL，所以脚本采用经过实际验证的“离线 sync + 本地锁定 wheel 安装”流程。

当前 wheelhouse 只补足这台服务器 UV cache 缺少的大 wheel；若迁移到一台完全空缓存的机器，还需同时传输 `UV_CACHE_DIR`，或先允许那台机器完成其余小包的一次在线缓存。

## 1. flash-attn 2.8.3 wheel

在可访问 GitHub 的 5090 下载固定文件：

```bash
mkdir -p ~/gr00t-transfer/wheels
cd ~/gr00t-transfer/wheels

curl -fL -O \
  https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl

echo '4e2f9e39313266b1544b68138b15b91ee6221eccf14f7902b7c6620351340810  flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl' \
  | sha256sum -c -
```

传到服务器：

```bash
scp flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl \
  buaalibozhao@SERVER:/data2/buaalibozhao/gr00t-n1.7/wheels/
```

然后在服务器 `.env` 设置：

```bash
GR00T_FLASH_ATTN_WHEEL=/data2/buaalibozhao/gr00t-n1.7/wheels/flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
```

`make setup` 会在安装前再次检查锁定 SHA-256。

如果 FFmpeg 4-7 来自独立 Conda 环境，还需让 TorchCodec 找到对应共享库：

```bash
GR00T_FFMPEG_ROOT=${GR00T_ARTIFACT_ROOT}/tools/ffmpeg-env
```

公共脚本会把该目录的 `lib/` 前置到运行时 `LD_LIBRARY_PATH`；不要只把 `ffmpeg` 可执行文件加入 `PATH`。

## 2. N1.7 base 和 Cosmos HF cache

如果 5090 已经跑过 N1.7 open-loop，通常这两个目录已经存在：

```text
$HF_HOME/hub/models--nvidia--GR00T-N1.7-3B/
$HF_HOME/hub/models--nvidia--Cosmos-Reason2-2B/
```

固定 revisions：

```text
nvidia/GR00T-N1.7-3B@2fc962b973bccdd5d8ce4f67cc63b264d6886495
nvidia/Cosmos-Reason2-2B@9ce19a195e423419c349abfc86fd07178b230561
```

如果缓存不存在，在 5090 接受 Cosmos 条款并登录后下载：

```bash
export HF_HOME=/path/with/at/least/15GB/huggingface

hf download nvidia/GR00T-N1.7-3B \
  --revision 2fc962b973bccdd5d8ce4f67cc63b264d6886495

hf download nvidia/Cosmos-Reason2-2B \
  --revision 9ce19a195e423419c349abfc86fd07178b230561

# 固定 revision 下载后，显式固定离线默认分支解析。
mkdir -p \
  "$HF_HOME/hub/models--nvidia--GR00T-N1.7-3B/refs" \
  "$HF_HOME/hub/models--nvidia--Cosmos-Reason2-2B/refs"
printf '%s' '2fc962b973bccdd5d8ce4f67cc63b264d6886495' \
  > "$HF_HOME/hub/models--nvidia--GR00T-N1.7-3B/refs/main"
printf '%s' '9ce19a195e423419c349abfc86fd07178b230561' \
  > "$HF_HOME/hub/models--nvidia--Cosmos-Reason2-2B/refs/main"
```

`refs/main` 必须恰好是 40 个 revision 字符，不能带尾换行；当前
`huggingface_hub` 会原样使用该内容解析 snapshot。

最简单可靠的方式是直接 rsync 两个完整 cache 目录，保留 `blobs/`、`snapshots/`、`refs/` 和相对符号链接：

```bash
rsync -aH --info=progress2 --partial --append-verify \
  "$HF_HOME/hub/models--nvidia--GR00T-N1.7-3B" \
  "$HF_HOME/hub/models--nvidia--Cosmos-Reason2-2B" \
  buaalibozhao@SERVER:/data2/buaalibozhao/gr00t-n1.7/huggingface/hub/
```

两份 snapshot 合计约 11.01 GiB。服务器校验：

```bash
cd /home/buaalibozhao/Arx_GROOT
make verify-model-cache
```

校验器会验证 `refs/main`、离线加载所需的模型/processor/tokenizer 配置、权重
index、三个主要权重文件的 SHA-256，以及模型 ID 在禁止外网时的实际
config/processor 解析。成功后在 `.env` 增加：

```bash
GR00T_OFFLINE=1
```

这样 inference/fine-tuning 不再等待不可达的 Hugging Face API。

## 3. 固定权重哈希

```text
GR00T model-00001-of-00002.safetensors
8a1a1d8a33c99103c7c80c136073c5bb8bfe9ca8f7a970c93c033ea89742906d

GR00T model-00002-of-00002.safetensors
c3f61940deb2007ba1ad7743013b57f0f8462356151db9655175d7aca2d40661

Cosmos model.safetensors
fa5a6e6ef4fce40216b185cc48a3b24d31637ac3e2ba69c107ed1f389c1e6ede
```

不要只复制 `snapshots/` 下的符号链接而漏掉 `blobs/`。也不要把个人 token 放进压缩包、Git 仓库或 `.env.example`。
