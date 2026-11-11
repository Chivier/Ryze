# Ryze RL code review 与 OXR 迁移

Review 日期：2026-11-11。结果对应本次工作区修改；测试与 smoke 的 OXR transport 模拟不等同于真实模型验收。

范围：`src/ryze/{data,rl,core,cluster,eval,ui,figure}`、配置、依赖、启动入口、示例及相关测试。以下是本次发现并落地修复的主要问题，不代表代码已不存在其他缺陷。

## 主要 findings（已修复）

| 优先级 | 位置 / 符号 | 原问题与影响 | 修复 |
|---|---|---|---|
| P1 | `rl/dataset_loader.py:SFTDataset`、`rl/sft_lora_trainer.py:train` | collator 重建 labels，prompt/padding 被当作监督目标；长 prompt 可能没有有效监督 token | response-only labels、attention-mask padding 屏蔽、保留有效 EOS，避免所有目标被截掉 |
| P1 | `rl/grpo_trainer.py:_generate_rollout/grpo_step` | 响应重新分词并被截断；vocabulary 平均概率不是采样动作的概率，优化目标错误 | 保留原始生成 IDs，对 completion 的实际 next-token likelihood 做 clipped objective 和 sampled KL；组内等 reward 不制造虚假偏好 |
| P1 | `rl/rl_trainer.py:ppo_step` | 独立样本之间计算 GAE，且优化 vocabulary 均值 | 每个 response 作为独立终止 episode；正确的动作 likelihood、terminal value、EOS/padding/position masks |
| P1 | `core/pipeline.py:run/build_default_pipeline` | 失败依赖的后继仍执行；重跑残留结果；默认流程缺少 SFT→GRPO 数据/完整模型交接 | 失败/取消传播、独立分支继续、每次运行清理结果；应用配置，复用真实训练数据，必要时合并 SFT adapter |
| P1 | `core/runner.py:DistributedRunner` | 同步调用 async 资源接口；所谓远程训练实际在本机执行 | 对缺少远程提交/结果传输契约的 GPU 任务明确失败，不再伪装分布式；入口拒绝不可用模式 |
| P1 | `data/ocr.py:PDFOCRProcessor` | 原 OCR 吞掉页面错误并返回空文本，仍可能生成“成功”数据 | 替换为 OXR API；检查 HTTP、业务 code、错误与必需输出；无静默 OCR fallback |
| P1 | `data/dataset.py:create_dataset/as_task`、`data/processor.py`、`core/pipeline.py` | 单样本进入 validation 导致空训练；上游 Markdown 路径被当成 dataset 路径；运行目录冲突/混入旧文档 | 单样本保留训练，空数据失败；独立 dataset 输出路径；两种数据入口隔离运行目录；空 validation 不传给 SFT |
| P1 | `eval/benchmark.py:load_benchmark` | 缺 benchmark 时自动生成样例，产生看似有效的评估结果 | 删除自动样例回退，要求真实 benchmark |
| P2 | `data/dataset.py:chunk_text/process_markdown_file` | 无空格中文无法有效限长；删除 `*`/`_` 破坏公式、代码与标识符 | 按字符限制并优先自然边界；保留 OXR Markdown 原文 |
| P2 | `rl/{sft_trainer,lora_utils,rl_trainer}.py` | FP16 optimizer/value-head dtype、设备及 checkpoint tokenizer 处理可能阻断训练或改变模型语义 | 保留 FP32 可训练权重/value head，按真实设备转换，checkpoint tokenizer 优先，safe merge |
| P2 | `core/task.py`、`cluster/{pylet_manager,resource}.py` | 动态输入验证错误、取消被覆盖、释放失败丢失记录、容量计算依赖顺序 | 统一生命周期，保留取消状态；释放成功后删除资源记录，拒绝无效分配/切换 |
| P2 | `eval/{metrics,evaluator}.py` | 重复 bigram 可使 ROUGE-2 超过 1；重复/缺失 ID 与同名目录覆盖评估结果 | 正确计数，逐行保存预测，比较结果按完整输入路径索引；支持真实 base+adapter 评估 |
| P2 | `ui/**`、`launch_app.py`、`start.sh` | UI 未消费配置，批量失败误报成功，callback 输出数不匹配，入口引用不存在文件与未定义变量 | 应用配置、共享 OXR 数据控件、明确错误；修复 callback 与启动路径；使用 Python 3 和 Gradio 6 API |
| P2 | `figure/read_figure.py`、`demo/page1_figure_reader.py` | 图片函数引用未导入的 cv2 且无返回；示例忽略用户 prompt、渲染不可信模型 HTML | 完整 RGB 图片读取并关闭源文件；传递用户输入，模型输出使用普通文本渲染 |

## OXR 接入决策

- 使用上游实际 `POST /v1/parse/sync` 协议，上传 PDF，请求 Markdown 和布局 JSON；不是用通用 Transformers 类假装加载 OXR。
- 保留现有 `PDFOCRProcessor.process_pdf/as_task` 与 `ocr_result/output_path/page_count` 调用契约；新增布局 JSON 产物和显式 Markdown 目录。
- 配置 `data_processing.ocr` 只接受 `base_url`、`api_key`、`timeout`。旧 language/dpi/use_gpu 不再有效，也不保留兼容 fallback。
- 默认本地解析服务，与训练环境隔离。公共 API 不作为失败回退，不会因本地服务不可用而自动外传 PDF。
- 部署、配置优先级、产物和许可证见 [README](README.md)。

## 已执行的验证

验证环境位于 `/tmp/ryze-review-venv`，使用 CPU；未修改系统 Python 环境。

| 检查 | 实测结果 |
|---|---|
| `pytest tests/unit/data tests/unit/test_config.py -q` | 24 passed |
| `pytest tests/unit/rl -q` | 51 passed |
| `pytest -q tests/unit/core tests/unit/cluster tests/unit/eval tests/integration/test_pipeline_stages.py tests/integration/test_task_lifecycle.py tests/integration/test_cluster_integration.py tests/e2e/test_distributed_pipeline.py` | 101 passed |
| 后续运行隔离/空 validation 修复：`pytest -q tests/unit/data/test_dataset.py tests/integration/test_pipeline_stages.py` | 16 passed；与上面部分重复，不应相加 |
| 实际离线小型 Llama：SFT → merge → GRPO → merge | SFT 完成 2 个 optimizer steps，合并后的 base 权重确实变化，GRPO 完成，最终权重均有限值 |
| 默认完整 DAG，单样本、两个阶段均 `auto_merge=False` | OXR HTTP 以隔离 transport 提供协议响应；其后真实 dataset → SFT → 必要 merge → GRPO → adapter evaluation 六个任务全部 completed；SFT 权重变化已检查 |
| 两版 Gradio 实际页面 | URL/key/timeout 控件显示正确，key 是 password；空上传明确报错；v2 实际上传 PDF 后显示本地 OXR 连接失败，而非成功 |
| 两版 UI callback smoke | 自定义模型可见性切换、空上传处理通过 |
| 启动与图片读取 | `start.sh --help` 成功；distributed 启动 exit 2；独立 RGB 图片像素及关闭源文件后仍可读取已验证 |

本次没有运行全仓全量测试、真实集群、GPU/量化/分片模型训练或大模型收敛评估。执行中的非阻断提示包括 pytest-asyncio fixture 默认 scope、Transformers 的 dtype/生成参数提示，以及 CPU 无 pinned-memory accelerator 提示；未通过屏蔽 warning 代替修复。

## 保留限制与上线条件

1. **真实 OXR 识别未验收**：本机 `http://127.0.0.1:8000` 实测 connection refused。需要按上游部署模型、layout 与解析 API，再以代表性 PDF 验证识别质量、耗时与显存；没有把 HTTP 契约模拟结果当成模型推理证据。
2. **QA 数据质量**：当前 generator 是规则式抽取目标，不是 LLM QA teacher；GRPO/PPO reward 也是长度、多样性、词重合等启发式，不验证事实正确性。此次没有新增或伪造 QA/reward model。
3. **分布式能力**：资源客户端存在，但没有可用的远程训练任务/结果传输协议。现在拒绝该路径；未将本机训练冒充远程训练。
4. **adapter 生命周期**：关闭 SFT auto-merge 仍须为后续 GRPO 物化完整 SFT 模型；未合并的最终 GRPO adapter 可评估，但其记录的 base 路径必须保留。
5. **安全边界**：UI 适合可信单操作员。它能读写本机路径、下载模型并启动训练；不应无认证暴露到公网。API key 的 password 外观不等于多租户密钥隔离。
6. **许可与隐私**：仓库 LICENSE 是 AGPL v3，原 README 的 Apache 声明已更正。OXR 有额外商业门槛和 UI 署名义务；免费 API 的数据使用政策也不能视为本地私有推理。详见 [OXR LICENSE](https://github.com/SoMarkAI/OXR/blob/main/LICENSE) 与 [FAQ](https://github.com/SoMarkAI/OXR/blob/main/docs/FAQ.md)。
