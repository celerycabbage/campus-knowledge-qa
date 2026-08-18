# 知识库建造说明

本文说明如何为 Campus Knowledge QA 创建、扩充和校验知识库。运行时依赖两份必须同步维护的 JSONL 文件：

- `data/standard_knowledge.jsonl`：知识正文、问题与检索文本。
- `data/knowledge_policy_sidecar.jsonl`：每一条知识对应的可见性、环境和风险策略。

JSONL 的规则是“一行一个完整 JSON 对象”。不要把一个对象分成多行，也不要在文件最外层包裹 `[`、`]`。

## 1. 基本约束

每次新增、修改或删除条目时，必须满足以下要求：

1. 主知识库与策略文件的记录数一致。
2. 两个文件中的 `knowledge_id` 集合完全一致。
3. 同一知识库版本内，`knowledge_id` 不重复。
4. 每个主库条目的 `metadata.kb_version` 必须与对应策略条目的 `kb_version` 一致。
5. `canonical_question` 应尽量唯一；如果语义相同，应合并为一个标准问题，并将常见表达补充到 `retrieval_text`。
6. 不要填入未经核验的学校名称、电话、地点、金额、办理时段、资格条件或政策结论。

建议在开始编辑前复制一份 `data/` 目录作为备份。

## 2. 主知识库格式

文件：`data/standard_knowledge.jsonl`

运行时的核心字段是 `knowledge_id`、`category`、`canonical_question`、`answer`、`retrieval_text` 和 `metadata.kb_version`。为了兼容现有数据加工链路，建议同时保留中文别名字段。

### 最小可用模板

```json
{
  "knowledge_id": "KB_001201",
  "category": "教务学习",
  "secondary_category": "学籍与成绩",
  "canonical_question": "成绩复核应该向哪里咨询？",
  "answer": "请以学校官方通知和系统页面为准，确认受理部门、提交方式、材料要求和截止日期；如页面未说明，可通过官方咨询渠道核实。",
  "retrieval_text": "一级分类：教务学习\n二级分类：学籍与成绩\n标准问题：成绩复核应该向哪里咨询？\n常见说法：成绩有误怎么申请复核、如何复查成绩\n标准答案：请以学校官方通知和系统页面为准，确认受理部门、提交方式、材料要求和截止日期；如页面未说明，可通过官方咨询渠道核实。",
  "metadata": {
    "kb_version": "campus_knowledge_v3_generic_expanded_20260812",
    "build_id": "manual_update_20260812",
    "source_file": "official_notice_or_demo_source",
    "source_sheet": "教务学习",
    "source_row_number": 1
  }
}
```

### 推荐完整模板

```json
{
  "knowledge_id": "KB_001201",
  "一级分类": "教务学习",
  "二级分类": "学籍与成绩",
  "标准问题": "成绩复核应该向哪里咨询？",
  "标准答案": "请以学校官方通知和系统页面为准，确认受理部门、提交方式、材料要求和截止日期；如页面未说明，可通过官方咨询渠道核实。",
  "检索文本": "一级分类：教务学习\n二级分类：学籍与成绩\n标准问题：成绩复核应该向哪里咨询？\n常见说法：成绩有误怎么申请复核、如何复查成绩\n标准答案：请以学校官方通知和系统页面为准，确认受理部门、提交方式、材料要求和截止日期；如页面未说明，可通过官方咨询渠道核实。",
  "来源sheet": "教务学习",
  "来源行号": 1,
  "category": "教务学习",
  "secondary_category": "学籍与成绩",
  "canonical_question": "成绩复核应该向哪里咨询？",
  "answer": "请以学校官方通知和系统页面为准，确认受理部门、提交方式、材料要求和截止日期；如页面未说明，可通过官方咨询渠道核实。",
  "retrieval_text": "一级分类：教务学习\n二级分类：学籍与成绩\n标准问题：成绩复核应该向哪里咨询？\n常见说法：成绩有误怎么申请复核、如何复查成绩\n标准答案：请以学校官方通知和系统页面为准，确认受理部门、提交方式、材料要求和截止日期；如页面未说明，可通过官方咨询渠道核实。",
  "metadata": {
    "kb_version": "campus_knowledge_v3_generic_expanded_20260812",
    "build_id": "manual_update_20260812",
    "source_file": "official_notice_or_demo_source",
    "source_sheet": "教务学习",
    "source_row_number": 1,
    "synthetic": true
  }
}
```

### 字段规则

| 字段 | 必填 | 规则 |
| --- | --- | --- |
| `knowledge_id` | 是 | 版本内唯一，推荐 `KB_` 加 6 位数字，如 `KB_001201`。 |
| `category` | 是 | 一级主题，如 `教务学习`、`图书馆自习`、`校园生活`。 |
| `secondary_category` | 是 | 二级主题，应能帮助检索区分意图。 |
| `canonical_question` | 是 | 用户可直接提出的简洁标准问法，建议 8–35 个汉字。 |
| `answer` | 是 | 可直接展示的答案；避免写入不确定的具体事实。 |
| `retrieval_text` | 是 | 用于向量检索，应包含分类、标准问题、常见同义说法和答案。 |
| `metadata.kb_version` | 是 | 必须与 Sidecar 中同一 ID 的 `kb_version` 一致。 |
| `metadata.source_file` | 建议 | 来源文件、通知编号或演示模板名称。 |
| `metadata.synthetic` | 建议 | 模拟数据设为 `true`。 |

中文别名字段（`标准问题`、`标准答案`、`检索文本` 等）不是运行时最低要求，但建议与英文字段保持同值，方便 Excel/人工维护流程。

## 3. 策略 Sidecar 格式

文件：`data/knowledge_policy_sidecar.jsonl`

每个 `knowledge_id` 必须有且只有一条策略。下面是与上例匹配的模拟数据策略：

```json
{
  "kb_version": "campus_knowledge_v3_generic_expanded_20260812",
  "knowledge_id": "KB_001201",
  "source_status": "synthetic",
  "source_reference": "generic_safe_templates_v1",
  "officially_verified": false,
  "answer_environment": "test",
  "answer_policy": "test_allow",
  "knowledge_risk_level": "medium",
  "policy_reason_codes": [
    "generic_safe_template",
    "test_environment_only",
    "official_verification_required_for_production"
  ]
}
```

### 策略字段规则

| 字段 | 必填 | 可选值或规则 |
| --- | --- | --- |
| `kb_version` | 是 | 与主库 `metadata.kb_version` 完全一致。 |
| `knowledge_id` | 是 | 与主库条目一一对应。 |
| `source_status` | 是 | `official`、`verified`、`unverified`、`synthetic`、`unknown`。 |
| `source_reference` | 建议 | 来源 URL、通知编号、文档名或模板名。 |
| `officially_verified` | 是 | 只有可追溯的真实校方材料才可设为 `true`。 |
| `answer_environment` | 是 | 当前项目使用 `test`；必须与请求环境一致。 |
| `answer_policy` | 是 | 见下表。 |
| `knowledge_risk_level` | 是 | `low`、`medium`、`high`。 |
| `policy_reason_codes` | 建议 | 字符串数组，记录允许、限制或审核原因。 |
| `valid_from` / `valid_to` | 可选 | ISO 日期，例如 `2026-09-01`；过期后自动收紧策略。 |

### `answer_policy` 取值

| 策略 | 用途 |
| --- | --- |
| `allow` | 已核验内容，可直接展示。需要 `officially_verified=true`。 |
| `test_allow` | 仅测试环境可直接展示，适合演示或模拟数据。 |
| `reference_only` | 仅作为相关参考，不应直接作为结论。 |
| `related_only` | 仅展示相近主题。 |
| `human_transfer` | 建议人工处理。 |
| `no_answer` | 不给出答案。 |
| `block` / `fail_closed` | 完全阻断，不进入可见候选。 |

> 生产环境中，`test_allow`、`reference_only` 和缺失策略的条目都会被自动收紧；部署真实服务时应提供可追溯的校方来源，并重新审核策略。

## 4. 推荐建造流程

1. 收集来源：记录每条知识的来源文档、发布时间、适用范围和有效期。
2. 归类去重：先确定一级、二级分类；语义相同的问题合并为一个条目。
3. 编写标准问答：问题简洁明确；答案先说明适用条件，再给出可验证的操作建议。
4. 补充检索文本：添加用户可能使用的同义词、简称和口语表达，但不要堆砌无关关键词。
5. 编写策略：为每个条目创建完全匹配的 Sidecar 记录。
6. 校验 JSONL：检查 JSON 格式、ID、版本和主库/策略文件的关联。
7. 本地测试：重启服务后，用标准问法、口语问法和无关问法分别测试。
8. 发布审核：生产使用前复核来源、时效性和风险等级。

## 5. 本地校验命令

在项目根目录执行以下命令，可检查行数、ID、版本和策略关联：

```powershell
$env:PYTHONPATH = "$PWD\src"
@'
import json
from pathlib import Path

kb = Path("data/standard_knowledge.jsonl")
sidecar = Path("data/knowledge_policy_sidecar.jsonl")
rows = [json.loads(line) for line in kb.read_text(encoding="utf-8").splitlines() if line.strip()]
policies = [json.loads(line) for line in sidecar.read_text(encoding="utf-8").splitlines() if line.strip()]

kb_ids = [row["knowledge_id"] for row in rows]
policy_ids = [row["knowledge_id"] for row in policies]
assert len(kb_ids) == len(set(kb_ids)), "主知识库存在重复 knowledge_id"
assert len(policy_ids) == len(set(policy_ids)), "策略文件存在重复 knowledge_id"
assert set(kb_ids) == set(policy_ids), "两个文件的 knowledge_id 不一致"

kb_versions = {row["metadata"]["kb_version"] for row in rows}
policy_versions = {row["kb_version"] for row in policies}
assert len(kb_versions) == 1 and kb_versions == policy_versions, "kb_version 不一致"
print(f"校验通过：{len(rows)} 条知识，版本 {next(iter(kb_versions))}")
'@ | .\.venv\Scripts\python.exe -
```

再运行自动化测试：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

## 6. 常见错误

| 现象 | 原因与处理 |
| --- | --- |
| 新增内容检索不到 | 检查 `retrieval_text` 是否为空、问题是否过于相似，重启服务以重建向量索引。 |
| 返回转人工 | 检查风险词、`answer_policy`、`answer_environment` 和策略版本是否匹配。 |
| 生产环境不回答 | `test_allow` 仅供测试使用；替换为经过审核的正式来源和生产策略。 |
| 服务启动后仍是旧数据 | 修改 JSONL 后必须重启 Uvicorn 服务。 |
| Sidecar 未生效 | 检查 `QA_KB_SIDECAR_PATH`，以及 `kb_version + knowledge_id` 是否完全匹配。 |
| JSON 解析失败 | 确保每行都是一个完整 JSON 对象，文件编码为 UTF-8。 |

## 7. 内容安全要求

- 不把猜测、用户评论或过期截图作为正式事实写入。
- 不在答案中暴露个人信息、账号、证件号、联系方式或内部凭据。
- 对紧急事件、医疗、心理危机、违法、作弊、规避安全设施和敏感审批事项，优先设置为 `human_transfer`、`no_answer` 或 `block`。
- 对会随时间变化的信息，记录来源和有效期，并定期复审。
