# Research Documentation Index

本目录保存研究目标、文献定位、方法设计、模型一致性和 CUDA 接口规范。

## 实施计划与项目状态

- [PROJECT_STATUS.md](PROJECT_STATUS.md)
  - 当前阶段、已完成任务、验证证据、阻塞和下一步。
- [2026-10-29-full5-portfolio-qp-completion.md](superpowers/plans/2026-10-29-full5-portfolio-qp-completion.md)
  - 完整五约束投资组合 QP 的实施计划、实验协议、报告结构和验收标准。

## 研究文档

- [research_goal.md](research_goal.md)
  - 课题边界、长期目标和执行阶段。
- [literature_survey.md](literature_survey.md)
  - 第一轮广度文献清单、最近工作和精读候选。
- [deep_reading_notes.md](deep_reading_notes.md)
  - cuOSQP、ReLU-QP、BPQP、qpbamm 等核心工作的精读结论。
- [method_design.md](method_design.md)
  - 结构化稠密约束的候选方法、选择依据和当前实现状态。
- [decision_log.md](decision_log.md)
  - 已确认/拒绝/暂缓的研究路线和进入集群前的验收边界。
- [model_conformance.md](model_conformance.md)
  - `sol_constraints.pdf` 到 `full5_problem.py` 的逐项对应和测试。
- [cuda_interface.md](cuda_interface.md)
  - FUL8 binary、sidecar metadata、row-plan 和 profiling ABI。
- [report_outline.md](report_outline.md)
  - 论文级报告重写结构、材料分流和验收要求。
- [cluster_validation_plan.md](cluster_validation_plan.md)
  - 代码冻结后一次性同步、构建、运行和回传的门禁流程。
- [reproducibility.md](reproducibility.md)
  - 干净源码、CUDA 构建、二进制哈希、正式计时和 binding 判定协议。
- [local_acceptance_report.md](local_acceptance_report.md)
  - 用户目标逐项映射、本地已证明内容和待集群证明内容。
