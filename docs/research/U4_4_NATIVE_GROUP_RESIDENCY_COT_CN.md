# U4：跨事务驻留复用与多候选 COT

在所有 required window / pinned staging 分配完成后，按已选择 lane 顺序绑定现存精确 PageVersion。
同一物理 claim 不允许跨 lane 共享：首个符合 owner/tenant 的 lane 借用，其他 lane 冷读。
原有完整冷 working set 与 staging 预留保持不变，实际命中才扣除 H2D/CPU copy 工作量。

可选 candidate 按 coordinate、lane 轮转预留，不为候选页驱逐 resident；不足时继续冷写回。
联合授权前统一审计 manager resident/backed candidate、实际 window、private output、pinned claim。
写回后按原事务与 staging receipt handoff；各 lane 独立结算后，事务自己 commit 或 rollback。
未知事件隔离全部未结算 lane；先 fence window，再关闭 staging 和 unused candidate，已交接
candidate 仍由原事务 rollback 清理。未知权益保守隔离，不主动退款。

此版本没有跨 lane 共享同一热页的只读 lease，不缩减冷窗口，不增加驱逐策略，不接入 SessionService。
实际 CUDA overlap、资源压力与服务验收仍须 CI / profiler 验证。
