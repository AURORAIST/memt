# U2-A — 租户借用账本修复与验收记录

日期：2026-12-09
仓库：AURORAIST/memt，integration/v3.4-unified
基线：c48c864c8a469cba104ac302a1596236cb2fc5ea
实现：749b98aa99ebc9b85d68a03d1659901fb81fff53
状态：TenantPool 逻辑权益账本首个增量完成；18 项独立 CPU 测试通过；未完成统一物理容量账本、原生模型集成或完整仓库回归。

## 修复内容
- 每租户每资源的借用 b=max(0,usage-floor)，释放时按 before/after 的边际差归还 shared_used，不再用 ResourceTicket.shared 历史值作为当前归还量；不使用 max(0,ledger-underflow) 掩盖错误。整张票据预先校验，再统一更新账本。
- 以租户连续借用 episode 计时：0->positive 开始，回到 0 才结束；释放历史借用票据不能重置仍然存在的债务。
- 注册多维配额先验证所有维度再提交；首版仅允许无活跃票据和绑定的空闲 pool 注册，避免在线修改 floor 与旧账本不一致。
- ResourceTicket.amounts/shared 使用只读 mapping；shared 与 ticket.borrowed 保留为历史准入诊断，不是当前借用权威。释放检查 active membership、pool、重复释放、下溢。票据是受信任的进程内对象，尚不构成面向外部的不可伪造 capability。
- charge 不可拒绝的超额占用仍计账，相关池后续普通准入受到现有容量检查限制；不承诺其他维度/全局全部冻结。snapshot 增 shared_used/borrowed_since 供核对。

## 实测
沙盒无法通过 DNS 直接 clone GitHub。复制实际变更源码与测试，git hash-object 确认为 f5778a7f13854a2668377c1303eb7fd6b7539502 和 5de2ac63d86b677e4f5067f240045862478a3b4e，与已提交 blob 一致。隔离导入仅复用 protocol/session.py 的 SessionError/CapacityError 定义（未导入完整服务包），没有替代 TenantPool 逻辑。
Python 3.13.5，pytest 9.0.2。
- python -m compileall -q memt_sglang：通过（隔离目录）。
- python -m pytest -q test_tenancy_accounting.py：18 passed in 0.11s。
- 6 种释放顺序，两种明确回归反例，借用计时，原子配额注册，超额 charge，票据校验，1500 步固定种子独立账本 oracle，并发共享池竞争，4 种非法 timeout。
- 未执行完整 MemT 测试、CUDA 或真实多用户服务验收。U1-F 的真实 CUDA gate 仍待执行。

真实仓库复现：
```bash
cd inference
python -m pytest -q tests/runtime/test_tenancy_accounting.py tests/runtime/test_tenancy.py
```

## 下一步与限制
现有 Resource.STAGING/CANDIDATE/DOUBLE_BUFFER/QUARANTINE 等角色额度与 HBM/HOST 等物理维度尚未统一；当前总数仍是各逻辑类别的权益账本，不是去重后的物理 allocation 总量。现有 age/release_session 仍是 legacy 逻辑票据释放，不能据此声称物理资源已经退休。U2-B 优先接入 allocation identity + actual retirement receipt、分离物理/角色/holder 计量，并处理 idle retirement 与 quarantine replacement；U2-C 实际工作量 Service Ledger，U2-D Deficit/grant。严格认证 owner 与默认 tenant fallback 的 fail-closed 接入仍待统一协议。未修改 stable main、未引入 SQLite 或新 allocator。
