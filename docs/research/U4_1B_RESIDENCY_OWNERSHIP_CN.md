# U4.1b：HBM 驻留物理权益（第一步）

复用 PageResidencyManager 的 PageVersion 索引、LRU、DeviceLease 与 GC。不新增设备缓存。
可选 ResidencyAuthority 在同步上传前从 U3 PhysicalLedger 申请 resident claim，以
SSD backing tenant 作为可信所有者，绑定实际 DevicePool allocation ID / generation。
租约关闭不释放驻留权益；驱逐、GC 或 manager close 确认实际 extent 消失后才返还。
同一 tenant 的 clone 可复用版本，未授权租户不能借此次 resident fill 绕过配额。
上传未知时保留实际 buffer 引用、隔离 claim 并冻结，物理清理不等于重新开放服务。

第一步仅支持同步 resident fill，不改变默认 U3 online execution。禁止 async upload 与 COT
在该模式绕过 accounting。当前 NativeWindowAuthority 仍要求空池，尚未允许普通执行
Grant 消费 resident claim；下一步必须实现 resident read authorization、窗口保底与安全
驱逐，再打开服务参数。不能宣称本提交已减少在线 H2D。

测试使用同一个真实 Runtime，CPU allocator 与 CUDA 参数化；验证 lease close 后权益
仍存在、活跃 lease 禁止驱逐、A 配额不足不影响 B、驱逐后 A 可重填、GC 回收两者。
未取得 CI 结果前不标记通过。
