# U4.1a：真实 Host PageVersion 感知的联合前向选择

## 动机及边界

U3 的 NativeWindowAuthority 要求 DevicePool 为空，Grant 退休后释放整个 HBM
窗口。此时所有 H2D 都是冷传输，直接开启旧 HBM VABP 没有可利用的 HBM 命中。
U4.1a 先利用真实 Host cache 观察：在同一 Layer 的独立 ready samples 中选择
缺失 Host payload 最少者，完成后重新观察剩余任务。复用现有 choose_ready，
不改变事务语义、租户权益或单窗口授权。

成本 = sum(未在 Host cache 中存在有效副本的 pinned PageVersion 的字节数)。
通过各样本真实 Snapshot 解析 PageVersion，非最新版本猜测、非逻辑坐标命中。
查询 cache membership 不改变 LRU、访问计数或 pin。实际读仍执行校验和并允许
回退 SSD。相同成本沿用 U3 的轮转顺序；有限 Layer 内每个可执行 sample 都要完成。
不跨 Layer、不跨未就绪依赖、不引入额外缓存和 HBM 分配。

默认关闭。启用：--coordinated-host-vabp --coordinated-max-running-requests 2
（其余 U3 部署参数不变）。新指标区分预测缺失字节、候选观察次数、重排次数、
实际 Host hit/miss 次数。Host 命中不是 HBM 命中，缓存 miss 也不等同物理 SSD I/O。
这个选择规则没有保证降低总搬运量；需要在有限 Host 容量下比较实测命中率和调度开销。

CPU fixture 使用真实 Runtime/Host cache，驱逐特定版本后验证 warm 样本优先、
冷样本缺失字节正确、探测不触碰 LRU，再读取并验证 tie-break 恢复。
U4 下一步是保留实际 GPU residency 的所有权账本，解除 cold-only 限制，不能
直接绕过 U3 的 exclusive-window invariant。U3 最终 GPU 门槛仍未关闭。
