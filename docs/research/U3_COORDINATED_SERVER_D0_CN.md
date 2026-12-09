# U3.3：SGLang 串行多租户部署入口

此模式显式开启，默认部署保持不变。通过 RuntimeConfig 的 coordinated_hbm_bytes、
coordinated_host_bytes、coordinated_ssd_bytes 配置真实矩阵池；tenant_sessions 和
tenant_default_id 沿用已有服务端映射。HTTP FairAdmission 仍负责完整生成请求的
租户轮转，StateCoordinator 负责已准入请求内的真实状态执行授权。
不重复建立 legacy TenantPool。

目前限制：单 rank、max_running_requests=1、关闭 overlap、CUDA graph 和 radix
复用。尚未提供多个 ready request 的细粒度选择；不声称实现 token 级公平。
Host 权益覆盖驻留 cache（pageable 预算的一半），另一半由既有工作窗口约束。
GPU 预算仅为状态 DevicePool，不含模型权重、KV cache、投影或临时张量。
旧 tenant profile 的 reserved 字段在三个 pool 上分别使用，borrow_limit 为
跨资源总借用限额。tenant_budget_bytes 为兼容字段，不作为第二套配额。
租户映射为受信任服务端配置，不是身份认证机制。

示例启动参数（实际容量须按 checkpoint geometry 调整）：

```bash
python -m memt_stack.inference.launch --model-path "$MODEL" \
  --max-sessions-per-rank 2 --max-inflight-commits-per-rank 1 \
  --max-running-requests 1 --coordinated-hbm-bytes 67108864 \
  --coordinated-host-bytes 536870912 --coordinated-ssd-bytes 4294967296 \
  --json-model-override-args '{"memt_runtime":{"tenant_budget_bytes":4294967296,"tenants":[["a",16777216,2147483648,null],["b",16777216,2147483648,null]],"tenant_sessions":[["alice","a"],["bob","b"]],"tenant_default_id":"a"}}'
```

启动仍须满足已有模型/服务器的其他配置约束。GPU CI 中 factory 专项测试与
checkpoint 数值回归独立；完整 HTTP 服务验收及跨请求调度为后续门槛。
