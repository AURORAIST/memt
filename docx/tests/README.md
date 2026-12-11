# Proposed regression test layout

This directory is a test-plan placeholder, not an executable test suite yet.

Suggested layout once the repositories are checked out at the pinned commits:

```text
tests/
  runtime/
    test_worker_sessions_lifecycle.py
    test_state_pool_ownership.py
    test_receipt_and_fence.py
    test_publish_abort.py
  integration/
    test_service_control_lifecycle.py
    test_retain_kv_reset.py
    test_request_admission_and_finish.py
    test_abort_retract_retry.py
  models/
    test_qwen_memory_adapter.py
    test_deepseek_memory_adapter.py
    test_memory_strategy_contract.py
  cache/
    test_streaming_session_without_radix.py
    test_memory_version_invalidation.py
  recovery/
    test_worker_epoch_recovery.py
    test_publish_ack_loss.py
```

Do not add placeholder tests that assert unimplemented behavior. Each test should be implemented against the actual pinned source and should fail against the relevant broken behavior before the fix.
