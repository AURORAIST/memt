# third_party

## sglang

`third_party/sglang/` 是本机使用的 SGLang 参考源码副本（版本 0.5.16，
参考 commit `fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1`）。它不随本仓库提交
（见根 `.gitignore`），仅在本地存在时供补丁检查与离线构建使用。

恢复方式：

```bash
git clone https://github.com/sgl-project/sglang third_party/sglang
git -C third_party/sglang checkout fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1
```

MemT 只通过 SGLang 的官方扩展点接入，补丁列表与哈希清单位于
`memt/inference/patches/`，使用以下命令检查或应用：

```bash
scripts/apply_sglang_patches.sh third_party/sglang decode-owners
```

边界约定见 `docs/MEMT_SGLANG_BOUNDARY.md`。
