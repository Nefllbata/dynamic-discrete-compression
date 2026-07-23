# Audit Evidence

审计命令会在本目录生成机器可读的本机证据；这些生成文件均被
`.gitignore` 忽略，不能作为实验结果提交。

- `environment.json`：版本、CUDA 和随机性配置的隐私安全快照。
- `preflight.json`：每条核心测试/脚本命令的 argv、UTC 起止时间、返回码和
  指向 stdout/stderr 日志的相对路径。
- `logs/`：preflight 子进程的原始 stdout/stderr。
- `submission_audit.json`：打包阻断项与“尚无正式实验”的 readiness notice。

运行顺序：

```bash
python scripts/capture_environment.py
python scripts/preflight_audit.py
python scripts/check_submission.py --root . --strict
```

当前实验 manifest 预期为 `not_run`。这会使 submission audit 报告
`submission_ready: false`，但不是代码或测试失败；只有伪造 `completed` 状态、
缓存、数据、checkpoint、缺失必需源文件或不完整的 `results/` 才是 strict 阻断项。
