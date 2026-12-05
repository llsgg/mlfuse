# MLFuse 跨服务器迁移

当前公开分支提供迁移说明。完整源码、历史实验分支、标签和检查点存于原服务器生成的 `mlfuse-server-migration.bundle`。请通过自己的服务器间文件传输渠道将该文件复制到新服务器，执行：

```bash
sha256sum mlfuse-server-migration.bundle
git clone -b main ./mlfuse-server-migration.bundle mlfuse
cd mlfuse
git fsck --full
```

本次迁移包 SHA-256 为 `d2b6cb926bdc973b5f9f03645e4dceb337d9be01c0677c2444c48d4e4caec7db`。恢复后参见检出目录的 README.md 配置 MSRS 数据和 Python 环境。用 `git branch -r` 可查看迁移的实验分支。
