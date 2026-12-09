# Linux service triage

## Filesystem capacity

When a write reports no space left, use `df -h` for filesystem blocks and `df -i` for inodes. A cache with millions of tiny files can exhaust inodes while blocks remain free. Use `du -x` to inspect disk usage without walking into other mounted filesystems.

```sh
df -h /var
df -i /var
du -x -h -d 1 /var | sort -h
```

| Symptom | Likely limit |
| --- | --- |
| IUse% is 100% | Inodes |
| Use% is 100% | Blocks |

## A deleted file still holds space

删除正在写入的日志后，文件名消失，但只要进程还持有描述符，磁盘空间就不会释放。用 `lsof +L1` 找到链接数小于 1 的打开文件。确认拥有者以后，按服务的日志轮转流程让它 reopen。

```sh
sudo lsof +L1
sudo journalctl -u notes.service --since '15 minutes ago'
```

| 观察 | 排查方向 |
| --- | --- |
| df 高而 du 低 | 已删除但仍打开的文件 |
| 描述符指向旧日志 | 通知应用重新打开日志 |

## Identify kernel memory kills

Exit code 137 indicates a process was killed with SIGKILL in the usual shell convention. To confirm an out of memory (OOM) kill, inspect the kernel journal. For a cgroup v2 service, check `memory.events` and its `oom_kill` counter to find whether the service hit its memory limit.

```sh
journalctl -k -b --grep='Out of memory|Killed process'
cat /sys/fs/cgroup/system.slice/notes.service/memory.events
```

| Evidence | Source |
| --- | --- |
| Victim and PID | Kernel journal |
| Count of kills in a group | memory.events |

## Confirm a service is listening

服务启动后先用 `ss -ltnp` 核对监听端口和进程。绑定到 `127.0.0.1` 可供本机反向代理访问。若需要从另一主机直连，核对监听地址与防火墙，再检查服务日志中的 bind 错误。

```sh
ss -ltnp '( sport = :8080 )'
curl -I http://127.0.0.1:8080/health
```

| 结果 | 下一步 |
| --- | --- |
| 没有 listener | 查服务状态和日志 |
| 仅监听 loopback | 核对访问路径 |
