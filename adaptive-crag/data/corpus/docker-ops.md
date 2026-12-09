# Docker Compose operations

## Inspect restart loops

Use `docker compose ps -a` to include stopped containers. Follow with timestamped service logs and `docker inspect` for the last exit code and `OOMKilled` flag. A container can restart too quickly to attach a shell, so start with the saved state and logs.

```sh
docker compose ps -a
docker compose logs --timestamps --tail=100 worker
docker inspect -f '{{.State.ExitCode}} {{.State.OOMKilled}}' notes-worker
```

| State | Where to look |
| --- | --- |
| Nonzero exit | Application logs and entrypoint |
| OOMKilled | Container memory settings and workload |

## Bind mounts and file ownership

绑定挂载（bind mount）沿用宿主文件的权限。容器里的进程按数值 UID 和 GID 访问文件。先比较宿主目录的 owner 与容器中的用户，再调整属主或通过 Compose 的 `user` 指定匹配的身份。

```sh
stat -c '%u:%g %a' ./notes
docker compose exec api id
```

| 场景 | 检查 |
| --- | --- |
| 读取失败 | 目录遍历和读权限 |
| 写入失败 | 目标目录 owner、UID 和 GID |

## Readiness via a health check

A running container can still be initializing. Give the database a `healthcheck` that checks readiness, then use `condition: service_healthy` on the dependent service. Keep application-level connection retries for failures after startup.

```yaml
services:
  db:
    image: postgres:16
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U postgres"]
      interval: 5s
      timeout: 3s
      retries: 10
  api:
    build: .
    depends_on:
      db:
        condition: service_healthy
```

| State | Meaning |
| --- | --- |
| Running | The container process has started |
| Healthy | The configured probe has succeeded |

## Identify Docker disk growth

用 `docker system df -v` 分开检查 image、container、local volume 和 build cache 的占用。容器日志也可能占满宿主机磁盘。对 `json-file` 日志配置 `max-size` 与 `max-file`，通过重新创建容器应用新配置。

```yaml
logging:
  driver: json-file
  options:
    max-size: "10m"
    max-file: "3"
```

| 对象 | 检查 |
| --- | --- |
| Images、volumes | docker system df |
| 容器日志 | 日志驱动与轮转配置 |

### Incident handoff matrix

Record observations from the failing host before recreating a service. Capture enough context for the next operator to compare healthy and unhealthy runs.

| Observation | Evidence to capture | Next check |
| --- | --- | --- |
| Only the deployed service exits | Compose project name, service name, exit time, and image digest | Compare the effective entrypoint with the last good release |
| One replica restarts | Timestamped application logs and the last container state | Compare request load and memory limits between replicas |
| Several services fail together | Startup order and logs for shared dependencies | Look for the first failure before investigating retries |
| The database container is running but the API cannot start | Readiness probe output and database logs around startup | Check probe credentials and whether schema initialization has finished |
| Host disk usage grows during retries | Docker disk usage by object type and per-container log sizes | Check log rotation before removing any images or volumes |
| A deployment lacks expected configuration | Resolved Compose config with secret values removed | Compare environment variable names and mount destinations |
| Files appear in a different directory | Source and destination from the actual mount configuration | Resolve the source path relative to the Compose project |
| An API is reachable only from the host | Published ports and the application listener address | Check the interface binding and the intended network path |
