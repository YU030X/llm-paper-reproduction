# Git workflow and CI diagnosis

## Undo a published change

Use `git revert` for a bad change already merged into a shared branch. It creates an inverse commit and preserves shared history. Review the inverse diff before opening a pull request, especially if newer changes touch the same lines.

```sh
git switch -c fix/revert-navbar
git revert --no-edit abc1234
git show --stat HEAD
```

| Location | Recovery |
| --- | --- |
| Shared branch | Inverse commit |
| Merge commit | Check the mainline parent before reverting |

## Find the first regression

已知一个正常版本和一个故障版本时，用 `git bisect run` 把测试自动化。测试退出码 `125` 表示无法测试当前提交，Git 会跳过它。确认找到的提交及其父提交确实有差异，再执行 `git bisect reset`。

```sh
git bisect start
git bisect bad HEAD
git bisect good v1.4.0
git bisect run ./scripts/check-import.sh
git bisect reset
```

| Exit code | Meaning |
| --- | --- |
| 0 | Good |
| 1 | Bad |
| 125 | Skip |

## Missing history on a CI runner

A shallow clone can leave the default branch or common ancestor unavailable. If `git merge-base` fails in a diff job, inspect the checkout and fetch the base reference plus sufficient history. For a GitHub Actions checkout, `fetch-depth: 0` fetches full history.

```yaml
- uses: actions/checkout@v4
  with:
    fetch-depth: 0
- run: git merge-base HEAD origin/main
```

| Job | History needed |
| --- | --- |
| Build current tree | Current commit |
| Compute changed files | Both tips and common ancestor |

## Reproduce a failing CI step

要在本地复现失败，先定位第一个失败步骤并记下 runner 的运行时版本。用同一份 lockfile 和 `npm ci` 做干净安装。保留失败日志与可复现的输入，缓存 key 应包含锁文件摘要与运行时版本。

```sh
node --version
npm ci
npm run test:unit
```

| CI 差异 | 先核对 |
| --- | --- |
| 依赖解析 | lockfile 和包管理器 |
| 仅 CI 失败 | 运行时、工作目录和时区 |
