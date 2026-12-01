# 部署说明

## 一、三种方式

### 方式 A：本机/局域网（最简单）

```powershell
Copy-Item .env.example .env
notepad .env                 # 填 DEEPSEEK_API_KEY 和 APP_API_KEYS
powershell -ExecutionPolicy Bypass -File run_prod.ps1
```

监听 `0.0.0.0:8000`，同一局域网的同事可以用你的内网 IP 访问。

> 不要用 `python api.py` 上生产——它监听 `127.0.0.1`，且没有日志文件。

### 方式 B：Docker

```powershell
docker build -t kb-agent .
docker run -d --name kb -p 8000:8000 --env-file .env kb-agent
```

`.env` 通过 `--env-file` 注入，**不要 COPY 进镜像**（`.dockerignore` 已排除）。

### 方式 C：云平台（Render / Railway / 阿里云）

1. 仓库推到 GitHub
2. 平台里选「Web Service」，指向本仓库
3. 启动命令：`python -m uvicorn api:app --host 0.0.0.0 --port $PORT`
4. 环境变量在平台面板里配置（同 `.env` 的内容）

> 端口要用平台给的 `$PORT`，不能写死 8000。

## 二、环境变量清单

| 变量 | 必填 | 默认 | 说明 |
|---|---|---|---|
| `DEEPSEEK_API_KEY` | ✅ | — | 模型厂商 key |
| `APP_API_KEYS` | ✅ | 随机生成 | 本服务对外 key，逗号分隔多个 |
| `MODEL_NAME` | | `deepseek-chat` | 模型名 |
| `MODEL_BASE_URL` | | `https://api.deepseek.com` | 兼容接口地址 |
| `RATE_LIMIT_PER_MIN` | | `20` | 每 key 每分钟请求数 |
| `MAX_HISTORY_MESSAGES` | | `20` | 单会话历史条数上限 |
| `ENABLE_RERANK` | | `1` | 是否开精排（关掉省 800ms） |

## 三、上线前检查

- [ ] `.env` 没有提交到仓库（`git check-ignore .env` 应该有输出）
- [ ] `APP_API_KEYS` 不是示例值 `my-secret-key`
- [ ] `DEEPSEEK_API_KEY` 有效（跑一次 `python agent.py "包邮吗"`）
- [ ] 防火墙/安全组放行端口
- [ ] 用公网 IP 访问 `/health` 返回 200
- [ ] 用错 key 访问 `/chat` 返回 401（确认鉴权真生效）

## 四、六个必踩的坑

| 坑 | 现象 | 原因 |
|---|---|---|
| `--host 127.0.0.1` | 外网访问不了 | 只监听回环地址 |
| 单进程 + 内存会话 | 重启后对话全丢 | 会话存在进程内存 |
| 单进程限流 | 多实例时额度被放大 | 计数在各自内存 |
| nginx 缓冲 | 流式变一次性返回 | 需要 `X-Accel-Buffering: no`（代码已加） |
| 首次请求很慢 | 用户等 30 秒 | 语义模型在现下载，Dockerfile 已预下载 |
| key 打进镜像 | 泄露 | 用 `--env-file`，`.dockerignore` 排除 `.env` |

## 五、上线后的监控

最少要看四个数：

1. **错误率**：5xx 占比，`502/503` 说明上游有问题
2. **延迟**：p50 / p95，精排开启时 p95 会明显上升
3. **限流命中**：429 次数，突然升高可能是被刷
4. **token 消耗**：按天统计，直接对应成本

这些现在只能看日志（`logs/server-*.log`），下一步可以接 Prometheus。

## 六、回滚

```
代码回滚：git revert <commit>  → 重新部署
配置回滚：改回 .env 里的旧值 → 重启
```

**模型和 prompt 的改动要有版本观念**：prompt 改差了效果会掉，而评测集能帮你发现。
上线前跑一遍 `python eval/compare.py eval/questions_v2.json`，对比改动前后的数字。
