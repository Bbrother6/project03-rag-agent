# 客服知识库 Agent —— 生产镜像
#
# 构建：docker build -t kb-agent .
# 运行：docker run -p 8000:8000 -e DEEPSEEK_API_KEY=sk-xxx -e APP_API_KEYS=my-key kb-agent

FROM python:3.12-slim

# 不写 .pyc、不缓冲输出（否则日志会憋着不打印）
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_ENDPOINT=https://hf-mirror.com

WORKDIR /app

# 先只拷依赖清单再安装：
# 代码改动时这一层能命中缓存，不用每次重装几十兆的包
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 预下载语义模型（约 90MB）。
# 不做这步的话，第一个请求会现场下载，用户要等半分钟。
# 想减小镜像体积可以注释掉，运行时靠网络拉取。
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-zh-v1.5')"

# 再拷代码：改代码只会让最后这层失效
COPY . .

# 容器里必须监听 0.0.0.0，监听 127.0.0.1 的话宿主机访问不到
EXPOSE 8000

# 注意：这里不加 --reload，生产不需要热重载
CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
