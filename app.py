# ============================================================================
# FireCrawl Agent - Streamlit 前端界面
# ============================================================================
# 本文件是项目的 Web UI 层，负责：
#   1. 提供文档上传界面（侧边栏）
#   2. 初始化工作流引擎（加载文档→嵌入→建索引→创建 CRAG 工作流）
#   3. 对话交互（用户提问→调用工作流→流式展示答案→显示调试日志）
#   4. Beam Cloud 云端部署入口
#
# 异步处理说明：
#   LlamaIndex Workflow 是异步的（async/await），但 Streamlit 是同步框架。
#   这里用 nest_asyncio 让 Streamlit 的同步事件循环能运行异步工作流，
#   再通过 asyncio.run() 桥接两层。
# ============================================================================

from contextlib import redirect_stdout
import io
from workflow import CorrectiveRAGWorkflow
from llama_index.core import Settings
from llama_index.embeddings.fastembed import FastEmbedEmbedding
from llama_index.vector_stores.milvus import MilvusVectorStore
from llama_index.core import StorageContext
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.llms.openai import OpenAI
from llama_index.core.llms.custom import CustomLLM
from llama_index.core.base.llms.types import CompletionResponse, CompletionResponseGen
import openai
import time
import uuid
import tempfile
import gc
import base64
import qdrant_client
import streamlit as st
import asyncio
import os
import sys
import logging
from dotenv import load_dotenv
import nest_asyncio

# ---- 补丁：让 Streamlit 的同步事件循环支持异步操作 ----
# Streamlit 内部运行在一个同步事件循环中，
# 而 LlamaIndex Workflow 的步骤都是 async def 的。
# nest_asyncio.apply() 修改 asyncio 的事件循环策略，
# 允许在已经运行的事件循环中嵌套执行新的异步任务。
nest_asyncio.apply()

# 加载 .env 文件中的环境变量（FIRECRAWL_API_KEY, OPENAI_API_KEY）
load_dotenv()


# ==========================================================================
# Streamlit 页面配置
# ==========================================================================
st.set_page_config(page_title="Corrective RAG Demo", layout="wide")


# ==========================================================================
# 会话状态初始化
# ==========================================================================
# Streamlit 的 session_state 类似一个字典，用于在多次页面刷新间保持状态。
# 每次用户交互（输入、点击）都会触发整个脚本重新执行，
# 因此所有需要「记住」的东西都必须存到 session_state 中。

# 为每个浏览器会话分配唯一 ID，用于文件缓存键
if "id" not in st.session_state:
    st.session_state.id = uuid.uuid4()
    st.session_state.file_cache = {}

# 工作流实例（核心状态，上传文档后才初始化）
if "workflow" not in st.session_state:
    st.session_state.workflow = None

# 对话历史：[{role: "user"/"assistant", content: "..."}, ...]
if "messages" not in st.session_state:
    st.session_state.messages = []

# 工作流执行日志列表（每次查询一条日志字符串）
if "workflow_logs" not in st.session_state:
    st.session_state.workflow_logs = []

session_id = st.session_state.id


# ==========================================================================
# 自定义 LLM（绕过 LlamaIndex OpenAI 类的模型名校验）
# 直接用 openai SDK 调 DeepSeek，实现 LlamaIndex LLM 接口
# ==========================================================================
class DeepSeekLLM(CustomLLM):
    """DeepSeek 自定义 LLM，用 openai SDK 直连，不校验模型名。"""
    model: str = "deepseek-chat"
    api_key: str = ""
    api_base: str = "https://api.deepseek.com"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._client = openai.OpenAI(
            api_key=self.api_key, base_url=self.api_base
        )

    @property
    def metadata(self):
        return {"model": self.model, "api_base": self.api_base}

    def complete(self, prompt: str, **kwargs):
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        return CompletionResponse(text=resp.choices[0].message.content)

    async def acomplete(self, prompt: str, **kwargs):
        import asyncio
        loop = asyncio.get_event_loop()
        resp = await loop.run_in_executor(
            None, lambda: self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                **kwargs,
            )
        )
        return CompletionResponse(text=resp.choices[0].message.content)

    def stream_complete(self, prompt: str, **kwargs):
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
            **kwargs,
        )
        for chunk in resp:
            if chunk.choices[0].delta.content:
                yield CompletionResponse(text=chunk.choices[0].delta.content, delta=chunk.choices[0].delta.content)


# ==========================================================================
# LLM 加载（缓存资源）
# ==========================================================================
@st.cache_resource
def load_llm():
    """
    加载 DeepSeek 自定义 LLM 实例。
    """
    return DeepSeekLLM(
        api_key=os.getenv("DEEPSEEK_API_KEY"),
    )


@st.cache_resource
def load_embed_model():
    """
    加载 FastEmbed 嵌入模型（BGE-large，1024 维）。
    local_files_only=True 跳过 HF 联网校验，直接从本地缓存加载。
    """
    return FastEmbedEmbedding(
        model_name="BAAI/bge-large-en-v1.5",
        cache_dir="./hf_cache",
        local_files_only=True,
    )


def reset_chat():
    """清空对话历史并触发垃圾回收。"""
    st.session_state.messages = []
    gc.collect()


def initialize_workflow_empty():
    """
    初始化一个空文档的工作流——直接走网络搜索模式。
    所有问题都将触发 FireCrawl 搜索回退，相当于一个联网搜索聊天机器人。
    """
    try:
        with st.spinner("Initializing web search mode..."):
            # 创建一个仅含空白占位文档的 Milvus 索引
            # 空文本永远不会被判为相关，从而每次查询都自动触发网络搜索
            from llama_index.core.schema import Document as LlamaDocument
            vector_store = MilvusVectorStore(
                uri="./milvus_demo.db", dim=1024, overwrite=True
            )
            embed_model = load_embed_model()
            Settings.embed_model = embed_model
            llm = load_llm()
            Settings.llm = llm
            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            index = VectorStoreIndex.from_documents(
                [LlamaDocument(text="__placeholder__")],
                storage_context=storage_context,
            )
            if "FIRECRAWL_API_KEY" not in os.environ:
                raise ValueError("FireCrawl API key not found.")
            workflow = CorrectiveRAGWorkflow(
                index=index,
                firecrawl_api_key=os.environ["FIRECRAWL_API_KEY"],
                verbose=True,
                timeout=249,
                llm=llm,
            )
            st.session_state.workflow = workflow
            return workflow
    except Exception as e:
        st.error(f"Failed to initialize: {e}")
        raise e


def display_pdf(file):
    """
    在 Streamlit 中以 iframe 嵌入预览上传的 PDF 文件。

    实现方式：将 PDF 二进制内容编码为 base64，构造 data URI 格式的 iframe src。
    这样无需额外服务器即可在浏览器中渲染 PDF。
    """
    st.markdown("### PDF Preview")
    # 将 PDF 文件的二进制内容编码为 base64 字符串
    base64_pdf = base64.b64encode(file.read()).decode("utf-8")

    # 使用 data URI scheme 嵌入 PDF：data:application/pdf;base64,<base64内容>
    pdf_display = f"""<iframe src="data:application/pdf;base64,{base64_pdf}" width="400" height="100%" type="application/pdf"
                        style="height:100vh; width:100%"
                    >
                    </iframe>"""

    # unsafe_allow_html=True 允许渲染 HTML 标签（否则 Streamlit 会转义）
    st.markdown(pdf_display, unsafe_allow_html=True)


# ==========================================================================
# 工作流初始化 —— 文档上传后的处理管道
# ==========================================================================
def initialize_workflow(file_path):
    """
    完整的文档加载→嵌入→建索引→创建工作流管道。

    参数:
        file_path: 包含 PDF 文件的临时目录路径

    流程:
        1. SimpleDirectoryReader 读取目录下的 PDF，自动分段
        2. 创建 Milvus 本地向量库（基于文件的嵌入式向量数据库）
        3. 加载 FastEmbed 嵌入模型（BGE-large），将文档段转为 1024 维向量
        4. 生成 VectorStoreIndex（向量索引），后续用于相似度检索
        5. 创建 CorrectiveRAGWorkflow 实例

    为什么选 Milvus 而不是 Chroma/FAISS？
        - Milvus 支持本地文件存储（无需启动服务进程），适合 Demo 场景
        - 与 LlamaIndex 集成成熟，API 简洁
        - 支持持久化，重启后无需重建索引

    为什么选 BGE-large 嵌入模型？
        - BGE（BAAI General Embedding）在 MTEB 基准上排名前列
        - FastEmbed 是 ONNX 加速版，CPU 推理速度足够，无需 GPU
        - 1024 维向量在精度和存储间取得平衡
    """
    try:
        with st.spinner("Loading documents and initializing the workflow..."):
            # ---- Step 1: 加载文档 ----
            # SimpleDirectoryReader 自动检测目录下的文件类型并加载
            # 支持 PDF、txt、markdown 等常见格式
            documents = SimpleDirectoryReader(file_path).load_data()
            print(f"DEBUG: Loaded {len(documents)} documents")
            for i, doc in enumerate(documents):
                print(f"DEBUG: Document {i} preview: {doc.text[:100]}...")

            # ---- Step 2: 创建 Milvus 向量存储 ----
            # uri="./milvus_demo.db": 本地文件存储，进程内模式
            # dim=1024: 向量维度，必须与嵌入模型输出维度一致
            # overwrite=True: 每次上传新文档时清空旧的向量数据
            vector_store = MilvusVectorStore(
                uri="./milvus_demo.db", dim=1024, overwrite=True
            )
            print("DEBUG: Milvus vector store created")

            # ---- Step 3: 设置嵌入模型 ----
            embed_model = load_embed_model()
            Settings.embed_model = embed_model  # 设为 LlamaIndex 全局嵌入模型
            print("DEBUG: Embedding model set")

            # ---- Step 4: 设置 LLM ----
            llm = load_llm()
            print("DEBUG: LLM loaded")

            Settings.llm = llm
            # ---- Step 5: 创建存储上下文 ----
            # StorageContext 管理向量存储和文档存储的关联关系
            storage_context = StorageContext.from_defaults(
                vector_store=vector_store)
            print("DEBUG: Storage context created")

            # ---- Step 6: 构建向量索引 ----
            # from_documents() 做了三件事：
            #   1. 将文档切分为节点（Node / Chunk）
            #   2. 用嵌入模型将每个节点转为 1024 维向量
            #   3. 将向量存入 Milvus，建立索引
            index = VectorStoreIndex.from_documents(
                documents,
                storage_context=storage_context,
            )
            print("DEBUG: Index created")

            # ---- Step 7: 检查必要的 API Key ----
            if "FIRECRAWL_API_KEY" not in os.environ:
                raise ValueError("FireCrawl API key not found. Please enter it in the sidebar.")

            # ---- Step 8: 创建 CRAG 工作流 ----
            # timeout=249: 工作流整体超时（秒），含 LLM 调用 + 网络搜索
            # verbose=True: 启用详细 DEBUG 日志
            workflow = CorrectiveRAGWorkflow(
                index=index,
                firecrawl_api_key=os.environ["FIRECRAWL_API_KEY"],
                verbose=True,
                timeout=249,  # Increased timeout to match workflow execution
                llm=llm
            )
            print("DEBUG: Workflow created")

            # 保存到会话状态中，后续对话使用
            st.session_state.workflow = workflow
            return workflow
    except Exception as e:
        st.error(f"Failed to initialize workflow: {e}")
        raise e


# ==========================================================================
# 异步工作流执行
# ==========================================================================
async def run_workflow(query):
    """
    异步执行 CRAG 工作流并捕获调试日志。

    参数:
        query: 用户在聊天框输入的问题字符串

    返回:
        工作流最终输出的结果对象

    日志捕获机制：
        用 redirect_stdout 将工作流内部所有 print() 输出重定向到
        StringIO 缓冲区，执行完毕后取出作为调试日志展示给用户。
        这样用户在 UI 中能看到「检索→评估→搜索→生成」的完整过程。
    """
    try:
        # 重定向标准输出到 StringIO，捕获所有 DEBUG print 日志
        f = io.StringIO()
        with redirect_stdout(f):
            # asyncio.wait_for 给工作流执行加上超时保护（120 秒）
            # 防止 LLM API 挂起时 UI 无限等待
            result = await asyncio.wait_for(
                st.session_state.workflow.run(query_str=query),
                timeout=120  # 2 minutes timeout
            )

        # 取出捕获的日志并存储到 session_state
        logs = f.getvalue()
        if logs:
            st.session_state.workflow_logs.append(logs)

        return result
    except asyncio.TimeoutError:
        st.error("Workflow execution timed out after 2 minutes")
        raise Exception("Workflow execution timed out")
    except Exception as e:
        st.error(f"Workflow execution failed: {e}")
        raise e


# ==========================================================================
# 侧边栏 —— 文档上传区域
# ==========================================================================
with st.sidebar:

    st.header("Add your documents!")

    # 限制只接受 PDF 文件
    uploaded_file = st.file_uploader("Choose your `.pdf` file", type="pdf")

    if uploaded_file:
        try:
            # ---- 将上传的文件存到临时目录 ----
            # TemporaryDirectory 在 with 块结束后自动清理
            with tempfile.TemporaryDirectory() as temp_dir:
                file_path = os.path.join(temp_dir, uploaded_file.name)

                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getvalue())

                # 文件缓存键 = 会话ID + 文件名
                # 同一会话中重复上传同一文件时跳过重建索引
                file_key = f"{session_id}-{uploaded_file.name}"
                st.write("Indexing your document...")

                if file_key not in st.session_state.get('file_cache', {}):
                    # 首次上传：初始化完整的工作流管道
                    workflow = initialize_workflow(temp_dir)
                    st.session_state.file_cache[file_key] = workflow
                else:
                    # 已缓存：直接复用之前创建的工作流实例
                    st.session_state.workflow = st.session_state.file_cache[file_key]

                # Inform the user that the file is processed and Display the PDF uploaded
                st.success("Ready to Chat!")
                display_pdf(uploaded_file)
        except Exception as e:
            st.error(f"An error occurred: {e}")
            st.stop()

    # ---- 分割线：不上传文档，直接联网搜索 ----
    st.divider()
    st.caption("或者跳过上传，直接联网搜索：")
    if st.button("Start without documents (Web Search Only)"):
        if "FIRECRAWL_API_KEY" not in os.environ:
            st.error("请先在 .env 中配置 FIRECRAWL_API_KEY")
        else:
            initialize_workflow_empty()
            st.success("Web search mode ready! Ask anything.")
            st.rerun()

# ==========================================================================
# 主界面 —— 标题、Logo、动画展示
# ==========================================================================
# 使用 columns 布局：左侧主内容区 vs 右侧清空按钮
col1, col2 = st.columns([6, 1])

with col1:
    # 页面主标题
    st.markdown('''
        <h1 style="text-align: center; font-weight: 500; color: #8de2ff;">
            Corrective RAG Agentic Workflow
        </h1>
    ''', unsafe_allow_html=True)

    # 技术栈 Logo 展示行
    st.markdown('''
        <div style="text-align: center; margin: 20px 0;">
            <div style="display: flex; justify-content: center; align-items: center; gap: 20px; flex-wrap: wrap;">
                <div style="text-align: center;">
                    <img src="https://mintlify.s3.us-west-1.amazonaws.com/firecrawl/logo/logo-dark.png" alt="Firecrawl" style="height: 60px; margin-bottom: 5px;">
                </div>
                <div style="text-align: center;">
                    <img src="https://i.ibb.co/m5RtcvnY/beam-logo.png" alt="Beam Cloud" style="height: 60px; margin-bottom: 5px;">
                </div>
                <div style="text-align: center;">
                    <img src="https://milvus.io/images/layout/milvus-logo.svg" alt="Milvus" style="height: 60px; margin-bottom: 5px;">
                </div>
                <div style="text-align: center;">
                    <img src="https://www.comet.com/site/wp-content/uploads/2024/09/comet-logo-1.png" alt="CometML" style="height: 60px; margin-bottom: 5px;">
                </div>
            </div>
        </div>
    ''', unsafe_allow_html=True)

    # 工作流架构动画 GIF（展示四步流程）
    # 首次加载时显示，点击「Clear」后隐藏
    if "show_animation" not in st.session_state:
        st.session_state.show_animation = True

    if st.session_state.show_animation:
        st.image("https://d3e0luujhwn38u.cloudfront.net/original/img/original/186727/fbd774b8-29da-479a-a60c-880f84d66424.gif", use_container_width=True)

with col2:
    # 清空对话按钮：重置对话历史并隐藏动画
    if st.button("Clear ↺", on_click=reset_chat):
        st.session_state.show_animation = False


# ==========================================================================
# 对话历史渲染
# ==========================================================================
# 每次页面刷新时，遍历历史消息重新渲染整个对话
for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

    # 如果是用户消息且带有日志索引，在用户消息下方显示可展开的调试日志
    # 条件 i < len(...) - 1：确保不会在最后一条消息后面显示空日志
    if message["role"] == "user" and "log_index" in message and i < len(st.session_state.messages) - 1:
        log_index = message["log_index"]
        if log_index < len(st.session_state.workflow_logs):
            # expander 默认收起，避免干扰阅读
            with st.expander("View Workflow Execution Logs", expanded=False):
                st.code(
                    st.session_state.workflow_logs[log_index], language="text")


# ==========================================================================
# 聊天输入处理 —— 核心交互逻辑
# ==========================================================================
# st.chat_input 在页面底部显示一个聊天输入框（类 ChatGPT 风格）
if prompt := st.chat_input("Ask a question about your documents..."):
    # ---- 记录用户消息 ----
    # log_index 预留日志位置：先占位，工作流执行后对应索引处会写入日志
    log_index = len(st.session_state.workflow_logs)
    st.session_state.messages.append(
        {"role": "user", "content": prompt, "log_index": log_index})

    # 渲染用户消息气泡
    with st.chat_message("user"):
        st.markdown(prompt)

    if st.session_state.workflow:
        try:
            # asyncio.run() 将异步工作流桥接到 Streamlit 同步上下文中
            # 内部会创建临时事件循环执行 run_workflow()
            result = asyncio.run(run_workflow(prompt))

            # 在助手消息之前展示工作流执行日志（可展开）
            if log_index < len(st.session_state.workflow_logs):
                with st.expander("View Workflow Execution Logs", expanded=False):
                    st.code(
                        st.session_state.workflow_logs[log_index], language="text")

            # ---- 渲染助手回复（打字机效果） ----
            with st.chat_message("assistant"):
                message_placeholder = st.empty()  # 占位符，用于逐词更新
                full_response = ""

                # 从工作流结果中提取文本
                if hasattr(result, 'response'):
                    result_text = result.response
                else:
                    result_text = str(result)

                # 逐词渲染，模拟打字机效果
                words = result_text.split()
                for i, word in enumerate(words):
                    full_response += word + " "
                    # 更新占位符内容，末尾加 ▌ 模拟闪烁光标
                    message_placeholder.markdown(full_response + "▌")
                    # 每个词之间停顿 0.1 秒
                    if i < len(words) - 1:  # 最后一个词不加延迟
                        time.sleep(0.1)

                # 最终显示完整回答（无光标）
                message_placeholder.markdown(full_response)

        except Exception as e:
            st.error(f"Error running workflow: {e}")
            full_response = f"An error occurred while processing your request: {e}"
            st.markdown(full_response)

            # 注意：以下为错误分支中的冗余流式渲染代码，
            # 如果前面的 st.error 已终止执行，这段代码不会运行，
            # 属于历史遗留，实际建议移除以避免混淆
            words = result.split()
            for i, word in enumerate(words):
                full_response += word + " "
                message_placeholder.markdown(full_response + "▌")
                if i < len(words) - 1:
                    time.sleep(0.1)
            message_placeholder.markdown(full_response)

    # ---- 将助手回复写入对话历史 ----
    st.session_state.messages.append(
        {"role": "assistant", "content": full_response})
