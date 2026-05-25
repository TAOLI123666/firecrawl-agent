# ============================================================================
# FireCrawl Agent — Corrective RAG（纠正型检索增强生成）工作流引擎
# ============================================================================
# 核心设计思想：
#   传统 RAG（检索→直接生成）信任向量相似度分数，但「语义相似 ≠ 实际相关」。
#   例如问「Transformer 注意力机制」，检索可能返回「电源变压器」文档——向量距离近但答非所问。
#   CRAG 在检索后增加 LLM 自检环节：逐条判断文档相关性 → 发现不相关则自动触发网络搜索回退。
#
# 四步流水线：
#   Step 1: retrieve()      — Milvus 向量检索 Top-K 文档块
#   Step 2: eval_relevance() — LLM 逐条评估相关性 (yes/no)，含路由决策
#   Step 3: web_search()     — 查询重写 + FireCrawl API 网络搜索（条件触发）
#   Step 4: query_result()   — 融合本地文档 + 网络结果 → LLM 生成最终答案
#
# 技术选型：
#   LlamaIndex Workflow（事件驱动）替代 LangChain LCEL——
#   因为在条件分支场景下，事件驱动 + 类型注解路由比 LCEL 的 RunnableBranch 嵌套更轻量。
# ============================================================================

import os
from typing import Optional, Any
import re
import requests

# ---- LlamaIndex Workflow 框架 ----
# Workflow 基类管理步骤调度；Event 子类定义步骤间消息协议；
# @step 装饰器注册步骤方法；Context 是跨步骤共享的键值字典；
# StartEvent / StopEvent 分别标记工作流的入口和出口。
from llama_index.core.workflow import (
    StartEvent,
    StopEvent,
    step,
    Workflow,
    Context,
)
from llama_index.core import SummaryIndex
from llama_index.core.schema import Document
from llama_index.core.prompts import PromptTemplate
from llama_index.llms.openai import OpenAI
from llama_index.core.llms.custom import CustomLLM
from llama_index.core.base.llms.types import CompletionResponse
import openai


class DeepSeekLLM(CustomLLM):
    """DeepSeek 自定义 LLM——绕过 LlamaIndex 的模型名校验。"""
    model: str = "deepseek-chat"
    api_key: str = ""
    api_base: str = "https://api.deepseek.com"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._client = openai.OpenAI(api_key=self.api_key, base_url=self.api_base)

    @property
    def metadata(self):
        return {"model": self.model}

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
from llama_index.core.llms import LLM
from llama_index.core.base.base_retriever import BaseRetriever
from typing import List

from llama_index.core.schema import NodeWithScore
from llama_index.core.workflow import (
    Event,
)

from dotenv import load_dotenv

load_dotenv()


# ==========================================================================
# 自定义事件类 —— 工作流的「消息协议」
# 每个 Event 携带特定数据在步骤间传递。LlamaIndex Workflow 根据步骤的
# 返回类型注解自动路由到消费该类型的下一个步骤。
# ==========================================================================

class RetrieveEvent(Event):
    """检索完成事件。由 retrieve() 发出，携带从 Milvus 检索到的文档块列表。"""

    retrieved_nodes: List[NodeWithScore]  # 带相似度分数的文档节点列表


class WebSearchEvent(Event):
    """网络搜索触发事件。由 eval_relevance() 在发现不相关文档时发出。
    relevant_text 透传已通过相关性检查的文档文本。"""

    relevant_text: str


class QueryEvent(Event):
    """最终查询事件。可来自两条路径：
      - 路径 A: eval_relevance 判定全部相关 → relevant_text = 文档文本, search_text = ""
      - 路径 B: web_search 完成后 → relevant_text = 文档文本, search_text = 网络搜索结果"""

    relevant_text: str
    search_text: str


# ==========================================================================
# Prompt 模板
# ==========================================================================

# --- 文档相关性评估 Prompt ---
# 让 LLM 充当「评分员」，对每个检索到的文档块做二元判断（yes/no）。
# 为什么是二元而非数值评分？数值评分的主观偏差大（0.7 vs 0.8 取决于 prompt），
# 二元判断只需区分「相关 vs 不相关」，一致性更高。
DEFAULT_RELEVANCY_PROMPT_TEMPLATE = PromptTemplate(
    template="""As a grader, your task is to evaluate the relevance of a document retrieved in response to a user's question.

    Retrieved Document:
    -------------------
    {context_str}

    User Question:
    --------------
    {query_str}

    Evaluation Criteria:
    - Consider whether the document contains keywords or topics related to the user's question.
    - The evaluation should not be overly stringent; the primary objective is to identify and filter out clearly irrelevant retrievals.

    Decision:
    - Assign a binary score to indicate the document's relevance.
    - Use 'yes' if the document is relevant to the question, or 'no' if it is not.

    Please provide your binary score ('yes' or 'no') below to indicate the document's relevance to the user question."""
)

# --- 查询重写 Prompt ---
# 用户的自然语言问题（如「这个方法为什么效果好」）直接搜网络效果差。
# 先用 LLM 重写为关键词查询（如「XX方法 有效性 原理 分析」），提升搜索引擎召回质量。
DEFAULT_TRANSFORM_QUERY_TEMPLATE = PromptTemplate(
    template="""Your task is to refine a query to ensure it is highly effective for retrieving relevant search results. \n
    Analyze the given input to grasp the core semantic intent or meaning. \n
    Original Query:
    \n ------- \n
    {query_str}
    \n ------- \n
    Your goal is to rephrase or enhance this query to improve its search performance. Ensure the revised query is concise and directly aligned with the intended search objective. \n
    Respond with the optimized query only:"""
)


class CorrectiveRAGWorkflow(Workflow):
    """
    纠正型 RAG 工作流。

    四步流水线：
      Step 1: retrieve()      — 从 Milvus 向量库检索 Top-K 文档块
      Step 2: eval_relevance() — LLM 逐条评估每个文档块的相关性 (yes/no)
                ├─ 全部 yes → 直接跳到 Step 4 生成答案（跳过网络搜索）
                └─ 任一 no  → 进入 Step 3 触发网络搜索回退
      Step 3: web_search()    — LLM 重写查询 + FireCrawl API 搜索网络
      Step 4: query_result()  — 融合本地文档 + 网络结果 → LLM 生成最终答案
    """

    def __init__(
        self,
        index,                    # LlamaIndex VectorStoreIndex，已加载文档的索引
        firecrawl_api_key: str,   # FireCrawl API 密钥，用于网络搜索回退
        llm: Optional[LLM] = None,
        **kwargs: Any
    ) -> None:
        """初始化工作流。"""
        super().__init__(**kwargs)
        self.index = index
        self.firecrawl_api_key = firecrawl_api_key

        # LLM 初始化：优先使用外部传入的实例，否则创建默认的 gpt-4o
        if llm is not None:
            self.llm = llm
        else:
            # ---- 原 gpt-4o 配置（注释保留，便于回退） ----
            # self.llm = OpenAI(model="gpt-4o", api_key=os.getenv("OPENAI_API_KEY"))
            # ---- Ollama 本地模型备选方案 ----
            # self.llm = Ollama(model="gemma3:4b", base_url="http://localhost:11434", temperature=0.1)
            # ---- DeepSeek（自定义 LLM，绕过模型名校验） ----
            self.llm = DeepSeekLLM(api_key=os.getenv("DEEPSEEK_API_KEY"))

        # 将 LLM 同步到 LlamaIndex 全局设置，确保其他组件（检索器、响应合成器）共用
        from llama_index.core import Settings
        Settings.llm = self.llm

    # ======================================================================
    # Step 1: retrieve —— 向量检索
    # ======================================================================
    @step
    async def retrieve(self, ctx: Context, ev: StartEvent) -> Optional[RetrieveEvent]:
        """
        从 Milvus 向量存储中检索与用户查询最相关的 Top-K 文档块。

        这段代码定义了一个异步的、由特定事件触发的工作流节点。
        它的作用是在接收到启动信号后，利用当前的上下文信息去执行一次信息检索任务，
        并在完成后将检索到的结果打包成一个新的事件，传递给后续的 AI 流程。
        
        输入: StartEvent（携带 query_str 和可选的 retriever_kwargs）
        输出: RetrieveEvent（携带检索到的 NodeWithScore 列表）
        异步原因: Milvus 客户端支持异步查询，后续 LLM 调用也异步，整体不阻塞事件循环。
        """
        # 从 StartEvent 提取用户问题和检索器配置
        query_str = ev.get("query_str")
        retriever_kwargs = ev.get("retriever_kwargs", {})

        print(f"DEBUG: retrieve - query_str: {query_str}")
        print(f"DEBUG: retrieve - retriever_kwargs: {retriever_kwargs}")

        # 防御：无问题时终止
        if query_str is None:
            print("DEBUG: retrieve - query_str is None, returning None")
            return None

        # 将索引包装为检索器，默认使用向量相似度检索
        retriever: BaseRetriever = self.index.as_retriever(**retriever_kwargs)
        print(f"DEBUG: retrieve - retriever created: {type(retriever)}")

        # query_str → 嵌入向量 → Milvus 相似度搜索 → Top-K 文档块
        result = retriever.retrieve(query_str)
        print(f"DEBUG: retrieve - retrieved {len(result)} nodes")

        if result:
            print(f"DEBUG: retrieve - first node preview: {result[0].text[:100]}...")

        # 将检索结果和原始问题存入 Context，供后续步骤读取
        await ctx.set("retrieved_nodes", result)
        await ctx.set("query_str", query_str)
        return RetrieveEvent(retrieved_nodes=result)

    # ======================================================================
    # Step 2: eval_relevance —— LLM 相关性评估（路由/决策步骤）
    # ======================================================================
    # 这是 CRAG 区别于朴素 RAG 的核心——「自检与纠正」。
    # 传统 RAG 信任向量相似度分数，但语义相似度 ≠ 实际相关性。
    # 这里用 LLM 对每个文档块做二次判断，拦截「向量近但答非所问」的误召回。
    #
    # 路由决策：
    #   - 全部文档判为 yes → 直接进入 query_result 生成答案（跳过网络搜索）
    #   - 任一文档判为 no  → 进入 web_search 步骤补充外部知识
    #
    # 返回类型注解 WebSearchEvent | QueryEvent 让 LlamaIndex 自动选择路由。
    @step
    async def eval_relevance(
        self, ctx: Context, ev: RetrieveEvent
    ) -> WebSearchEvent | QueryEvent:
        """对每个检索到的文档块进行二元相关性评估并决定路由。"""
        retrieved_nodes = ev.retrieved_nodes
        query_str = await ctx.get("query_str")

        print(f"DEBUG: Retrieved {len(retrieved_nodes)} nodes")
        print(f"DEBUG: Query: {query_str}")

        # 逐条让 LLM 评估每个文档块的相关性
        relevancy_results = []
        for i, node in enumerate(retrieved_nodes):
            print(f"DEBUG: Node {i} text preview: {node.text[:100]}...")
            # 将文档内容和问题填入评估 prompt
            prompt = DEFAULT_RELEVANCY_PROMPT_TEMPLATE.format(
                context_str=node.text, query_str=query_str)
            try:
                # 优先异步调用（acomplete），不阻塞事件循环
                relevancy = await self.llm.acomplete(prompt)
                relevancy_results.append(relevancy.text.lower().strip())
                print(f"DEBUG: Node {i} relevancy: {relevancy.text}")
            except Exception as e:
                # 部分本地模型不支持异步，回退到同步调用
                relevancy = self.llm.complete(prompt)
                relevancy_results.append(relevancy.text.lower().strip())
                print(f"DEBUG: Node {i} relevancy (sync): {relevancy.text}")

        print(f"DEBUG: All relevancy results: {relevancy_results}")

        # 清洗 DeepSeek-R1 等推理模型的 <think>...</think> 思考过程标签
        relevancy_results_striped = [re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL).strip() for s in relevancy_results]

        # 收集被判定为 yes 的文档文本（用包含匹配而非精确匹配，因为 LLM 可能扩展输出）
        relevant_texts = [
            retrieved_nodes[i].text
            for i, result in enumerate(relevancy_results_striped)
            if "yes" in result.lower()
        ]
        relevant_text = "\n".join(relevant_texts)

        print(f"DEBUG: Relevant texts count: {len(relevant_texts)}")
        print(f"DEBUG: Relevant text preview: {relevant_text[:200]}...")

        # 路由决策：一票否决——任一文档不相关就触发网络搜索
        if "no" in relevancy_results_striped:
            print("DEBUG: Some documents irrelevant, returning WebSearchEvent")
            return WebSearchEvent(relevant_text=relevant_text)
        else:
            print("DEBUG: All documents relevant, returning QueryEvent")
            # 全部相关，search_text 为空，直接进入答案生成
            return QueryEvent(relevant_text=relevant_text, search_text="")

    # ======================================================================
    # 辅助方法：FireCrawl 网络搜索
    # 为什么用 FireCrawl 而非 Google/Bing Search API？
    #   - 专为 AI Agent 设计，返回结构化 title+description+URL
    #   - 无需处理 HTML 解析，返回即用型文本
    # 为什么直接 HTTP 调用而非用 firecrawl-py SDK？
    #   - 减少依赖版本冲突；Search 端点足够简单
    #   - 直接 HTTP 可精确控制超时和重试策略
    # ======================================================================
    def _firecrawl_search(self, query: str, limit: int = 5) -> str:
        """调用 FireCrawl Search API 执行网络搜索。"""
        url = "https://api.firecrawl.dev/v1/search"

        payload = {
            "query": query,       # 经过 LLM 重写后的优化查询
            "limit": 5,
            "timeout": 60000,     # FireCrawl 端最长等待 60s
        }

        headers = {
            "Authorization": f"Bearer {self.firecrawl_api_key}",
            "Content-Type": "application/json"
        }

        try:
            response = requests.post(url, json=payload, headers=headers, timeout=60)
            response.raise_for_status()  # 4xx/5xx 时抛出异常

            data = response.json()
            # 响应格式: {"success": true, "data": [{"title":..., "description":..., "url":...}]}

            if data.get("success") and data.get("data"):
                # 将每条结果格式化为统一的结构化文本
                search_results = []
                for result in data["data"]:
                    title = result.get("title", "")
                    description = result.get("description", "")
                    url = result.get("url", "")

                    if title or description:
                        result_text = f"Title: {title}\nDescription: {description}\nURL: {url}\n"
                        search_results.append(result_text)

                # 用 --- 分隔多条结果
                return "\n---\n".join(search_results)
            else:
                print(f"DEBUG: FireCrawl API returned no results or error: {data}")
                return ""

        except requests.exceptions.RequestException as e:
            print(f"DEBUG: FireCrawl API request failed: {e}")
            return ""
        except Exception as e:
            print(f"DEBUG: Unexpected error in FireCrawl search: {e}")
            return ""

    # ======================================================================
    # Step 3: web_search —— 查询重写 + 网络搜索回退
    # ======================================================================
    # 流程：
    #   1. 从 Context 取出用户原始问题
    #   2. LLM 将口语化问题重写为搜索引擎友好的关键词查询
    #      （如「这个方法为什么效果好」→「XX 方法 原理 有效性 分析」）
    #   3. 调用 FireCrawl API 搜索
    #   4. 将本地相关文档(透传) + 网络结果打包成 QueryEvent 发出
    @step
    async def web_search(
        self, ctx: Context, ev: WebSearchEvent
    ) -> QueryEvent:
        """将用户查询重写后搜索网络，回退补充外部知识。"""
        query_str = await ctx.get("query_str")

        # Step 3a: LLM 重写查询关键词，提升搜索引擎召回质量
        prompt = DEFAULT_TRANSFORM_QUERY_TEMPLATE.format(query_str=query_str)
        try:
            result = await self.llm.acomplete(prompt)
            transformed_query_str = result.text
        except Exception as e:
            # 异步失败的 fallback
            result = self.llm.complete(prompt)
            transformed_query_str = result.text

        print(f"DEBUG: web_search - transformed query: {transformed_query_str}")

        # Step 3b: 用重写后的查询搜索
        search_text = self._firecrawl_search(transformed_query_str)

        print(f"DEBUG: web_search - search results length: {len(search_text)}")
        if search_text:
            print(f"DEBUG: web_search - search results preview: {search_text[:200]}...")

        # 透传本地相关文档 + 附上网络搜索结果
        return QueryEvent(relevant_text=ev.relevant_text, search_text=search_text)

    # ======================================================================
    # Step 4: query_result —— 上下文融合 + 最终答案生成
    # ======================================================================
    # 输入可能有三种情况：
    #   - 纯本地文档（全部相关，search_text 为空）
    #   - 纯网络结果（全部不相关，relevant_text 可能为空）
    #   - 混合来源（部分相关）
    # 不做复杂的加权融合，直接拼接后交给 LLM——其注意力机制会自动聚焦最相关部分。
    @step
    async def query_result(self, ctx: Context, ev: QueryEvent) -> StopEvent:
        """融合本地文档和网络搜索结果，生成最终答案。"""
        relevant_text = ev.relevant_text
        search_text = ev.search_text
        query_str = await ctx.get("query_str")

        print(f"DEBUG: query_result - query_str: {query_str}")
        print(f"DEBUG: query_result - relevant_text: {relevant_text}")
        print(f"DEBUG: query_result - search_text: {search_text}")

        # 极端情况：本地和网络都无结果
        if not relevant_text.strip() and not search_text.strip():
            print("DEBUG: No relevant text, returning empty response")
            return StopEvent(result="No relevant information found in the documents.")

        # 拼接上下文：本地文档 + 网络搜索结果
        context_str = relevant_text + "\n" + search_text

        # 答案生成 prompt：告知 LLM 上下文可能来自文档或网络搜索，避免对信息来源困惑
        prompt = f"""As a helpful assistant, your task is to answer the user's question based on the given context.

        A few things to keep in mind:
        - The context can either be relevant text or web search results.
        - The context can also be a mix of both.

        Your task is to look at the query and the whole context and generate what you think is the best answer to the question.

        Here is the context:
        Context:
        {context_str}

        --------------------------------

        Question:
        {query_str}

        --------------------------------

        Generate an answer to the question:
        """

        # 异步调用 LLM 生成最终答案
        result = await self.llm.acomplete(prompt)
        print(f"DEBUG: query_result - final result: {result.text}")
        # StopEvent 标志工作流结束，携带最终答案
        return StopEvent(result=result.text)
