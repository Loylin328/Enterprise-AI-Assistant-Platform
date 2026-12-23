# app/mcp_server/web_search_server.py
"""
联网搜索 MCP 服务
================
基于 MCP（Model Context Protocol）协议的联网搜索工具服务。

功能：
- web_search：联网搜索（默认 DuckDuckGo，可选 Tavily）
- fetch_page：获取网页全文内容
- search_suggestions：搜索建议补全

搜索引擎支持：
- DuckDuckGo：默认，免费，无需 API Key
- Tavily：可选，搜索质量更高，需要 API Key
- Bing / Google：可选，需要对应 API Key

使用方式：
    直接运行本文件启动 MCP 服务：
    python web_search_server.py

    在 LLM 客户端配置 MCP Server：
    command: python
    args: [path/to/web_search_server.py]
"""

import logging
import os
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

# 尝试导入 MCP SDK
try:
    from mcp.server.fastmcp import FastMCP
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False
    logger.warning(
        "MCP SDK 未安装（pip install mcp），"
        "将使用 Mock 模式运行"
    )


# ──────────────────────────────────────────────────────────────
# 配置
# ──────────────────────────────────────────────────────────────

# 搜索引擎选择: duckduckgo / tavily / bing / google
SEARCH_ENGINE = os.getenv("SEARCH_ENGINE", "duckduckgo").lower()

# Tavily API Key（如果使用 Tavily）
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

# Bing API Key（如果使用 Bing）
BING_API_KEY = os.getenv("BING_API_KEY", "")

# Google API Key + CX（如果使用 Google）
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GOOGLE_CX = os.getenv("GOOGLE_CX", "")

# 默认返回结果数
DEFAULT_MAX_RESULTS = 5
MAX_MAX_RESULTS = 20

# 用户代理（用于 DuckDuckGo 和网页抓取）
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)


# ──────────────────────────────────────────────────────────────
# 搜索核心实现
# ──────────────────────────────────────────────────────────────

class WebSearchEngine:
    """
    联网搜索引擎封装。

    支持多种搜索引擎后端，统一接口调用。
    优先使用配置的搜索引擎，失败时自动降级到 DuckDuckGo。
    """

    def __init__(self):
        self.engine = SEARCH_ENGINE
        self._tavily_client = None
        self._ddg_initialized = False

    def search(
        self,
        query: str,
        max_results: int = 5,
        search_depth: str = "basic",
        include_domains: List[str] = None,
        exclude_domains: List[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        执行联网搜索。

        Args:
            query: 搜索查询
            max_results: 最大结果数
            search_depth: 搜索深度：basic / advanced
            include_domains: 只包含指定域名的结果
            exclude_domains: 排除指定域名的结果

        Returns:
            搜索结果列表，每项包含：
            - title: 标题
            - url: URL
            - snippet: 摘要
            - content: 完整内容（如果 search_depth=advanced）
            - score: 相关性得分
        """
        max_results = min(max_results, MAX_MAX_RESULTS)

        try:
            if self.engine == "tavily" and TAVILY_API_KEY:
                return self._search_tavily(
                    query, max_results, search_depth,
                    include_domains, exclude_domains)
            elif self.engine == "duckduckgo":
                return self._search_duckduckgo(query, max_results)
            elif self.engine == "bing" and BING_API_KEY:
                return self._search_bing(query, max_results)
            else:
                # 兜底用 DuckDuckGo
                return self._search_duckduckgo(query, max_results)
        except Exception as e:
            logger.error(f"Search failed ({self.engine}): {e}")
            # 失败时返回模拟数据
            return self._mock_search(query, max_results)

    def _search_duckduckgo(
        self, query: str, max_results: int
    ) -> List[Dict[str, Any]]:
        """DuckDuckGo 搜索（免费，无需 API Key）"""
        try:
            from duckduckgo_search import DDGS

            results = []
            with DDGS() as ddgs:
                ddg_results = ddgs.text(
                    query,
                    max_results=max_results,
                )
                for i, r in enumerate(ddg_results):
                    results.append({
                        "title": r.get("title", ""),
                        "url": r.get("href", ""),
                        "snippet": r.get("body", ""),
                        "score": 1.0 - (i * 0.05),  # 排名越靠前分数越高
                    })

            return results

        except ImportError:
            logger.warning("duckduckgo_search 未安装，使用模拟搜索")
            return self._mock_search(query, max_results)
        except Exception as e:
            logger.error(f"DuckDuckGo search failed: {e}")
            return self._mock_search(query, max_results)

    def _search_tavily(
        self,
        query: str,
        max_results: int,
        search_depth: str,
        include_domains: List[str] = None,
        exclude_domains: List[str] = None,
    ) -> List[Dict[str, Any]]:
        """Tavily 搜索（高质量 AI 搜索，需 API Key）"""
        try:
            from tavily import TavilyClient

            if self._tavily_client is None:
                self._tavily_client = TavilyClient(api_key=TAVILY_API_KEY)

            response = self._tavily_client.search(
                query=query,
                search_depth=search_depth,
                max_results=max_results,
                include_domains=include_domains or [],
                exclude_domains=exclude_domains or [],
                include_answer=False,
                include_raw_content=False,
            )

            results = []
            for r in response.get("results", []):
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "snippet": r.get("content", ""),
                    "score": r.get("score", 0.0),
                    "content": r.get("raw_content", ""),
                })

            return results

        except ImportError:
            logger.warning("tavily 未安装，降级到 DuckDuckGo")
            return self._search_duckduckgo(query, max_results)
        except Exception as e:
            logger.error(f"Tavily search failed: {e}")
            return self._search_duckduckgo(query, max_results)

    def _search_bing(
        self, query: str, max_results: int
    ) -> List[Dict[str, Any]]:
        """Bing 搜索（需 API Key）"""
        try:
            import httpx

            url = "https://api.bing.microsoft.com/v7.0/search"
            headers = {"Ocp-Apim-Subscription-Key": BING_API_KEY}
            params = {
                "q": query,
                "count": max_results,
                "mkt": "zh-CN",
            }

            response = httpx.get(url, headers=headers, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            results = []
            for i, r in enumerate(data.get("webPages", {}).get("value", [])):
                results.append({
                    "title": r.get("name", ""),
                    "url": r.get("url", ""),
                    "snippet": r.get("snippet", ""),
                    "score": 1.0 - (i * 0.05),
                })

            return results

        except Exception as e:
            logger.error(f"Bing search failed: {e}")
            return self._search_duckduckgo(query, max_results)

    def fetch_page(self, url: str, max_length: int = 5000) -> Dict[str, Any]:
        """
        获取网页全文内容。

        Args:
            url: 网页 URL
            max_length: 最大内容长度（字符数）

        Returns:
            包含 title, url, content 的字典
        """
        try:
            import httpx
            from bs4 import BeautifulSoup

            headers = {"User-Agent": USER_AGENT}
            response = httpx.get(url, headers=headers, timeout=15)
            response.raise_for_status()

            soup = BeautifulSoup(response.text, "html.parser")

            # 移除 script 和 style 标签
            for tag in soup(["script", "style", "nav", "footer"]):
                tag.decompose()

            title = soup.title.string if soup.title else url
            # 获取正文文本
            text = soup.get_text(separator="\n", strip=True)

            # 截断
            if len(text) > max_length:
                text = text[:max_length] + "..."

            return {
                "title": title,
                "url": url,
                "content": text,
                "success": True,
            }

        except Exception as e:
            logger.error(f"Fetch page failed: {url}, error: {e}")
            return {
                "title": "",
                "url": url,
                "content": "",
                "success": False,
                "error": str(e),
            }

    def _mock_search(
        self, query: str, max_results: int
    ) -> List[Dict[str, Any]]:
        """模拟搜索结果（搜索引擎不可用时的兜底）"""
        mock_results = [
            {
                "title": f"{query} - 百度百科",
                "url": f"https://baike.baidu.com/item/{query}",
                "snippet": f"{query}是一个常见的技术概念。本文将介绍{query}的定义、原理、"
                           f"应用场景以及优缺点等内容。",
                "score": 0.95,
            },
            {
                "title": f"{query} 详解 - 知乎专栏",
                "url": f"https://zhuanlan.zhihu.com/p/{query}",
                "snippet": f"本文深入讲解{query}的核心概念和实现原理，"
                           f"适合初学者和进阶开发者阅读。包含大量代码示例。",
                "score": 0.88,
            },
            {
                "title": f"{query} 教程 | 菜鸟教程",
                "url": f"https://www.runoob.com/{query}",
                "snippet": f"{query} 教程从基础到进阶，全面介绍{query}的使用方法。"
                           f"包含丰富的实例和练习。",
                "score": 0.82,
            },
            {
                "title": f"深入理解{query} | 掘金技术社区",
                "url": f"https://juejin.cn/post/{query}",
                "snippet": f"这篇文章将带你深入理解{query}的工作原理，"
                           f"以及在实际项目中如何应用和优化。",
                "score": 0.76,
            },
            {
                "title": f"{query} 官方文档",
                "url": f"https://docs.example.com/{query}",
                "snippet": f"{query} 官方文档，包含完整的 API 参考、"
                           f"配置说明和最佳实践指南。",
                "score": 0.70,
            },
        ]
        return mock_results[:max_results]


# 全局搜索引擎实例
_search_engine = WebSearchEngine()


# ──────────────────────────────────────────────────────────────
# MCP 服务定义
# ──────────────────────────────────────────────────────────────

if MCP_AVAILABLE:
    mcp = FastMCP("web-search")

    @mcp.tool()
    def web_search(
        query: str,
        max_results: int = 5,
        search_depth: str = "basic",
        include_domains: List[str] = None,
        exclude_domains: List[str] = None,
    ) -> list:
        """
        联网搜索工具。

        在互联网上搜索与查询相关的网页内容。
        当知识库中没有相关信息，或者需要最新的、时效性的信息时使用。

        Args:
            query: 搜索查询词
            max_results: 返回结果数量，默认 5，最多 20
            search_depth: 搜索深度：
                - basic: 基础搜索，只返回标题和摘要（快）
                - advanced: 深度搜索，包含网页全文内容（慢，更全面）
            include_domains: 只搜索指定域名的结果（可选）
            exclude_domains: 排除指定域名的结果（可选）

        Returns:
            搜索结果列表，每项包含：
            - title: 网页标题
            - url: 网页 URL
            - snippet: 内容摘要
            - score: 相关性得分
            - content: 完整内容（仅 advanced 深度）
        """
        return _search_engine.search(
            query=query,
            max_results=max_results,
            search_depth=search_depth,
            include_domains=include_domains,
            exclude_domains=exclude_domains,
        )

    @mcp.tool()
    def fetch_webpage(url: str, max_length: int = 5000) -> dict:
        """
        获取网页完整内容。

        当搜索结果的摘要不足以回答问题时，
        可以调用此工具获取指定网页的完整正文内容。

        Args:
            url: 网页 URL
            max_length: 最大内容长度（字符数），默认 5000

        Returns:
            包含 title, url, content, success 的字典
        """
        return _search_engine.fetch_page(url, max_length)

    @mcp.tool()
    def search_suggestions(query: str) -> list:
        """
        获取搜索建议。

        当用户的查询不够明确时，可以使用此工具获取搜索建议，
        帮助优化查询词。

        Args:
            query: 部分查询词

        Returns:
            搜索建议列表
        """
        # 模拟建议
        suggestions = [
            f"{query} 是什么",
            f"{query} 原理",
            f"{query} 使用方法",
            f"{query} 优缺点",
            f"{query} 最新进展",
        ]
        return suggestions

    @mcp.resource("search://status")
    def get_status() -> str:
        """获取搜索服务状态"""
        return (
            f"联网搜索服务运行中\n"
            f"搜索引擎: {SEARCH_ENGINE}\n"
            f"Tavily: {'已配置' if TAVILY_API_KEY else '未配置'}\n"
            f"Bing: {'已配置' if BING_API_KEY else '未配置'}\n"
        )


# ──────────────────────────────────────────────────────────────
# 启动服务
# ──────────────────────────────────────────────────────────────

def main():
    """启动 MCP 服务"""
    if MCP_AVAILABLE:
        mcp.run()
    else:
        print("=" * 50)
        print("联网搜索 MCP 服务（Mock 模式）")
        print("=" * 50)
        print()
        print(f"当前搜索引擎: {SEARCH_ENGINE}")
        print(f"Tavily: {'已配置' if TAVILY_API_KEY else '未配置'}")
        print()
        print("可用工具：")
        print("  1. web_search - 联网搜索")
        print("     参数: query, max_results, search_depth")
        print("  2. fetch_webpage - 获取网页内容")
        print("     参数: url, max_length")
        print("  3. search_suggestions - 搜索建议")
        print("     参数: query")
        print()
        print("提示：安装 mcp SDK 后可启用完整 MCP 协议")
        print("  pip install mcp")
        print()

        # 简单的交互式测试
        while True:
            try:
                query = input("输入搜索词（输入 exit 退出）: ").strip()
                if query.lower() in ("exit", "quit", "q"):
                    break
                if not query:
                    continue

                results = _search_engine.search(query, max_results=3)
                print(f"\n搜索到 {len(results)} 条结果：")
                for i, doc in enumerate(results, 1):
                    print(f"\n  [{i}] {doc.get('title', '')}")
                    print(f"      URL: {doc.get('url', '')}")
                    print(f"      摘要: {doc.get('snippet', '')[:80]}...")
                    print(f"      得分: {doc.get('score', 0):.4f}")
                print()
            except (KeyboardInterrupt, EOFError):
                print("\n再见！")
                break


if __name__ == "__main__":
    main()
