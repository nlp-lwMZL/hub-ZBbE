'''
根据城市和天气，推荐旅游景点工具
'''

import os
from unittest import result

from urllib3 import response
from tavily import TavilyClient
from dotenv import load_dotenv

load_dotenv()
def get_attraction(city: str, weather: str) -> str:
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        return "错误：未配置TAVILY_API_KEY。"
    client =  TavilyClient(api_key=api_key)
    # 构造一个查询promote
    query_promote = f"'{city}' 在'{weather}'天气下最值得去的旅游景点推荐及理由，请用中文回答"
    try:
        response = client.search(query=query_promote, search_depth="basic", include_answer=True, language="zh")
        if response.get("answer"):
            return response["answer"]
        
        # 如果没有综合性回答，则格式化原始结果
        formatted_results = []
        for result in response.get("results", []):
            formatted_results.append(f"- {result['title']}: {result['content']}")
        
        if not formatted_results:
             return "抱歉，没有找到相关的旅游景点推荐。"

        return "根据搜索，为您找到以下信息：\n" + "\n".join(formatted_results)
    except Exception as e:
        return f"错误：执行serpapi搜索时出现问题 - {e}"

if __name__ == "__main__":
    result = get_attraction("成都", "晴朗")
    print(f"{result}")