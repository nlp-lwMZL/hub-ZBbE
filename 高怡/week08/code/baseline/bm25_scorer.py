"""
BM25 评分器 - 基于 BM25 算法计算 query 与 fund_text 的匹配分数
"""

import json
import jieba
from rank_bm25 import BM25Okapi
from typing import List, Tuple


def tokenize(text: str) -> List[str]:
    """使用 jieba 进行中文分词"""
    words = jieba.lcut(text)
    # 过滤空白字符
    return [w.strip() for w in words if w.strip()]


class BM25Scorer:
    """基于 BM25 的文本匹配评分器"""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        """
        初始化 BM25Scorer
        
        Args:
            k1: BM25 参数，控制词频饱和，默认 1.5
            b: BM25 参数，控制文档长度归一化，默认 0.75
        """
        self.k1 = k1
        self.b = b
        self.bm25 = None
        self.corpus_tokens = None

    def build_index(self, fund_texts: List[str]):
        """
        构建 BM25 索引
        
        Args:
            fund_texts: 基金文本列表
        """
        self.corpus_tokens = [tokenize(text) for text in fund_texts]
        self.bm25 = BM25Okapi(self.corpus_tokens, k1=self.k1, b=self.b)

    def score(self, query: str, fund_text: str) -> float:
        """
        计算单个 query 与单个 fund_text 的 BM25 分数
        
        Args:
            query: 用户查询文本
            fund_text: 基金文本描述
            
        Returns:
            BM25 匹配分数（越高越匹配）
        """
        query_tokens = tokenize(query)
        doc_tokens = tokenize(fund_text)
        
        # 使用临时 BM25 计算单条分数
        temp_bm25 = BM25Okapi([doc_tokens], k1=self.k1, b=self.b)
        scores = temp_bm25.get_scores(query_tokens)
        
        return scores[0] if scores else 0.0

    def score_batch(self, query: str, fund_texts: List[str]) -> List[float]:
        """
        计算 query 与多个 fund_text 的 BM25 分数
        
        Args:
            query: 用户查询文本
            fund_texts: 基金文本列表
            
        Returns:
            BM25 分数列表
        """
        if self.bm25 is None:
            self.build_index(fund_texts)
        
        query_tokens = tokenize(query)
        return self.bm25.get_scores(query_tokens)

    def normalize_score(self, score: float, query: str, fund_text: str) -> float:
        """
        将 BM25 分数归一化到 [0, 1] 区间
        
        使用简单的余弦相似度归一化方式
        """
        # 词集合
        query_tokens = set(tokenize(query))
        doc_tokens = set(tokenize(fund_text))
        
        # 交集大小
        intersection = query_tokens & doc_tokens
        
        # Jaccard 相似度作为辅助归一化
        union = query_tokens | doc_tokens
        jaccard = len(intersection) / len(union) if union else 0.0
        
        # 结合 BM25 和 Jaccard
        # BM25 原始分数可能很大，用 sigmoid 压缩
        import math
        normalized = 1.0 / (1.0 + math.exp(-score / 10.0))  # 温度参数 10
        final_score = 0.7 * normalized + 0.3 * jaccard
        
        return final_score


def load_dataset(path: str) -> List[dict]:
    """加载数据集"""
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


if __name__ == "__main__":
    # 测试 BM25 评分器
    scorer = BM25Scorer()
    
    query = "有没有长期纯债基金，不投股票和可转债"
    fund_text = "基金全称：天弘兴享一年定开；基金类型：债券型-长期纯债；投资目标：本基金在控制信用风险、谨慎投资的前提下，力争在获取持有期收益的同时，实现基金资产的长期稳定增值"
    
    score = scorer.score(query, fund_text)
    normalized = scorer.normalize_score(score, query, fund_text)
    
    print(f"Query: {query}")
    print(f"Fund:  {fund_text[:50]}...")
    print(f"BM25 Score: {score:.4f}")
    print(f"Normalized Score: {normalized:.4f}")
