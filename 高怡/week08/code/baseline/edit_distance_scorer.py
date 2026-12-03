"""
编辑距离评分器 - 基于 Levenshtein 编辑距离计算文本相似度
支持字符级和词级两种粒度
"""

import json
import jieba
from typing import List


def levenshtein_distance(s1: str, s2: str) -> int:
    """
    计算两个字符串的 Levenshtein 编辑距离
    
    Args:
        s1: 字符串1
        s2: 字符串2
        
    Returns:
        编辑距离（越小越相似）
    """
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    
    if len(s2) == 0:
        return len(s1)
    
    # 使用动态规划
    previous_row = range(len(s2) + 1)
    
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        
        for j, c2 in enumerate(s2):
            # 计算三种操作的代价
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            
            current_row.append(min(insertions, deletions, substitutions))
        
        previous_row = current_row
    
    return previous_row[-1]


def levenshtein_distance_words(words1: List[str], words2: List[str]) -> int:
    """
    计算两个词列表的 Levenshtein 编辑距离（词级别）
    
    Args:
        words1: 词列表1
        words2: 词列表2
        
    Returns:
        词级编辑距离
    """
    if len(words1) < len(words2):
        return levenshtein_distance_words(words2, words1)
    
    if len(words2) == 0:
        return len(words1)
    
    previous_row = list(range(len(words2) + 1))
    
    for i, w1 in enumerate(words1):
        current_row = [i + 1]
        
        for j, w2 in enumerate(words2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (w1 != w2)
            
            current_row.append(min(insertions, deletions, substitutions))
        
        previous_row = current_row
    
    return previous_row[-1]


class EditDistanceScorer:
    """基于编辑距离的文本匹配评分器"""

    def __init__(self, mode: str = 'hybrid'):
        """
        初始化编辑距离评分器
        
        Args:
            mode: 评分模式
                - 'char': 纯字符级编辑距离
                - 'word': 纯词级编辑距离  
                - 'hybrid': 混合模式（推荐，兼顾字符和词）
        """
        self.mode = mode

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """中文分词"""
        return [w.strip() for w in jieba.lcut(text) if w.strip()]

    def char_similarity(self, s1: str, s2: str) -> float:
        """
        计算字符级相似度（基于编辑距离）
        
        归一化公式: sim = 1 - dist / max(len1, len2)
        """
        dist = levenshtein_distance(s1, s2)
        max_len = max(len(s1), len(s2))
        if max_len == 0:
            return 1.0
        return 1.0 - dist / max_len

    def word_similarity(self, text1: str, text2: str) -> float:
        """
        计算词级相似度（基于词级编辑距离）
        """
        words1 = self._tokenize(text1)
        words2 = self._tokenize(text2)
        
        dist = levenshtein_distance_words(words1, words2)
        max_len = max(len(words1), len(words2))
        if max_len == 0:
            return 1.0
        return 1.0 - dist / max_len

    def ngram_overlap(self, text1: str, text2: str, n: int = 2) -> float:
        """
        计算 n-gram 重叠度（Dice 系数）
        
        用于捕捉局部短语匹配
        """
        def get_ngrams(s: str, n: int) -> set:
            return set(s[i:i+n] for i in range(len(s) - n + 1))
        
        ngrams1 = get_ngrams(text1, n)
        ngrams2 = get_ngrams(text2, n)
        
        if not ngrams1 or not ngrams2:
            return 0.0
        
        intersection = ngrams1 & ngrams2
        dice = 2.0 * len(intersection) / (len(ngrams1) + len(ngrams2))
        return dice

    def score(self, query: str, fund_text: str) -> float:
        """
        计算 query 与 fund_text 的匹配分数
        
        Args:
            query: 用户查询（通常较短）
            fund_text: 基金文本描述（通常较长）
            
        Returns:
            匹配分数，范围 [0, 1]，越高越匹配
        """
        if self.mode == 'char':
            # 字符级相似度
            return self.char_similarity(query, fund_text)
        
        elif self.mode == 'word':
            # 词级相似度
            return self.word_similarity(query, fund_text)
        
        else:  # hybrid 模式
            # 对于长短文本匹配，使用更合理的策略：
            # 1. 提取 fund_text 中重要的字段（基金类型、投资目标等）
            # 2. 分别与 query 计算相似度
            # 3. 取最大值或加权平均
            
            # 基础分数
            char_sim = self.char_similarity(query, fund_text)
            word_sim = self.word_similarity(query, fund_text)
            
            # n-gram 重叠（2-gram 和 3-gram）
            bigram_sim = self.ngram_overlap(query, fund_text, n=2)
            trigram_sim = self.ngram_overlap(query, fund_text, n=3)
            
            # 加权融合
            # 词级相似度和 n-gram 更能捕捉语义匹配
            final_score = (
                0.15 * char_sim +
                0.25 * word_sim +
                0.35 * bigram_sim +
                0.25 * trigram_sim
            )
            
            return final_score

    def score_with_fields(self, query: str, fund_fields: dict) -> float:
        """
        针对结构化基金字段计算分数
        
        Args:
            query: 用户查询
            fund_fields: 基金字段字典，如 {'基金类型': '混合型', '投资目标': '...'}
            
        Returns:
            最高匹配分数
        """
        best_score = 0.0
        
        for field_name, field_value in fund_fields.items():
            if field_value and isinstance(field_value, str):
                score = self.score(query, field_value)
                best_score = max(best_score, score)
        
        return best_score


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
    # 测试编辑距离评分器
    scorer = EditDistanceScorer(mode='hybrid')
    
    query = "有没有长期纯债基金，不投股票和可转债"
    fund_text_match = "基金全称：天弘兴享一年定开；基金类型：债券型-长期纯债；投资目标：本基金在控制信用风险、谨慎投资的前提下，力争在获取持有期收益的同时，实现基金资产的长期稳定增值"
    fund_text_nomatch = "基金全称：东海祥苏短债债券型证券投资基金；基金类型：债券型-短期纯债；投资目标：本基金力争在保持投资组合较高流动性的前提下，获取超越业绩比较基准的投资回报"
    
    print(f"Query: {query}")
    print()
    
    for label, text in [("匹配", fund_text_match), ("不匹配", fund_text_nomatch)]:
        score = scorer.score(query, text)
        char_sim = scorer.char_similarity(query, text)
        word_sim = scorer.word_similarity(query, text)
        bigram = scorer.ngram_overlap(query, text, 2)
        
        print(f"[{label}] Fund: {text[:30]}...")
        print(f"  Hybrid Score: {score:.4f}")
        print(f"  Char Sim:     {char_sim:.4f}")
        print(f"  Word Sim:     {word_sim:.4f}")
        print(f"  Bigram Overlap: {bigram:.4f}")
        print()
