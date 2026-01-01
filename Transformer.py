from sacrebleu.metrics import BLEU
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from tqdm import tqdm
import argparse, time
import numpy as np

from torch import Tensor


# 功能：从文件加载中英平行语料，返回按split划分的句子字典
def load_data(num_train):
    """
    加载中英平行语料库
    输入: num_train - 训练集大小，-1表示使用全部数据
    输出: zh_sents, en_sents - 两个字典，key为'train'/'val'/'test'，value为句子列表(list of list of str)
    """
    zh_sents = {}
    en_sents = {}
    for split in ['train', 'val', 'test']:
        zh_sents[split] = []
        en_sents[split] = []
        with open(f"data/zh_en_{split}.txt", encoding='utf-8') as f:
            for line in f.readlines():
                zh, en = line.strip().split("\t")
                zh = zh.split()
                en = en.split()
                zh_sents[split].append(zh)
                en_sents[split].append(en)
    num_train = len(zh_sents['train']) if num_train==-1 else num_train
    zh_sents['train'] = zh_sents['train'][:num_train]
    en_sents['train'] = en_sents['train'][:num_train]
    print("训练集 验证集 测试集大小分别为", len(zh_sents['train']), len(zh_sents['val']), len(zh_sents['test']))
    return zh_sents, en_sents


# 构建词表类，管理词-索引映射与编解码
class Vocab():
    def __init__(self):
        self.word2idx = {}
        self.word2cnt = {}
        self.idx2word = []
        self.add_word("[BOS]")
        self.add_word("[EOS]")
        self.add_word("[UNK]")
        self.add_word("[PAD]")

    def add_word(self, word):
        """
        将单词加入词表并计数
        输入: word (str) - 单词
        输出: 无，更新self.word2idx、self.word2cnt、self.idx2word
        """
        if word not in self.word2idx:
            self.word2cnt[word] = 0
            self.word2idx[word] = len(self.idx2word)
            self.idx2word.append(word)
        self.word2cnt[word] += 1

    def add_sent(self, sent):
        """
        将句子中的所有单词加入词表
        输入: sent (list of str) - 分词后的句子
        输出: 无，逐词调用add_word()
        """
        for word in sent:
            self.add_word(word)

    def index(self, word):
        """
        查询单词的索引，若不存在返回[UNK]的索引
        输入: word (str) - 单词
        输出: int - 单词索引，若不存在返回[UNK]索引
        """
        return self.word2idx.get(word, self.word2idx["[UNK]"])

    def encode(self, sent, max_len):
        """
        将句子编码为整数序列：[BOS] + 词索引(截断至max_len) + [EOS]
        输入: sent (list of str) - 分词句子，max_len (int) - 最大长度（不含BOS/EOS）
        输出: list of int - 编码后的索引序列，长度为min(max_len, |sent|) + 2
        """
        encoded = [self.word2idx["[BOS]"]] + [self.index(word) for word in sent][:max_len] + [self.word2idx["[EOS]"]]
        return encoded

    def decode(self, encoded, strip_bos_eos_pad=False):
        """
        将整数序列解码为单词序列
        输入: encoded (list of int) - 索引序列，strip_bos_eos_pad (bool) - 是否移除特殊符号
        输出: list of str - 解码后的单词序列
        """
        return [self.idx2word[_] for _ in encoded if not strip_bos_eos_pad or self.idx2word[_] not in ["[BOS]", "[EOS]", "[PAD]"]]

    def __len__(self):
        """
        返回词表大小
        输出: int - 词表中的总单词数
        """
        return len(self.idx2word)


# 定义Transformer组件
class PositionalEncoding(nn.Module):
    """
    位置编码：为输入序列添加位置信息
    输入形状：(N, L, d_model)
    输出形状：(N, L, d_model)
    """
    def __init__(self, d_model, max_len=5000):
        """
        初始化位置编码
        输入: d_model (int) - embedding维度，max_len (int) - 最大序列长度
        """
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)  # (max_len, 1)
        div = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)    # 偶数位置用sin
        pe[:, 1::2] = torch.cos(pos * div)    # 奇数位置用cos
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        """
        添加位置编码到输入
        输入: x (Tensor) - 形状为(N, L, d_model)
        输出: (Tensor) - 形状为(N, L, d_model)
        """
        return x + self.pe[:, :x.size(1)]

def attention(Q, K, V, mask=None):
    """
    缩放点积注意力计算
    输入:
      Q (Tensor) - 查询，形状为(N, n_head, L, d_k)
      K (Tensor) - 键，形状为(N, n_head, L, d_k)
      V (Tensor) - 值，形状为(N, n_head, L, d_k)
      mask (Tensor) - 掩码，形状为(N, 1, L, L)，可选
    输出: (Tensor) - 注意力加权和，形状为(N, n_head, L, d_k)
    """
    d_k = Q.size(-1)
    # 计算注意力分数：(N, n_head, L, L)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)

    # 应用掩码（用于防止看到未来的词或填充词）
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)

    # 归一化并应用到值
    attn = torch.softmax(scores, dim=-1)  # (N, n_head, L, L)
    return attn @ V  # (N, n_head, L, d_k)

class MultiHeadAttention(nn.Module):
    """
    多头注意力机制
    输入形状：Q, K, V均为(N, L, d_model)
    输出形状：(N, L, d_model)
    """
    def __init__(self, d_model, n_head):
        """
        初始化多头注意力
        输入: d_model (int) - embedding维度，n_head (int) - 注意力头数
        """
        super().__init__()
        assert d_model % n_head == 0, "d_model必须能被n_head整除"
        self.n_head = n_head
        self.d_k = d_model // n_head

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, Q, K, V, mask=None):
        """
        多头注意力前向计算
        输入:
          Q (Tensor) - 查询，形状为(N, L_q, d_model)
          K (Tensor) - 键，形状为(N, L_kv, d_model)
          V (Tensor) - 值，形状为(N, L_kv, d_model)
          mask (Tensor) - 可选掩码
        输出: (Tensor) - 形状为(N, L_q, d_model)
        处理流程：
          1. 线性变换Q、K、V：(N, L, d_model) -> (N, L, n_head, d_k)
          2. 转置为(N, n_head, L, d_k)用于并行计算
          3. 调用attention计算各头的注意力
          4. 拼接各头的结果并通过输出线性层
        注意：交叉注意力时Q长度(L_q)可能与K/V长度(L_kv)不同
        """
        B, L_q, _ = Q.size()
        _, L_kv, _ = K.size()

        # 线性变换：(N, L, d_model) -> (N, L, n_head, d_k)
        Q = self.W_q(Q).view(B, L_q, self.n_head, self.d_k).transpose(1, 2)  # (N, n_head, L_q, d_k)
        K = self.W_k(K).view(B, L_kv, self.n_head, self.d_k).transpose(1, 2)  # (N, n_head, L_kv, d_k)
        V = self.W_v(V).view(B, L_kv, self.n_head, self.d_k).transpose(1, 2)  # (N, n_head, L_kv, d_k)

        # 计算多头注意力：(N, n_head, L_q, d_k)
        out = attention(Q, K, V, mask)  # (N, n_head, L_q, d_k)

        # 拼接多头结果：(N, n_head, L_q, d_k) -> (N, L_q, n_head, d_k) -> (N, L_q, d_model)
        out = out.transpose(1, 2).contiguous().view(B, L_q, -1)

        # 输出线性变换：(N, L_q, d_model)
        return self.W_o(out)

class EncoderLayer(nn.Module):
    """
    Transformer编码器单层：多头自注意力 + 前馈网络，各含残差连接和层归一化
    输入形状：(N, L, d_model)
    输出形状：(N, L, d_model)
    """
    def __init__(self, d_model, n_head, d_ff):
        """
        初始化编码器层
        输入: d_model (int) - embedding维度
               n_head (int) - 注意力头数
               d_ff (int) - 前馈网络隐层维度
        """
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_head)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        """
        编码器层前向计算：自注意力 + 前馈
        输入:
          x (Tensor) - 输入序列，形状为(N, L, d_model)
          mask (Tensor) - 可选掩码，用于屏蔽填充位置
        输出: (Tensor) - 形状为(N, L, d_model)
        """
        # 自注意力 + 残差 + 层归一化
        x = self.norm1(x + self.attn(x, x, x, mask))  # (N, L, d_model)
        # 前馈网络 + 残差 + 层归一化
        x = self.norm2(x + self.ff(x))  # (N, L, d_model)
        return x

class DecoderLayer(nn.Module):
    """
    Transformer解码器单层：自注意力 + 交叉注意力 + 前馈网络
    输入形状：x (N, L_tgt, d_model)，enc_out (N, L_src, d_model)
    输出形状：(N, L_tgt, d_model)
    """
    def __init__(self, d_model, n_head, d_ff):
        """
        初始化解码器层
        输入: d_model (int) - embedding维度
               n_head (int) - 注意力头数
               d_ff (int) - 前馈网络隐层维度
        """
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_head)    # 目标序列自注意力
        self.cross_attn = MultiHeadAttention(d_model, n_head)   # 源到目标的交叉注意力
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, x, enc_out, tgt_mask, src_mask):
        """
        解码器层前向计算
        输入:
          x (Tensor) - 目标序列，形状为(N, L_tgt, d_model)
          enc_out (Tensor) - 编码器输出，形状为(N, L_src, d_model)
          tgt_mask (Tensor) - 目标掩码（因果掩码，防止看到未来词），形状为(N, 1, L_tgt, L_tgt)
          src_mask (Tensor) - 源掩码（屏蔽填充词），形状为(N, 1, 1, L_src)
        输出: (Tensor) - 形状为(N, L_tgt, d_model)
        """
        # 自注意力（查询和键值都来自目标序列） + 残差 + 层归一化
        x = self.norm1(x + self.self_attn(x, x, x, tgt_mask))  # (N, L_tgt, d_model)

        # 交叉注意力（查询来自目标，键值来自编码器） + 残差 + 层归一化
        x = self.norm2(x + self.cross_attn(x, enc_out, enc_out, src_mask))  # (N, L_tgt, d_model)

        # 前馈网络 + 残差 + 层归一化
        x = self.norm3(x + self.ff(x))  # (N, L_tgt, d_model)
        return x

class TransformerEncoder(nn.Module):
    """
    Transformer编码器：embedding + 位置编码 + N层编码器层
    输入形状：(N, L_src)
    输出形状：(N, L_src, d_model)
    """
    def __init__(self, vocab_size, d_model, n_head, d_ff, n_layer):
        """
        初始化Transformer编码器
        输入: vocab_size (int) - 源语言词表大小
               d_model (int) - embedding维度
               n_head (int) - 注意力头数
               d_ff (int) - 前馈网络隐层维度
               n_layer (int) - 编码器层数
        """
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pe = PositionalEncoding(d_model)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_head, d_ff) for _ in range(n_layer)
        ])

    def forward(self, src, src_mask=None):
        """
        编码器前向计算
        输入:
          src (Tensor) - 源序列词索引，形状为(N, L_src)
          src_mask (Tensor) - 可选掩码，形状为(N, 1, 1, L_src)，用于屏蔽[PAD]
        输出: (Tensor) - 编码器输出，形状为(N, L_src, d_model)
        处理流程：
          1. embedding + 位置编码：(N, L_src) -> (N, L_src, d_model)
          2. 通过n_layer个编码器层
        """
        x = self.pe(self.embed(src))  # (N, L_src, d_model)
        for layer in self.layers:
            x = layer(x, src_mask)
        return x

class TransformerDecoder(nn.Module):
    """
    Transformer解码器：embedding + 位置编码 + N层解码器层 + 输出层
    输入形状：tgt (N, L_tgt)，enc_out (N, L_src, d_model)
    输出形状：(N, L_tgt, V_tgt)
    """
    def __init__(self, vocab_size, d_model, n_head, d_ff, n_layer):
        """
        初始化Transformer解码器
        输入: vocab_size (int) - 目标语言词表大小V_tgt
               d_model (int) - embedding维度
               n_head (int) - 注意力头数
               d_ff (int) - 前馈网络隐层维度
               n_layer (int) - 解码器层数
        """
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pe = PositionalEncoding(d_model)
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, n_head, d_ff) for _ in range(n_layer)
        ])
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, tgt, enc_out, tgt_mask=None, src_mask=None):
        """
        解码器前向计算
        输入:
          tgt (Tensor) - 目标序列词索引，形状为(N, L_tgt)
          enc_out (Tensor) - 编码器输出，形状为(N, L_src, d_model)
          tgt_mask (Tensor) - 可选目标掩码（因果+填充），形状为(N, 1, L_tgt, L_tgt)
          src_mask (Tensor) - 可选源掩码（屏蔽填充），形状为(N, 1, 1, L_src)
        输出: (Tensor) - log概率分布，形状为(N, L_tgt, V_tgt)
        处理流程：
          1. embedding + 位置编码：(N, L_tgt) -> (N, L_tgt, d_model)
          2. 通过n_layer个解码器层
          3. 输出线性层投影到词表大小
        """
        x = self.pe(self.embed(tgt))  # (N, L_tgt, d_model)
        for layer in self.layers:
            x = layer(x, enc_out, tgt_mask, src_mask)
        return self.fc(x)  # (N, L_tgt, V_tgt)

# Seq2Seq模型：编码器-解码器框架
class Seq2Seq(nn.Module):
    """
    Transformer Seq2Seq模型：完整的编码器-解码器框架
    支持训练（使用teacher forcing）和推理（贪心解码）
    """
    def __init__(self, src_vocab, tgt_vocab, d_model=256, n_head=4, d_ff=512, n_layer=2, max_len=10):
        """
        初始化Seq2Seq模型
        输入: src_vocab (Vocab) - 源语言词表对象
               tgt_vocab (Vocab) - 目标语言词表对象
               d_model (int) - embedding维度，默认256
               n_head (int) - 注意力头数，默认4
               d_ff (int) - 前馈网络隐层维度，默认512
               n_layer (int) - 编码器/解码器层数，默认2
               max_len (int) - 推理时最大生成长度，默认10
        """
        super().__init__()
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.d_model = d_model
        self.max_len = max_len

        self.encoder = TransformerEncoder(
            len(src_vocab), d_model, n_head, d_ff, n_layer
        )
        self.decoder = TransformerDecoder(
            len(tgt_vocab), d_model, n_head, d_ff, n_layer
        )

    def create_src_mask(self, src):
        """
        创建源序列掩码：屏蔽[PAD]令牌
        输入: src (Tensor) - 源序列，形状为(N, L_src)
        输出: (Tensor) - 掩码，形状为(N, 1, 1, L_src)
              值为1的位置有效，值为0的位置被屏蔽
        """
        pad_id = self.src_vocab.word2idx["[PAD]"]
        # src != pad_id：(N, L_src)，True为有效，False为填充
        src_mask = (src != pad_id).unsqueeze(1).unsqueeze(1)  # (N, 1, 1, L_src)
        return src_mask.float()

    def create_tgt_mask(self, tgt):
        """
        创建目标序列掩码：因果掩码（防止看到未来词）+ 屏蔽[PAD]
        输入: tgt (Tensor) - 目标序列，形状为(N, L_tgt)
        输出: (Tensor) - 因果掩码，形状为(N, 1, L_tgt, L_tgt)
              值为1的位置可见，值为0的位置被屏蔽
        处理流程：
          1. 创建因果掩码（下三角矩阵）：保证当前位置只能看到当前及之前的位置
          2. 创建填充掩码：屏蔽[PAD]令牌
          3. 将两个掩码合并，确保所有张量都在正确的设备上
        """
        N, L = tgt.size()
        pad_id = self.tgt_vocab.word2idx["[PAD]"]
        device = tgt.device  # 获取目标张量所在的设备

        # 因果掩码：下三角矩阵，保证当前位置只能看到当前及之前的位置
        # 创建后立即移动到正确的设备
        causal_mask = torch.tril(torch.ones(L, L, device=device)).unsqueeze(0).unsqueeze(0)  # (1, 1, L, L)

        # 填充掩码：屏蔽[PAD]令牌
        pad_mask = (tgt != pad_id).unsqueeze(1).unsqueeze(2)  # (N, 1, 1, L_tgt)

        # 合并两个掩码
        tgt_mask = causal_mask * pad_mask.float()  # (N, 1, L_tgt, L_tgt)
        return tgt_mask.to(tgt.device)

    def forward(self, src, tgt):
        """
        训练阶段前向计算：编码器 + 解码器（teacher forcing）
        输入:
          src (Tensor) - 源序列，形状为(N, L_src)
          tgt (Tensor) - 目标序列，形状为(N, L_tgt)
        输出: (Tensor) - 预测log概率，形状为(N, L_tgt, V_tgt)
        """
        # 创建掩码
        src_mask = self.create_src_mask(src)  # (N, 1, 1, L_src)
        tgt_mask = self.create_tgt_mask(tgt)  # (N, 1, L_tgt, L_tgt)

        # 编码
        enc_out = self.encoder(src, src_mask)  # (N, L_src, d_model)

        # 解码（teacher forcing：使用真实目标）
        output = self.decoder(tgt, enc_out, tgt_mask, src_mask)  # (N, L_tgt, V_tgt)

        return output

    def predict(self, src):
        """
        推理阶段前向计算：编码器 + 贪心解码
        输入: src (Tensor) - 源序列，形状为(N, L_src)
        输出: (Tensor) - 预测词索引序列，形状为(N, length)，length <= max_len + 2
        解码流程：
          1. 编码源序列
          2. 初始化目标为[BOS]
          3. 逐步生成词：每步输出最大概率的词
          4. 遇到[EOS]或达到max_len时停止
        """
        device = src.device
        N = src.size(0)

        # 编码
        src_mask = self.create_src_mask(src)  # (N, 1, 1, L_src)
        enc_out = self.encoder(src, src_mask)  # (N, L_src, d_model)

        # 初始化解码输入为[BOS]
        tgt = torch.ones(N, 1, dtype=torch.long, device=device) * self.tgt_vocab.word2idx["[BOS]"]  # (N, 1)

        # 逐步生成
        for _ in range(self.max_len):
            # 创建目标掩码
            tgt_mask = self.create_tgt_mask(tgt)  # (N, 1, L_tgt, L_tgt)

            # 解码：获取最后一个位置的预测
            output = self.decoder(tgt, enc_out, tgt_mask, src_mask)  # (N, L_tgt, V_tgt)

            # 取最后一步、贪心选择最大概率的词
            next_token = output[:, -1, :].argmax(dim=-1, keepdim=True)  # (N, 1)

            # 追加到目标序列
            tgt = torch.cat([tgt, next_token], dim=1)  # (N, L_tgt+1)

            # 检查是否生成[EOS]（只需检查第一个样本）
            if next_token[0].item() == self.tgt_vocab.word2idx["[EOS]"]:
                break

        return tgt  # (N, length)


# 构建数据加载器
def collate(data_list):
    """
    Dataloader的collate函数：将样本列表转为batch张量
    输入: data_list - 样本列表，每个样本为(src_ids, tgt_ids)
                src_ids, tgt_ids均为list of int，长度相同（均为max_len+2）
    输出:
      src (Tensor) - 源序列batch，形状为(batch_size, seq_len)
      tgt (Tensor) - 目标序列batch，形状为(batch_size, seq_len)
    """
    src = torch.stack([torch.LongTensor(_[0]) for _ in data_list])
    tgt = torch.stack([torch.LongTensor(_[1]) for _ in data_list])
    return src, tgt

def padding(inp_ids, max_len, pad_id):
    """
    将编码序列padding到固定长度
    输入: inp_ids (list of int) - 编码后的索引序列
          max_len (int) - 目标长度（词+BOS+EOS）
          pad_id (int) - [PAD]的索引
    输出: ids_ (ndarray) - padding后的索引数组，形状为(max_len,)
    处理流程：
      1. max_len += 2（加上BOS和EOS）
      2. 初始化全PAD数组
      3. 将有效序列放在前面，后续用PAD填充
    """
    max_len += 2    # include [BOS] and [EOS]
    ids_ = np.ones(max_len, dtype=np.int32) * pad_id
    max_len = min(len(inp_ids), max_len)
    ids_[:max_len] = inp_ids
    return ids_

def create_dataloader(zh_sents, en_sents, max_len, batch_size, pad_id):
    """
    为三个split（train/val/test）创建DataLoader
    输入:
      zh_sents (dict) - 中文句子字典，key为split名，value为list of tokenized sent
      en_sents (dict) - 英文句子字典，同上
      max_len (int) - 句子最大长度（不含BOS/EOS）
      batch_size (int) - 批大小
      pad_id (int) - [PAD]的词表索引
    输出:
      trainloader, validloader, testloader - 三个DataLoader对象
      每个DataLoader返回的batch为(src, tgt)，形状均为(batch_size, max_len+2)
    """
    dataloaders = {}
    for split in ['train', 'val', 'test']:
        shuffle = True if split=='train' else False
        # 对每个句子对进行编码和padding
        datas = [(padding(zh_vocab.encode(zh, max_len), max_len, pad_id),
                  padding(en_vocab.encode(en, max_len), max_len, pad_id))
                 for zh, en in zip(zh_sents[split], en_sents[split])]
        dataloaders[split] = torch.utils.data.DataLoader(
            datas, batch_size=batch_size, shuffle=shuffle, collate_fn=collate
        )
    return dataloaders['train'], dataloaders['val'], dataloaders['test']

# 训练与测试函数
def train_loop(model, optimizer, criterion, loader, device):
    """
    训练一个epoch
    输入:
      model (Seq2Seq) - 模型
      optimizer - 优化器
      criterion - 损失函数(CrossEntropyLoss)
      loader - 训练数据加载器
      device - 计算设备
    输出:
      epoch_loss (float) - 该epoch的平均损失
    处理流程：
      对每个batch(src, tgt) (N, Ls) (N, Lt)：
        1. 前向：outputs = model(src, tgt)  # (N, Lt, V_tgt)
        2. 移除首个BOS和末位：outputs[:, :-1, :] (N, Lt-1, V_tgt), tgt[:, 1:] (N, Lt-1)
        3. reshape为(N*(Lt-1), V_tgt)和(N*(Lt-1),)用于CrossEntropyLoss
        4. 计算损失、反向、梯度裁剪(norm=1)、优化步
    """
    model.train()
    epoch_loss = 0.0
    for src, tgt in tqdm(loader):
        src = src.to(device)
        tgt = tgt.to(device)
        outputs = model(src, tgt)  # (N, Lt, V_tgt)

        # 损失计算：
        # outputs[:, :-1, :] 移除最后一步预测(该步预测下一个词但我们无目标)  (N, Lt-1, V_tgt)
        # tgt[:, 1:] 移除首个[BOS]  (N, Lt-1)
        # reshape用于CrossEntropyLoss：(N*(Lt-1), V_tgt)和(N*(Lt-1),)
        loss = criterion(
            outputs[:,:-1,:].reshape(-1, outputs.shape[-1]),
            tgt[:,1:].reshape(-1)
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)  # 梯度裁剪至norm=1
        optimizer.step()
        epoch_loss += loss.item()

    epoch_loss /= len(loader)
    return epoch_loss

def test_loop(model, loader, tgt_vocab, device):
    """
    在数据集上评估，计算BLEU分数
    输入:
      model (Seq2Seq) - 模型
      loader - 验证/测试数据加载器
      tgt_vocab (Vocab) - 目标语言词表
      device - 计算设备
    输出:
      hypotheses (list of str) - 模型预测的句子（空格分隔的词）
      references (list of str) - 参考答案（真实目标）
      score (float) - BLEU分数
    处理流程：
      对每个batch(src, tgt)：
        对batch中的每个样本i：
          1. _src = src[i].unsqueeze(0)  # (1, Ls) 单样本
          2. outputs = model.predict(_src)  # (1, length)
          3. 解码成文本：使用tgt_vocab.decode()去除特殊符号
          4. 添加到hypotheses和references
      计算corpus-level BLEU分数
    """
    model.eval()
    bleu = BLEU(force=True)
    hypotheses, references = [], []

    for src, tgt in tqdm(loader):
        B = len(src)
        for _ in range(B):
            _src = src[_].unsqueeze(0).to(device)  # (1, Ls) 单样本
            with torch.no_grad():
                outputs = model.predict(_src)  # (1, length) 预测序列

            # 解码：将索引序列转为文本，去掉特殊符号
            ref = " ".join(tgt_vocab.decode(tgt[_].tolist(), strip_bos_eos_pad=True))
            hypo = " ".join(tgt_vocab.decode(outputs[0].cpu().tolist(), strip_bos_eos_pad=True))
            references.append(ref)    # 标准答案
            hypotheses.append(hypo)   # 模型预测

    # 计算corpus-level BLEU分数
    score = bleu.corpus_score(hypotheses, [references]).score
    return hypotheses, references, score


# 主函数
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_train', default=-1, help="训练集大小，-1表示全部")
    parser.add_argument('--max_len', default=10, help="句子最大长度")
    parser.add_argument('--batch_size', default=128)
    parser.add_argument('--optim', default='adam')
    parser.add_argument('--num_epoch', default=10)
    parser.add_argument('--lr', default=0.0005)
    args = parser.parse_args()

    # 加载数据
    zh_sents, en_sents = load_data(args.num_train)

    # 构建词表
    zh_vocab = Vocab()
    en_vocab = Vocab()
    for zh, en in zip(zh_sents['train'], en_sents['train']):
        zh_vocab.add_sent(zh)
        en_vocab.add_sent(en)
    print("中文词表大小为", len(zh_vocab))
    print("英语词表大小为", len(en_vocab))

    # 创建数据加载器
    trainloader, validloader, testloader = create_dataloader(
        zh_sents, en_sents, args.max_len, args.batch_size,
        pad_id=zh_vocab.word2idx['[PAD]']
    )

    # 初始化模型与优化器
    torch.manual_seed(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Seq2Seq(zh_vocab, en_vocab, d_model=256, n_head=4, d_ff=512, n_layer=2, max_len=args.max_len)
    model.to(device)

    if args.optim=='sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    elif args.optim=='adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # 设置损失函数权重：将[PAD]的损失设为0
    weights = torch.ones(len(en_vocab)).to(device)
    weights[en_vocab.word2idx['[PAD]']] = 0
    criterion = nn.CrossEntropyLoss(weight=weights)

    # 训练循环
    start_time = time.time()
    best_score = 0.0
    for epoch in range(args.num_epoch):
        loss = train_loop(model, optimizer, criterion, trainloader, device)
        hypotheses, references, bleu_score = test_loop(model, validloader, en_vocab, device)

        # 保存验证集上BLEU最高的checkpoint
        if bleu_score > best_score:
            torch.save(model.state_dict(), "model_best_Transformer.pt")
            best_score = bleu_score

        print(f"Epoch {epoch}: loss = {loss}, valid bleu = {bleu_score}")
        print(references[0])
        print(hypotheses[0])

    end_time = time.time()

    # 在测试集上评估最佳模型
    model.load_state_dict(torch.load("model_best_Transformer.pt"))
    hypotheses, references, bleu_score = test_loop(model, testloader, en_vocab, device)
    print(f"Test bleu = {bleu_score}")
    print(references[0])
    print(hypotheses[0])
    print(f"Training time: {round((end_time - start_time)/60, 2)}min")