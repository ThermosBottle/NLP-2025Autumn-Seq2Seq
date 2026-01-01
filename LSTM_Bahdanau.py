from sacrebleu.metrics import BLEU
import torch
import torch.nn as nn
import torch.nn.functional as F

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


# LSTM Cell的自定义实现
class LSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        """
        初始化LSTM Cell
        输入: input_size (int) - 输入embedding维度，hidden_size (int) - 隐状态维度
        """
        super().__init__()
        self.hidden_size = hidden_size
        # 输入门、遗忘门、输出门、候选隐状态的权重矩阵（共享）
        self.W = nn.Linear(input_size + hidden_size, 4 * hidden_size)

    def forward(self, x, state):
        """
        LSTM Cell单步前向计算：计算4个门，更新细胞状态与隐状态
        输入:
          x (Tensor) - 当前时刻输入，形状为(N, input_size)，N为批大小
          state (tuple) - (h, c) 上一时刻隐状态(N, H)和细胞状态(N, H)
        输出:
          (h_new, c_new) - 新的隐状态(N, H)和细胞状态(N, H)
        """
        h, c = state
        # 拼接输入与隐状态：(N, input_size + H)
        combined = torch.cat([x, h], dim=1)

        # 通过权重矩阵得到4个门的logits：(N, 4*H)
        gates = self.W(combined)
        i, f, o, g = gates.chunk(4, dim=1)  # 各(N, H)

        # 应用激活函数
        i = torch.sigmoid(i)    # 输入门
        f = torch.sigmoid(f)    # 遗忘门
        o = torch.sigmoid(o)    # 输出门
        g = torch.tanh(g)       # 候选值

        # 更新细胞状态与隐状态
        c_new = f * c + i * g   # (N, H)
        h_new = o * torch.tanh(c_new)  # (N, H)

        return h_new, c_new


# Bahdanau加性注意力机制
class BahdanauAttention(nn.Module):
    def __init__(self, hidden_size):
        """
        初始化Bahdanau注意力
        输入: hidden_size (int) - 隐状态维度H
        """
        super().__init__()
        self.W_h = nn.Linear(hidden_size, hidden_size)  # encoder隐状态权重
        self.W_s = nn.Linear(hidden_size, hidden_size)  # decoder隐状态权重
        self.v = nn.Linear(hidden_size, 1)              # 注意力向量

    def forward(self, encoder_hiddens, decoder_hidden):
        """
        计算注意力上下文向量与权重
        输入:
          encoder_hiddens (Tensor) - 编码器隐状态序列，形状为(N, Ls, H)
            N=批大小，Ls=源序列长度，H=隐状态维度
          decoder_hidden (Tensor) - 解码器当前隐状态，形状为(N, H)
        输出:
          context (Tensor) - 上下文向量，形状为(N, H)
          attn_weights (Tensor) - 注意力权重，形状为(N, Ls)，各行和为1
        计算流程：
          1. score = tanh(W_h(encoder_hiddens) + W_s(decoder_hidden))  # (N, Ls, H)
          2. score = v(score)  # (N, Ls, 1) -> (N, Ls)
          3. attn_weights = softmax(score)  # (N, Ls)
          4. context = sum(attn_weights * encoder_hiddens)  # (N, H)
        """
        # 计算注意力分数：(N, Ls, H)
        score = torch.tanh(
            self.W_h(encoder_hiddens) +                    # (N, Ls, H)
            self.W_s(decoder_hidden).unsqueeze(1)          # (N, 1, H) -> broadcast
        )

        # 通过v向量得到标量分数：(N, Ls, 1) -> (N, Ls)
        score = self.v(score).squeeze(-1)

        # softmax归一化得到注意力权重
        attn_weights = torch.softmax(score, dim=1)  # (N, Ls)

        # 加权求和得到上下文向量：(N, H)
        context = torch.sum(
            attn_weights.unsqueeze(-1) * encoder_hiddens,  # (N, Ls, 1) * (N, Ls, H) = (N, Ls, H)
            dim=1
        )  # (N, H)

        return context, attn_weights


# 编码器RNN
class EncoderRNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size):
        """
        初始化编码器
        输入: vocab_size (int) - 源语言词表大小V_src
               embedding_dim (int) - embedding维度E
               hidden_size (int) - LSTM隐状态维度H
        """
        super(EncoderRNN, self).__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size

        self.embed = nn.Embedding(vocab_size, embedding_dim)
        self.rnn = LSTMCell(embedding_dim, hidden_size)

    def forward(self, input, state):
        """
        编码器单步前向：嵌入输入token，通过LSTM更新状态
        输入:
          input (Tensor) - 当前词索引，形状为(N,)，N为批大小
          state (tuple) - (h, c) 上一时刻的隐状态(N, H)和细胞状态(N, H)
        输出:
          (h_new, c_new) - 新的隐状态(N, H)和细胞状态(N, H)
        处理流程：
          1. embedding = embed(input)  # (N, E)
          2. h, c = lstm(embedding, state)  # (N, H), (N, H)
        """
        # 将词索引映射到embedding空间：(N,) -> (N, E)
        embedding = self.embed(input)
        # LSTM单步计算：(N, E), (N, H), (N, H) -> (N, H), (N, H)
        h, c = self.rnn(embedding, state)
        return h, c

# 解码器RNN（带Bahdanau注意力）
class DecoderRNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size):
        """
        初始化解码器
        输入: vocab_size (int) - 目标语言词表大小V_tgt
               embedding_dim (int) - embedding维度E
               hidden_size (int) - LSTM隐状态维度H
        """
        super().__init__()

        self.embed = nn.Embedding(vocab_size, embedding_dim)
        self.attn = BahdanauAttention(hidden_size)

        # LSTM输入拼接了embedding(E维)和context(H维)，共E+H维
        self.lstm = LSTMCell(embedding_dim + hidden_size, hidden_size)

        # 输出层：拼接隐状态(H)和context(H)，共2H维，投影到词表大小V_tgt
        self.fc = nn.Linear(hidden_size * 2, vocab_size)
        self.softmax = nn.LogSoftmax(dim=-1)

    def forward(self, input, state, encoder_hiddens):
        """
        解码器单步前向：融合注意力上下文，更新隐状态，输出词表分布
        输入:
          input (Tensor) - 当前词索引，形状为(N,)
          state (tuple) - (h, c) 前一时刻的隐状态(N, H)和细胞状态(N, H)
          encoder_hiddens (Tensor) - 编码器隐状态序列，形状为(N, Ls, H)
        输出:
          output (Tensor) - log概率分布，形状为(N, V_tgt)
          (h_new, c_new) - 新的隐状态(N, H)和细胞状态(N, H)
        处理流程：
          1. emb = embed(input)  # (N, E)
          2. context = attention(encoder_hiddens, h)  # (N, H)
          3. lstm_input = cat([emb, context])  # (N, E+H)
          4. h, c = lstm(lstm_input, (h, c))  # (N, H), (N, H)
          5. output = fc(cat([h, context]))  # (N, 2H) -> (N, V_tgt)
          6. output = softmax(output)  # (N, V_tgt)
        """
        # 嵌入当前词：(N,) -> (N, E)
        emb = self.embed(input)
        h, c = state

        # 计算注意力上下文：(N, H)
        context, _ = self.attn(encoder_hiddens, h)

        # LSTM输入：cat(embedding, context) = (N, E+H)
        lstm_input = torch.cat([emb, context], dim=1)
        h_new, c_new = self.lstm(lstm_input, (h, c))  # (N, H), (N, H)

        # 输出层：cat(h_new, context) = (N, 2H) -> (N, V_tgt)
        output = self.fc(torch.cat([h_new, context], dim=1))
        output = self.softmax(output)  # log概率

        return output, (h_new, c_new)

# Seq2Seq模型：编码器-解码器框架
class Seq2Seq(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, embedding_dim, hidden_size, max_len):
        """
        初始化Seq2Seq模型
        输入: src_vocab (Vocab) - 源语言词表对象
               tgt_vocab (Vocab) - 目标语言词表对象
               embedding_dim (int) - embedding维度E
               hidden_size (int) - 隐状态维度H
               max_len (int) - 最大生成长度（不含BOS/EOS）
        """
        super(Seq2Seq, self).__init__()
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.hidden_size = hidden_size
        self.encoder = EncoderRNN(len(src_vocab), embedding_dim, hidden_size)
        self.decoder = DecoderRNN(len(tgt_vocab), embedding_dim, hidden_size)
        self.max_len = max_len

    def init_hidden(self, batch_size):
        """
        初始化编码器隐状态为零向量
        输入: batch_size (int) - 批大小N
        输出: (h0, c0) - 两个零张量，各形状为(N, H)
        """
        device = next(self.parameters()).device
        h0 = torch.zeros(batch_size, self.hidden_size, device=device)
        c0 = torch.zeros(batch_size, self.hidden_size, device=device)
        return (h0, c0)

    def init_tgt_bos(self, batch_size):
        """
        初始化解码器起始输入为[BOS]令牌索引
        输入: batch_size (int) - 批大小N
        输出: bos_tensor (Tensor) - 形状为(N,)，值为[BOS]对应的索引
        用于推理阶段的首个解码步
        """
        device = next(self.parameters()).device
        return (torch.ones(batch_size)*self.tgt_vocab.index("[BOS]")).long().to(device)

    def forward_encoder(self, src):
        """
        编码器前向传播：逐步处理源序列，记录每步隐状态
        输入: src (Tensor) - 源序列批次，形状为(N, Ls)
                N=批大小，Ls=源序列长度（含BOS/EOS）
        输出:
          state (tuple) - 最终的(h, c)，各形状为(N, H)
          encoder_hiddens (Tensor) - 全序列隐状态矩阵，形状为(N, Ls, H)
        处理流程：
          对每个时刻i=0..Ls-1：
            1. 提取src[:, i]  # (N,)
            2. 调用encoder(src[:, i], state)更新state
            3. 保存隐状态h到encoder_hiddens
          最后stack所有h得到(N, Ls, H)
        """
        Bs, Ls = src.size()  # Bs=批大小, Ls=序列长度
        state = self.init_hidden(batch_size=Bs)
        encoder_hiddens = []

        # 逐时刻编码
        for i in range(Ls):
            input = src[:, i]  # 第i时刻的词索引，(N,)
            state = self.encoder(input, state)  # 返回(h, c)
            encoder_hiddens.append(state[0])  # 保存隐状态h，(N, H)

        # 堆叠所有时刻的隐状态：List[(N,H)] -> (N, Ls, H)
        encoder_hiddens = torch.stack(encoder_hiddens, dim=1)
        return state, encoder_hiddens

    def forward_decoder(self, tgt, state, encoder_hiddens):
        """
        解码器前向传播（训练阶段，使用teacher forcing）
        输入:
          tgt (Tensor) - 目标序列批次，形状为(N, Lt)
                Lt=目标序列长度（含BOS/EOS）
          state (tuple) - 编码器最终状态(h, c)，各(N, H)
          encoder_hiddens (Tensor) - 编码器隐状态，形状为(N, Ls, H)
        输出:
          outputs (Tensor) - 每步预测的log概率，形状为(N, Lt, V_tgt)
                V_tgt=目标词表大小
        处理流程：
          对每个时刻i=0..Lt-1：
            1. 调用decoder(tgt[:, i], state, encoder_hiddens)
            2. 得到output (N, V_tgt)和更新的state
            3. 保存output到outputs列表
          最后stack得到(N, Lt, V_tgt)
        """
        Bs, Lt = tgt.size()  # Bs=批大小, Lt=序列长度
        outputs = []

        # 逐时刻解码（teacher forcing：使用真实目标词）
        for i in range(Lt):
            output, state = self.decoder(
                tgt[:, i], state, encoder_hiddens  # (N,) + state + (N, Ls, H) -> (N, V), state
            )
            outputs.append(output)  # (N, V_tgt)

        # 堆叠所有时刻的输出：List[(N, V_tgt)] -> (N, Lt, V_tgt)
        return torch.stack(outputs, dim=1)

    def forward(self, src, tgt):
        """
        训练时的完整前向传播：编码器 + 解码器(teacher forcing)
        输入:
          src (Tensor) - 源序列，形状为(N, Ls)
          tgt (Tensor) - 目标序列，形状为(N, Lt)
        输出:
          outputs (Tensor) - 预测log概率，形状为(N, Lt, V_tgt)
        """
        state, encoder_hiddens = self.forward_encoder(src)
        outputs = self.forward_decoder(tgt, state, encoder_hiddens)
        return outputs

    def predict(self, src):
        """
        推理阶段前向传播：编码器 + 贪心解码（无teacher forcing）
        输入: src (Tensor) - 源序列，形状为(N, Ls)
        输出: preds (Tensor) - 预测词索引序列，形状为(N, length)
                length <= max_len + 2（含BOS/EOS）
        解码流程：
          1. 编码源序列得到encoder_hiddens (N, Ls, H)
          2. 初始化input为[BOS]索引 (N,)
          3. 循环直到达到max_len或生成[EOS]：
             a. output, state = decoder(input, state, encoder_hiddens)  # (N, V)
             b. input = argmax(output)  # 贪心取最大概率词 (N,)
             c. 记录input
             d. 若input == [EOS]索引则停止
          4. 堆叠所有input得到(N, length)
        """
        state, encoder_hiddens = self.forward_encoder(src)
        input = self.init_tgt_bos(src.size(0))  # (N,) 初始化为[BOS]

        preds = [input]
        while len(preds) < self.max_len:
            output, state = self.decoder(
                input, state, encoder_hiddens  # 解码 -> (N, V_tgt), state
            )
            input = output.argmax(-1)  # 贪心：取概率最大的词索引 (N,)
            preds.append(input)

            # 检查是否生成[EOS]（只需检查第一个样本）
            if input.item() == self.tgt_vocab.index("[EOS]"):
                break

        return torch.stack(preds, dim=1)  # (N, length)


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
      criterion - 损失函数(NLLLoss)
      loader - 训练数据加载器
      device - 计算设备
    输出:
      epoch_loss (float) - 该epoch的平均损失
    处理流程：
      对每个batch(src, tgt) (N, Ls) (N, Lt)：
        1. 前向：outputs = model(src, tgt)  # (N, Lt, V_tgt)
        2. 移除首个BOS和末位：outputs[:, :-1, :] (N, Lt-1, V_tgt), tgt[:, 1:] (N, Lt-1)
        3. reshape为(N*(Lt-1), V_tgt)和(N*(Lt-1),)用于NLLLoss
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
        # reshape用于NLLLoss：(N*(Lt-1), V_tgt)和(N*(Lt-1),)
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
    model = Seq2Seq(zh_vocab, en_vocab, embedding_dim=256, hidden_size=256, max_len=args.max_len)
    model.to(device)

    if args.optim=='sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    elif args.optim=='adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # 设置损失函数权重：将[PAD]的损失设为0
    weights = torch.ones(len(en_vocab)).to(device)
    weights[en_vocab.word2idx['[PAD]']] = 0
    criterion = nn.NLLLoss(weight=weights)

    # 训练循环
    start_time = time.time()
    best_score = 0.0
    for epoch in range(args.num_epoch):
        loss = train_loop(model, optimizer, criterion, trainloader, device)
        hypotheses, references, bleu_score = test_loop(model, validloader, en_vocab, device)

        # 保存验证集上BLEU最高的checkpoint
        if bleu_score > best_score:
            torch.save(model.state_dict(), "model_best_LSTM_Att.pt")
            best_score = bleu_score

        print(f"Epoch {epoch}: loss = {loss}, valid bleu = {bleu_score}")
        print(references[0])
        print(hypotheses[0])

    end_time = time.time()

    # 在测试集上评估最佳模型
    model.load_state_dict(torch.load("model_best_LSTM_Att.pt"))
    hypotheses, references, bleu_score = test_loop(model, testloader, en_vocab, device)
    print(f"Test bleu = {bleu_score}")
    print(references[0])
    print(hypotheses[0])
    print(f"Training time: {round((end_time - start_time)/60, 2)}min")