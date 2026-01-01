from sacrebleu.metrics import BLEU
import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm
import argparse, time
import numpy as np

from torch import Tensor


# 加载数据
def load_data(num_train):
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


# 构建词表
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
        将单词word加入到词表中
        """
        if word not in self.word2idx:
            self.word2cnt[word] = 0
            self.word2idx[word] = len(self.idx2word)
            self.idx2word.append(word)
        self.word2cnt[word] += 1

    def add_sent(self, sent):
        """
        将句子sent中的每一个单词加入到词表中
        sent是由单词构成的list
        """
        for word in sent:
            self.add_word(word)

    def index(self, word):
        """
        若word在词表中则返回其下标，否则返回[UNK]对应序号
        """
        return self.word2idx.get(word, self.word2idx["[UNK]"])

    def encode(self, sent, max_len):
        """
        在句子sent的首尾分别添加BOS和EOS之后编码为整数序列
        """
        encoded = [self.word2idx["[BOS]"]] + [self.index(word) for word in sent][:max_len] + [self.word2idx["[EOS]"]]
        return encoded

    def decode(self, encoded, strip_bos_eos_pad=False):
        """
        将整数序列解码为单词序列
        """
        return [self.idx2word[_] for _ in encoded if not strip_bos_eos_pad or self.idx2word[_] not in ["[BOS]", "[EOS]", "[PAD]"]]

    def __len__(self):
        """
        返回词表大小
        """
        return len(self.idx2word)


# 定义模型
class LSTMCell(nn.Module):
    """
    LSTM单元的自定义实现
    功能：执行单个时间步的LSTM计算，更新隐状态和细胞状态
    """
    def __init__(self, input_size, hidden_size):
        """
        初始化LSTM单元
        输入:
          input_size (int) - 输入embedding的维度，记为E
          hidden_size (int) - LSTM隐状态的维度，记为H
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

        # 一次性计算4个门（输入门i、遗忘门f、输出门o、候选值g）的权重
        # 输入维度：E，输出维度：4*H（四个门各占H维）
        self.weight_ih = nn.Linear(input_size, 4 * hidden_size)      # input to hidden
        self.weight_hh = nn.Linear(hidden_size, 4 * hidden_size)     # hidden to hidden

    def forward(self, input, state):
        """
        执行LSTM单元的单步前向计算
        输入:
          input (Tensor) - 当前时刻的输入，形状为(N, E)
                N为批大小(batch_size)，E为embedding维度
          state (tuple) - 前一时刻的隐状态，包含(h_prev, c_prev)
                h_prev (Tensor) - 前一时刻的隐状态，形状为(N, H)
                c_prev (Tensor) - 前一时刻的细胞状态，形状为(N, H)
        输出:
          (h, c) - 当前时刻的新隐状态和细胞状态
                h (Tensor) - 新隐状态，形状为(N, H)
                c (Tensor) - 新细胞状态，形状为(N, H)

        计算流程（LSTM方程）：
          1. gates = W_ih(x) + W_hh(h_prev)  # (N, 4H)
          2. 将gates分解为4个门：i, f, o, g，各为(N, H)
          3. i = sigmoid(i)   # 输入门：控制有多少新信息流入细胞
          4. f = sigmoid(f)   # 遗忘门：控制有多少旧信息保留在细胞
          5. o = sigmoid(o)   # 输出门：控制输出隐状态中有多少细胞信息
          6. g = tanh(g)      # 候选值：新的候选信息
          7. c = f * c_prev + i * g      # 细胞状态更新（加权求和）
          8. h = o * tanh(c)  # 隐状态（候选隐状态与输出门的乘积）
        """
        h_prev, c_prev = state

        # 计算4个门的线性组合：(N, E) @ (E, 4H) + (N, H) @ (H, 4H) = (N, 4H)
        gates = self.weight_ih(input) + self.weight_hh(h_prev)

        # 将gates分解为4个部分，各占H维：List of (N, H)
        i, f, o, g = gates.chunk(4, dim=1)

        # 应用激活函数，得到门的值（范围[0,1]或[-1,1]）
        i = torch.sigmoid(i)    # 输入门 (N, H)，值域[0,1]
        f = torch.sigmoid(f)    # 遗忘门 (N, H)，值域[0,1]
        o = torch.sigmoid(o)    # 输出门 (N, H)，值域[0,1]
        g = torch.tanh(g)       # 候选值 (N, H)，值域[-1,1]

        # 更新细胞状态：旧信息 + 新信息
        # c = (遗忘门 * 旧细胞) + (输入门 * 候选值)
        c = f * c_prev + i * g  # (N, H)

        # 计算新隐状态：输出门 * tanh(细胞状态)
        h = o * torch.tanh(c)   # (N, H)

        return h, c


class EncoderRNN(nn.Module):
    """
    编码器：将源语言序列编码成隐状态表示
    功能：对源序列的每个词进行embedding，通过LSTM逐步更新隐状态
    """
    def __init__(self, vocab_size, embedding_dim, hidden_size):
        """
        初始化编码器
        输入:
          vocab_size (int) - 源语言词表大小V_src
          embedding_dim (int) - embedding维度E
          hidden_size (int) - LSTM隐状态维度H
        """
        super(EncoderRNN, self).__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size

        # 词汇embedding层：将词索引映射到embedding向量
        self.embed = nn.Embedding(vocab_size, embedding_dim)
        # LSTM单元：处理embedding输入，更新隐状态
        self.rnn = LSTMCell(embedding_dim, hidden_size)

    def forward(self, input, state):
        """
        编码器单步前向计算：处理当前时刻的输入词
        输入:
          input (Tensor) - 当前时刻的词索引，形状为(N,)
                N为批大小，每个元素是一个词在词表中的索引（范围[0, vocab_size)）
          state (tuple) - 前一时刻的隐状态，包含(h_prev, c_prev)
                h_prev (Tensor) - 前一时刻的隐状态，形状为(N, H)
                c_prev (Tensor) - 前一时刻的细胞状态，形状为(N, H)
        输出:
          (h, c) - 更新后的隐状态
                h (Tensor) - 新隐状态，形状为(N, H)
                c (Tensor) - 新细胞状态，形状为(N, H)

        处理流程：
          1. embedding：将词索引转换为embedding向量
             input (N,) -> embedding (N, E)
          2. LSTM单元：处理embedding，更新隐状态
             embedding (N, E) + state (N, H), (N, H) -> (h, c) (N, H), (N, H)
        """
        # 词嵌入：(N,) -> (N, E)
        embedding = self.embed(input)

        # LSTM前向计算：返回新的隐状态和细胞状态
        h, c = self.rnn(embedding, state)

        return h, c


class DecoderRNN(nn.Module):
    """
    解码器：根据编码器隐状态生成目标语言序列
    功能：使用隐状态，逐步生成目标序列的每个词
    """
    def __init__(self, vocab_size, embedding_dim, hidden_size):
        """
        初始化解码器
        输入:
          vocab_size (int) - 目标语言词表大小V_tgt
          embedding_dim (int) - embedding维度E
          hidden_size (int) - LSTM隐状态维度H
        """
        super(DecoderRNN, self).__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size

        # 目标语言词汇embedding层
        self.embed = nn.Embedding(vocab_size, embedding_dim)
        # LSTM单元：处理embedding输入，更新隐状态
        self.rnn = LSTMCell(embedding_dim, hidden_size)
        # 输出层：将隐状态映射到目标词表大小
        self.h2o = nn.Linear(hidden_size, vocab_size)
        # 对输出应用LogSoftmax，得到log概率分布
        self.softmax = nn.LogSoftmax(dim=-1)

    def forward(self, input, state):
        """
        解码器单步前向计算：生成下一个词的预测概率分布
        输入:
          input (Tensor) - 当前时刻的输入词索引，形状为(N,)
                N为批大小，值范围[0, vocab_size)
                在训练时（teacher forcing）：使用真实目标词
                在推理时：使用前一步的预测词
          state (tuple) - 当前的隐状态(h, c)
                h (Tensor) - 隐状态，形状为(N, H)
                c (Tensor) - 细胞状态，形状为(N, H)
        输出:
          (output, state) - 当前时刻的输出和更新后的状态
                output (Tensor) - log概率分布，形状为(N, V_tgt)
                          每个元素是词表中对应词的log概率
                state (tuple) - 更新后的隐状态(h, c)，各形状为(N, H)

        处理流程：
          1. embedding：将词索引转换为embedding向量
             input (N,) -> embedding (N, E)
          2. LSTM单元：处理embedding，更新隐状态
             embedding (N, E) + state -> (h, c) (N, H), (N, H)
          3. 输出层：将隐状态映射到词表大小的概率
             h (N, H) -> logits (N, V_tgt)
          4. LogSoftmax：归一化为log概率分布
             logits (N, V_tgt) -> output (N, V_tgt)
        """
        # 词嵌入：(N,) -> (N, E)
        embedding = self.embed(input)

        # LSTM单步计算，更新隐状态和细胞状态
        h, c = self.rnn(embedding, state)

        # 输出层：将隐状态映射到词表大小
        # (N, H) @ (H, V_tgt) -> (N, V_tgt)
        logits = self.h2o(h)

        # 应用LogSoftmax得到log概率分布（用于NLLLoss）
        output = self.softmax(logits)  # (N, V_tgt)

        return output, (h, c)

class Seq2Seq(nn.Module):
    """
    Seq2Seq模型：完整的编码器-解码器架构
    功能：
      - 训练时：使用teacher forcing（用真实目标词）
      - 推理时：使用贪心解码（用预测概率最大的词）
    """
    def __init__(self, src_vocab, tgt_vocab, embedding_dim, hidden_size, max_len):
        """
        初始化Seq2Seq模型
        输入:
          src_vocab (Vocab) - 源语言词表对象
          tgt_vocab (Vocab) - 目标语言词表对象
          embedding_dim (int) - embedding维度E
          hidden_size (int) - LSTM隐状态维度H
          max_len (int) - 推理时最大生成长度（不包含BOS/EOS）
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
        初始化编码器的隐状态为零向量
        输入: batch_size (int) - 批大小N
        输出: state (tuple) - (h0, c0)，各形状为(N, H)，值全为0
        说明：LSTM在处理第一个输入时需要初始化隐状态和细胞状态
        """
        device = next(self.parameters()).device
        h0 = torch.zeros(batch_size, self.hidden_size, device=device)  # (N, H)
        c0 = torch.zeros(batch_size, self.hidden_size, device=device)  # (N, H)
        state = (h0, c0)
        return state

    def init_tgt_bos(self, batch_size):
        """
        初始化解码器的起始输入为[BOS]令牌
        输入: batch_size (int) - 批大小N
        输出: bos_token (Tensor) - 形状为(N,)，每个元素为[BOS]在词表中的索引
        说明：在推理时，解码器的第一个输入是[BOS]令牌，表示句子开始
        """
        device = next(self.parameters()).device
        # 创建N个[BOS]索引
        bos_idx = self.tgt_vocab.index("[BOS]")
        return (torch.ones(batch_size) * bos_idx).long().to(device)  # (N,)

    def forward_encoder(self, src):
        """
        编码器的完整前向传播：处理整个源序列
        输入: src (Tensor) - 源序列，形状为(N, L_src)
                N为批大小，L_src为源序列长度（包含BOS和EOS）
                每个元素是词在词表中的索引
        输出:
          state (tuple) - 编码完成后的最终隐状态(h, c)，各形状为(N, H)
                这个状态包含了整个源序列的信息，将被传递给解码器
          encoder_hiddens (Tensor) - 编码过程中所有时刻的隐状态，形状为(N, L_src, H)
                用于注意力机制（如果后续加入）

        处理流程：
          1. 初始化隐状态为零向量 state = (h0, c0)
          2. 对源序列的每个词（时刻i=0..L_src-1）：
             a. 取出src[:, i]，形状为(N,)
             b. 调用encoder(src[:, i], state)，得到新的state
             c. 将新的隐状态h保存到encoder_hiddens列表
          3. 堆叠所有时刻的隐状态：List[(N, H)] -> (N, L_src, H)
        """
        Bs, Ls = src.size()  # Bs=批大小N, Ls=源序列长度
        state = self.init_hidden(batch_size=Bs)  # (h0, c0)，各(N, H)
        encoder_hiddens = []

        # 逐时刻处理源序列
        for i in range(Ls):
            input = src[:, i]  # 第i个时刻的词索引，(N,)
            state = self.encoder(input, state)  # 调用编码器，更新state = (h, c)
            encoder_hiddens.append(state[0])  # 保存隐状态h，(N, H)

        # 堆叠所有时刻的隐状态
        encoder_hiddens = torch.stack(encoder_hiddens, dim=1)  # (N, Ls, H)

        return state, encoder_hiddens

    def forward_decoder(self, tgt, state):
        """
        解码器的完整前向传播（训练阶段，使用teacher forcing）
        输入:
          tgt (Tensor) - 目标序列，形状为(N, L_tgt)
                L_tgt为目标序列长度（包含BOS和EOS）
                每个元素是词在目标词表中的索引
          state (tuple) - 初始隐状态(h, c)，各形状为(N, H)
                通常来自编码器的最终隐状态
        输出:
          outputs (Tensor) - 解码过程中所有时刻的输出，形状为(N, L_tgt, V_tgt)
                每个输出是该时刻对下一个词的log概率分布
                V_tgt为目标词表大小

        处理流程：
          1. 对目标序列的每个词（时刻i=0..L_tgt-1）：
             a. 取出tgt[:, i]，形状为(N,)
             b. 调用decoder(tgt[:, i], state)，得到output和新的state
             c. 这里使用Teacher Forcing：输入是真实目标词而非预测词
             d. 将output保存到outputs列表
          2. 堆叠所有时刻的输出：List[(N, V_tgt)] -> (N, L_tgt, V_tgt)
        """
        Bs, Lt = tgt.size()  # Bs=批大小N, Lt=目标序列长度
        outputs = []

        # 逐时刻处理目标序列
        for i in range(Lt):
            input = tgt[:, i]  # 第i个时刻的真实目标词，(N,) - TEACHER FORCING
            output, state = self.decoder(input, state)  # (N, V_tgt), state
            outputs.append(output)

        # 堆叠所有时刻的输出
        outputs = torch.stack(outputs, dim=1)  # (N, Lt, V_tgt)
        return outputs

    def forward(self, src, tgt):
        """
        训练时的完整前向传播：编码器 + 解码器（teacher forcing）
        输入:
          src (Tensor) - 源序列，形状为(N, L_src)
          tgt (Tensor) - 目标序列，形状为(N, L_tgt)
        输出:
          outputs (Tensor) - 预测的log概率分布，形状为(N, L_tgt, V_tgt)
                用于计算NLLLoss

        处理流程：
          1. 编码源序列：得到编码器的最终隐状态
          2. 用该隐状态初始化解码器，使用teacher forcing生成预测
        """
        state, _ = self.forward_encoder(src)  # 编码源序列，获得最终隐状态
        outputs = self.forward_decoder(tgt, state)  # 解码目标序列（teacher forcing）
        return outputs

    def predict(self, src):
        """
        推理时的前向传播：编码器 + 贪心解码（无teacher forcing）
        输入: src (Tensor) - 源序列，形状为(N, L_src)
        输出: preds (Tensor) - 预测的词索引序列，形状为(N, L)
                L为实际生成的长度（<= max_len + 2）

        处理流程：
          1. 编码源序列，获得编码器的最终隐状态
          2. 初始化解码输入为[BOS]
          3. 逐步生成目标序列（不使用teacher forcing）：

             a. 调用解码器，得到该时刻的词概率分布
             b. 用argmax取最大概率的词作为下一个输入（贪心解码）
             c. 将预测词添加到结果序列
             d. 若预测到[EOS]或达到max_len则停止
          4. 堆叠所有预测的词索引
        """
        state, _ = self.forward_encoder(src)  # 编码源序列，(N, H)
        input = self.init_tgt_bos(batch_size=src.shape[0])  # 初始化为[BOS]，(N,)

        preds = [input]  # 保存预测的词索引序列

        # 逐步生成，直到达到最大长度或生成[EOS]
        while len(preds) < self.max_len:
            output, state = self.decoder(input, state)  # (N, V_tgt), state
            input = output.argmax(-1)  # 贪心：取最大概率的词索引，(N,)
            preds.append(input)

            # 检查是否生成[EOS]（只需检查第一个样本）
            if input == self.tgt_vocab.index("[EOS]"):
                break

        # 堆叠所有预测的词索引
        preds = torch.stack(preds, dim=-1)  # (N, L)，L为生成长度
        return preds


# 构建Dataloader
def collate(data_list):
    src = torch.stack([torch.LongTensor(_[0]) for _ in data_list])
    tgt = torch.stack([torch.LongTensor(_[1]) for _ in data_list])
    return src, tgt

def padding(inp_ids, max_len, pad_id):
    max_len += 2    # include [BOS] and [EOS]
    ids_ = np.ones(max_len, dtype=np.int32) * pad_id
    max_len = min(len(inp_ids), max_len)
    ids_[:max_len] = inp_ids
    return ids_

def create_dataloader(zh_sents, en_sents, max_len, batch_size, pad_id):
    dataloaders = {}
    for split in ['train', 'val', 'test']:
        shuffle = True if split=='train' else False
        datas = [(padding(zh_vocab.encode(zh, max_len), max_len, pad_id), padding(en_vocab.encode(en, max_len), max_len, pad_id)) for zh, en in zip(zh_sents[split], en_sents[split])]
        dataloaders[split] = torch.utils.data.DataLoader(datas, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)
    return dataloaders['train'], dataloaders['val'], dataloaders['test']

# 训练、测试函数
def train_loop(model, optimizer, criterion, loader, device):
    model.train()
    epoch_loss = 0.0
    for src, tgt in tqdm(loader):
        src = src.to(device)
        tgt = tgt.to(device)
        outputs = model(src, tgt)
        loss = criterion(outputs[:,:-1,:].reshape(-1, outputs.shape[-1]), tgt[:,1:].reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)     # 裁剪梯度，将梯度范数裁剪为1，使训练更稳定
        optimizer.step()
        epoch_loss += loss.item()
    epoch_loss /= len(loader)
    return epoch_loss

def test_loop(model, loader, tgt_vocab, device):
    model.eval()
    bleu = BLEU(force=True)
    hypotheses, references = [], []
    for src, tgt in tqdm(loader):
        B = len(src)
        for _ in range(B):
            _src = src[_].unsqueeze(0).to(device)     # 1 * L
            with torch.no_grad():
                outputs = model.predict(_src)         # 1 * L

            # 保留预测结果，使用词表vocab解码成文本，并删去BOS与EOS
            ref = " ".join(tgt_vocab.decode(tgt[_].tolist(), strip_bos_eos_pad=True))
            hypo = " ".join(tgt_vocab.decode(outputs[0].cpu().tolist(), strip_bos_eos_pad=True))
            references.append(ref)    # 标准答案
            hypotheses.append(hypo)   # 预测结果

    score = bleu.corpus_score(hypotheses, [references]).score      # 计算BLEU分数
    return hypotheses, references, score


# 主函数
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_train', default=-1, help="训练集大小，等于-1时将包含全部训练数据")
    parser.add_argument('--max_len', default=10, help="句子最大长度")
    parser.add_argument('--batch_size', default=128)
    parser.add_argument('--optim', default='adam')
    parser.add_argument('--num_epoch', default=10)
    parser.add_argument('--lr', default=0.0005)
    args = parser.parse_args()

    zh_sents, en_sents = load_data(args.num_train)

    zh_vocab = Vocab()
    en_vocab = Vocab()
    for zh, en in zip(zh_sents['train'], en_sents['train']):
        zh_vocab.add_sent(zh)
        en_vocab.add_sent(en)
    print("中文词表大小为", len(zh_vocab))
    print("英语词表大小为", len(en_vocab))

    trainloader, validloader, testloader = create_dataloader(zh_sents, en_sents, args.max_len, args.batch_size, pad_id=zh_vocab.word2idx['[PAD]'])

    torch.manual_seed(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Seq2Seq(zh_vocab, en_vocab, embedding_dim=256, hidden_size=256, max_len=args.max_len)
    model.to(device)
    if args.optim=='sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    elif args.optim=='adam':
        optimizer = torch.optim.Adam(model.parameters(), lr = args.lr)
    weights = torch.ones(len(en_vocab)).to(device)
    weights[en_vocab.word2idx['[PAD]']] = 0 # set the loss of [PAD] to zero
    criterion = nn.NLLLoss(weight=weights)

    # 训练
    start_time = time.time()
    best_score = 0.0
    for _ in range(args.num_epoch):
        loss = train_loop(model, optimizer, criterion, trainloader, device)
        hypotheses, references, bleu_score = test_loop(model, validloader, en_vocab, device)
        # 保存验证集上bleu最高的checkpoint
        if bleu_score > best_score:
            torch.save(model.state_dict(), "model_best_LSTM.pt")
            best_score = bleu_score
        print(f"Epoch {_}: loss = {loss}, valid bleu = {bleu_score}")
        print(references[0])
        print(hypotheses[0])
    end_time = time.time()

    #测试
    model.load_state_dict(torch.load("model_best_LSTM.pt"))
    hypotheses, references, bleu_score = test_loop(model, testloader, en_vocab, device)
    print(f"Test bleu = {bleu_score}")
    print(references[0])
    print(hypotheses[0])
    print(f"Training time: {round((end_time - start_time)/60, 2)}min")