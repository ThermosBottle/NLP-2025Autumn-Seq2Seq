import torch
from seq2seq_rnn import Seq2Seq, Vocab, load_data, create_dataloader, test_loop

# 重新加载数据和词表
zh_sents, en_sents = load_data(-1)
zh_vocab = Vocab()
en_vocab = Vocab()
for zh, en in zip(zh_sents['train'], en_sents['train']):
    zh_vocab.add_sent(zh)
    en_vocab.add_sent(en)

# 构建模型并加载权重
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = Seq2Seq(zh_vocab, en_vocab, embedding_dim=256, hidden_size=256, max_len=10)
model.to(device)
model.load_state_dict(torch.load("model_best.pt"))

# 在测试集上评估
_, testloader, _ = create_dataloader(zh_sents, en_sents, 10, 128, pad_id=zh_vocab.word2idx['[PAD]'])
hypotheses, references, bleu_score = test_loop(model, testloader, en_vocab, device)
print(f"Test BLEU: {bleu_score}")
# 查看前 5 个样例
for i in range(min(5, len(hypotheses))):
    print(f"\n[例{i+1}]")
    print(f"参考: {references[i]}")
    print(f"预测: {hypotheses[i]}")