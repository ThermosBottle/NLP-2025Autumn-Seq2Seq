# NLP Lab 2: Seq2Seq Machine Translation - AI Agent Instructions

## Project Overview

This is a Chinese-to-English machine translation project using Seq2Seq models. The codebase provides a baseline RNN implementation with components for encoder-decoder architecture, vocabulary handling, and BLEU evaluation.

## Architecture & Key Components

### Data Pipeline (`seq2seq-rnn.py`)

- **Data Loading**: `load_data()` reads tab-separated Chinese-English pairs from `data/zh_en_*.txt` files (train: 26,187 pairs, val/test: 1,000 each)
- **Vocabulary Management**: `Vocab` class with encoding/decoding methods:
  - Special tokens: `[BOS]`, `[EOS]`, `[UNK]`, `[PAD]`
  - Methods: `add_sent()` builds vocab, `encode()` adds BOS/EOS and converts to integers with max_len truncation, `decode()` reverses the process

### Model Architecture

1. **Encoder** (`EncoderRNN`): Embeds Chinese tokens → processes through RNN cells → outputs final hidden state
2. **Decoder** (`DecoderRNN`): Uses hidden state from encoder, applies teacher forcing during training (uses ground truth tokens), generates predictions during inference
3. **Seq2Seq Wrapper**: Manages encoder-decoder flow with two distinct modes:
   - `forward()`: Training with teacher forcing (uses ground truth target tokens)
   - `predict()`: Greedy decoding (uses model's argmax predictions; stops at `[EOS]` or max_len)

### RNN Implementation

- Custom `RNNCell` (basic RNN: tanh activation over `input_ih + hidden_hh`)
- Sentence padding to max_len (includes 2 for BOS/EOS tokens)

## Critical Patterns & Conventions

### Tensor Shapes Convention

- Batch operations: `N` = batch_size, `L` = sequence length, `H` = hidden_size, `V` = vocab_size
- Sequences: `(N, L)` for inputs; outputs: `(N, L, V)` for prediction logits
- Hidden state: `(N, H)`

### Training Workflow

1. Load data via `load_data()` → build separate vocabularies for source (Chinese) and target (English)
2. Create dataloaders with `create_dataloader()` (padding to max_len, batch collation)
3. Train with `train_loop()`: forward pass → compute NLLLoss (excluding PAD tokens: weight=0) → gradient clipping (norm=1)
4. Validate after each epoch using `test_loop()` (computes BLEU score via `sacrebleu`)
5. Save checkpoint when validation BLEU improves, load best model for final test evaluation

### Loss Computation Detail

- Output shape from model: `(N, L, V)`; sliced to `(N, L-1, V)` (remove final BOS prediction)
- Target shape: `(N, L)` sliced to `(N, L-1)` (remove first BOS token)
- Reshape to `(N*(L-1), V)` and `(N*(L-1))` for NLLLoss

### Evaluation

- Primary metric: **BLEU Score** (via `sacrebleu.metrics.BLEU`)
- Test loop iterates individually: encodes each sentence, predicts, decodes, computes corpus-level BLEU

## Running the Project

### Command-line Arguments

```bash
python seq2seq-rnn.py --num_train 26187 --max_len 10 --batch_size 128 --num_epoch 10 --lr 0.0005 --optim adam
```

- `--num_train`: Use -1 for full dataset (default); set to smaller value for quick testing
- `--max_len`: Sequence length (default: 10 tokens)
- `--batch_size`: Default 128
- `--optim`: 'adam' (default) or 'sgd'

### Output Files

- `model_best.pt`: Best checkpoint (highest validation BLEU) — automatically loaded for testing

## Extension Points for Improvements

- **RNN → LSTM/GRU**: Replace `RNNCell` with `nn.LSTMCell` or `nn.GRUCell` (modify forward signatures to handle cell states)
- **Attention Mechanism**: Add context vector from encoder_hiddens in `DecoderRNN.forward()`
- **Transformer**: Replace RNN cells with multi-head attention (expected BLEU ≈ 23.41 per README)
- **Data Preprocessing**: Implement subword tokenization (BPE) to handle unknown words better

## Development Notes

- GPU-friendly: Model detection and device handling via `torch.cuda.is_available()`
- Gradient clipping enabled to ensure training stability
- Uses batch processing; individual prediction in test loop (iterates over batch dimension)
