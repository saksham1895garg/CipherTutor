# OOAD Tutor AI (`OOADTutorGPT`) Architecture

**Subtitle:** An AI Learning Assistant for Object-Oriented Analysis and Design

`OOADTutorGPT` is a small, educational, Pre-LayerNorm decoder-only Transformer implemented from scratch using `tf.keras.layers` and `tf.keras.Model`.

## Hyperparameters

| Hyperparameter | Value |
|---|---|
| Decoder blocks ($L$) | `5` |
| Attention heads ($h$) | `4` |
| Model dimension ($d_{\text{model}}$) | `256` |
| Head dimension ($d_k = d_{\text{model}} / h$) | `64` |
| Feed-forward hidden dimension ($d_{\text{ff}}$) | `1024` |
| Activation function | `GELU` |
| Context length ($T_{\max}$) | `512` |
| Vocabulary size ($V$) | `6,000` |
| Dropout rate | `0.1` |
| Weight tying | Yes (input `token_embedding` shared with output logits) |
| Data type | `float32` |

## Mathematics & Data Flow

1. **Token + Learned Positional Embedding** (`src/model/embeddings.py`):
   Given integer token IDs $x \in \mathbb{Z}^{B \times T}$ with $T \le 512$:
   $$H^{(0)} = \text{Dropout}\big(E[x] + P[0{:}T]\big) \in \mathbb{R}^{B \times T \times 256}$$
   where $E \in \mathbb{R}^{6000 \times 256}$ and $P \in \mathbb{R}^{512 \times 256}$.

2. **Pre-LayerNorm Transformer Block $\ell = 1 \dots 5$** (`src/model/transformer_block.py`, `src/model/attention.py`):
   - **Causal Multi-Head Self-Attention**:
     $$U^{(\ell-1)} = \text{LN}_1(H^{(\ell-1)})$$
     $$Q = U W_Q,\quad K = U W_K,\quad V = U W_V \quad\text{(split into } 4 \text{ heads of dim } 64\text{)}$$
     $$\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{64}} + M_{\text{causal}}\right) V$$
     where $M_{\text{causal}}[i, j] = 0$ for $j \le i$ and $-10^9$ for $j > i$, ensuring future tokens cannot leak into earlier positions.
     $$H'^{(\ell)} = H^{(\ell-1)} + \text{Dropout}(W_O \cdot \text{Concat}(\text{heads}))$$
   - **Position-Wise Feed-Forward Network**:
     $$H^{(\ell)} = H'^{(\ell)} + \text{Dropout}\big(W_2(\text{GELU}(W_1(\text{LN}_2(H'^{(\ell)}))))\big)$$
     with $W_1 \in \mathbb{R}^{256 \times 1024}$ and $W_2 \in \mathbb{R}^{1024 \times 256}$.

3. **Final Normalization & Weight-Tied Output Projection** (`src/model/language_model.py`):
   $$Z = \text{LN}_{\text{final}}(H^{(5)}) \in \mathbb{R}^{B \times T \times 256}$$
   $$\text{Logits} = Z E^\top \in \mathbb{R}^{B \times T \times 6000}$$
   There is **no** separate output Dense layer and **no** output bias.

## Exact Verified Parameter Count

| Component | Calculation | Parameters |
|---|---|---|
| Token embeddings | $6000 \times 256$ | `1,536,000` |
| Position embeddings | $512 \times 256$ | `131,072` |
| Block LN1 (×5) | $5 \times (2 \times 256)$ | `2,560` |
| Block Q/K/V/O projections (×5) | $5 \times 4 \times (256^2 + 256)$ | `1,315,840` |
| Block LN2 (×5) | $5 \times (2 \times 256)$ | `2,560` |
| Block FFN (×5) | $5 \times ((256\cdot1024+1024)+(1024\cdot256+256))$ | `2,627,840` |
| **All 5 Transformer blocks** | $5 \times 789,760$ | **`3,948,800`** |
| Final LayerNorm | $2 \times 256$ | `512` |
| Tied output projection | Reuses $E$ | `0` |
| **Total** | | **`5,616,384`** |
