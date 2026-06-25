# Neural Network Architecture: Temporal Fusion Hybrid (TFH)

This document details the layer-by-layer architecture of the **Temporal Fusion Hybrid (TFH)** model designed for user-level electricity consumption forecasting. The TFH model fuses static customer characteristics with irregular sequential inputs to predict parameters for the Zero-Inflated Negative Binomial (ZINB) distribution.

---

## 🏗️ Architecture Overview

The model integrates static variables, continuous time representations, recurrent cells, and self-attention blocks:

```mermaid
graph TD
    subgraph static_pipeline ["Static Pipeline"]
        SC["Static Categorical Features"] -->|Embedding Layer| SCE["Cat Embeddings"]
        SN["Static Numerical Features"] -->|Linear Layer| SNE["Scaled Numericals"]
        SCE -->|Concatenate| S_stacked["Stacked Static States"]
        SNE -->|Concatenate| S_stacked
        S_stacked -->|Static VSN| c["Static Context Vector c"]
    end

    subgraph temporal_pipeline ["Temporal Pipeline"]
        TC["Consumption / Month / Summer"] -->|Linear Projections| TCP["Temporal Projections"]
        DT["Time Intervals dt"] -->|Time2Vec| T2V["Continuous Time Embeddings"]
        TCP -->|Concatenate| T_stacked["Stacked Temporal States"]
        T2V -->|Concatenate| T_stacked
        T_stacked -->|Temporal VSN modulated by c| T_vsn["Selected Temporal States"]
    end

    T_vsn -->|GRU| Recurrent["Local Sequence Hidden States"]
    Recurrent -->|Multi-Head Self-Attention| Global["Global Sequence States"]
    Global -->|GRN Context Enrichment| Gated["Fused Contextual Representation"]
    c -->|GRN Context Enrichment| Gated
    Gated -->|Gather Last Step| final_rep["Final Hidden Representation"]

    subgraph output_heads ["Output Heads"]
        final_rep -->|Linear + Sigmoid| pi["Zero Probability pi"]
        final_rep -->|Linear + Softplus| mu["Mean Daily Rate mu"]
        final_rep -->|Linear + Softplus| theta["Dispersion theta"]
    end
```

---

## 🔍 Layer-by-Layer Walkthrough

### 1. Static Context Encoder
Fuses heterogeneous cohort demographics into a single latent vector:
- **Categorical Embedding Layer**: 9 static columns (e.g., `Tariff_Group`, `Has_Tampering`) are mapped to low-dimensional vectors via `nn.Embedding`. Dimension size is set dynamically to $\min(32, (\text{cardinality} + 1) // 2)$.
- **Linear Feature Projections**: Maps all embeddings and numerical parameters to a common representation dimension ($D_{\text{hidden}} = 128$).
- **Static Variable Selection Network (VSN)**: Projects stacked static features and calculates softmax attention weights to output:
  - A single **Static Context Vector** $c \in \mathbb{R}^{D_{\text{hidden}}}$.
  - Static feature importance weights representing which demographic parameters contribute most to the forecast.

---

### 2. Temporal Input & Time Embedding
Processes historical sequential features:
- **Time2Vec Layer**: Maps continuous elapsed time intervals (`dt`) into linear and sinusoidal features, capturing linear trends and periodic cycles:
  $$\text{T2V}(t)[0] = w_0 \cdot t + b_0$$
  $$\text{T2V}(t)[i] = \sin(w_i \cdot t + b_i) \quad \text{for } i \in [1, d-1]$$
- **Temporal VSN**: Receives sequential inputs (`consumption`, `Time2Vec`, `month_sin`, `month_cos`, `summer`) projected to $D_{\text{hidden}}$. Modulates selection gates using the static context vector $c$ (expanded across time steps). This allows user profiles to dynamically adjust the importance of temporal features.

---

### 3. Local Temporal Encoder (GRU)
- **Layer**: A multi-layer `nn.GRU` cell ($D_{\text{hidden}} = 128$).
- **Optimization (Right-Padding & Packing)**:
  - Sequences are **right-padded** to `max_input_length = 60` and packed using `nn.utils.rnn.pack_padded_sequence`.
  - Packing restricts the GRU recurrence loops exactly to the valid steps (`sequence_lengths`), preventing the initial hidden state $h_0$ from being degraded by dummy transitions over zero-padded tokens.
  - After processing, the sequence is unpacked using `pad_packed_sequence`.

---

### 4. Global Temporal Attention (Multi-Head Self-Attention)
- **Layer**: PyTorch `nn.MultiheadAttention` with $H=4$ heads.
- **Role**: Learns global dependencies, resolving seasonal shifts (e.g., year-over-year summer peaks) that RNNs struggle to preserve over long intervals.
- **Masking**: Employs key padding masks (`src_key_padding_mask` derived from `input_mask == 0`) to prevent attention calculations from attending to padded steps.

---

### 5. Contextual Enrichment & Gating
- **Temporal Enrichment Layer**: A Gated Residual Network (GRN) that applies Gated Linear Units (GLUs) to combine temporal attention states with the static context vector $c$.
- **Gather Step**: Stably extracts the hidden representation at the **last valid sequence index** using a vectorized gather:
  $$\text{idx} = \text{sequence\_length} - 1$$
  $$h_{\text{final}} = \text{fused\_seq}[\text{batch\_idx}, \text{idx}]$$
  This forms the final sequence history vector $h_{\text{final}} \in \mathbb{R}^{D_{\text{hidden}}}$.

---

### 6. Probabilistic ZINB Output Head
Projects $h_{\text{final}}$ to three distribution parameters using separate linear heads:
1. **Zero Inflation ($\pi$)**: Projected via `nn.Linear` + `torch.sigmoid` $\rightarrow$ Probability of exactly 0 usage ($\pi \in [0, 1]$).
2. **Mean Active Rate ($\mu$)**: Projected via `nn.Linear` + `F.softplus` $\rightarrow$ Daily rate when active ($\mu > 0$).
3. **Dispersion ($\theta$)**: Projected via `nn.Linear` + `F.softplus` $\rightarrow$ Scale parameter controlling variance ($\theta > 0$).

---

## ⚡ Mathematical & Modeling Highlights

### ZINB Exposure / Offset Formulation
Because billing cycles have irregular durations ($dt$), consumption rates are modeled as:
$$\text{Expected Consumption } \mu_{\text{cycle}} = \mu_{\text{daily\_rate}} \times dt_{\text{target}}$$
The ZINB loss is then evaluated on the actual integer consumption ($y_{\text{consumption}}$) using $\mu_{\text{cycle}}$. This acts as a mathematical offset standard in count-data regression models.

### NaN-Free Gradients
During training, targets at 0 can produce NaN gradients in PyTorch's automatic differentiation. To prevent this, the positive log-likelihood branch computes targets on a clamped surrogate:
$$y_{\text{pos}} = \text{where}(y > 0, y, 1.0)$$
This keeps both ZINB paths mathematically finite, and the correct loss is selected via:
$$\mathcal{L} = \text{where}(y > 0, -\mathcal{L}_{\text{pos}}(y_{\text{pos}}), -\mathcal{L}_{\text{zero}})$$

---

## 📊 Comparison with Baseline Models

| Architectural Element | GRU Baseline (`rnn_model.py`) | Transformer Baseline (`transformer_model.py`) | TFH Model (`tfh_model.py`) |
| :--- | :--- | :--- | :--- |
| **Static Covariates** | Projected to $h_0$ hidden state | Concatenated to output representations | Selected via VSN & enriched via GRN |
| **Feature Selection** | None (All features mixed) | None (All features mixed) | VSN (Static and Temporal) |
| **Temporal Encoding** | GRU Cell | Multi-Head Attention | GRU + Multi-Head Attention |
| **Time Embedding** | Time2Vec concatenated | Time2Vec (Positional Encodings) | Time2Vec selected via VSN |
