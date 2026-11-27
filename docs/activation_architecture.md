# Original and modified architecture

The common prefix is unchanged. Only the two final-stage LarK blocks are modified
and fine-tuned; final normalization and the classifier train in every condition.
The following combined SE variant is a **candidate**, not an assumed winner.

```mermaid
flowchart LR
    I[RGB image: 224 × 224] --> P[Frozen stem, stages 1–3, downsampling]
    P --> C[Shared cache: 512 × 7 × 7]
    C --> L[Stage 4: two LarK blocks]
    L --> N[Global average pool and final LayerNorm]
    N --> Z[L2 normalization]
    Z --> H[Ten-class linear head]
```

```mermaid
flowchart TD
    subgraph O[Original LarK block]
        OI[Block input] --> OD[Dilated depthwise reparameterization block + BN]
        OD --> OS[SE: average pool → reduce channels → ReLU → expand → sigmoid]
        OD --> OM[Multiply by SE channel gate]
        OS --> OM
        OM --> OF[FFN expansion → GELU → GRN → projection + BN]
        OF --> OA[Residual add]
        OI --> OA
    end
    subgraph M[Combined SE candidate]
        MI[Block input] --> MD[Same depthwise block + BN]
        MD --> MS[SE: average pool → same reduction → SiLU → same expansion → hard-sigmoid]
        MD --> MM[Multiply by bounded SE channel gate]
        MS --> MM
        MM --> MF[Same FFN: expansion → GELU → GRN → projection + BN]
        MF --> MA[Same residual add]
        MI --> MA
    end
```

Layer scale and drop-path follow the official code and are not changed. In the
P checkpoint, the specified drop-path rate is zero. The checkpoint retains its
unfused training architecture during adaptation.

The single-change SE conditions replace just one of the highlighted functions.
The separate `ffn_silu` condition preserves original SE and changes only FFN
GELU→SiLU. All candidates have the same tensor dimensions and parameter count.
See [protocol](activation_study_protocol.md) and
[faculty explanation](faculty_activation_brief.md) for equations and limits.
