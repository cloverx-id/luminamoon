(function () {
  var MODULE_ORDER = [
    "packer",
    "sin3d",
    "hub",
    "dkd",
    "ranorm",
    "dyt",
    "swiglu",
    "moe",
    "qrope",
    "ddb",
    "lkv",
    "rafa",
    "tap",
    "twotier",
    "dgate",
    "slot",
    "rollout",
    "lce"
  ];

  var TRAIN_ORDER = [
    "tr_data",
    "tr_pack",
    "tr_model",
    "tr_loss",
    "tr_bwd",
    "tr_opt",
    "tr_moe",
    "tr_ckpt"
  ];

  var MODULES = {
    packer: {
      title: "SequencePacker",
      module: "luminamoon.data.packing",
      tier: "core",
      kicker: "Core · Data & Packing",
      inputShape: "Tokenized documents + optional loss_mask",
      outputShape: "TokenBatch(input_ids, labels, doc_ids, position_ids, is_continuation)",
      desc: "Packs variable-length documents into dense [B, S] batches and emits 2D position_ids for QRoPE, int32 doc_ids (and causal_doc_mask()) so attention layers isolate packed documents cleanly, and a lane-locked is_continuation mask for cross-chunk memory.",
      whenTitle: "Packing Modes",
      when: "Use mode='best_fit' for standard independent-chunk training to maximize token utilization. Use mode='continue' when training or extending long-context models with CausalMemoryTap so long documents stay locked to the same batch lane across sequential chunks.",
      notes: [
        "Pass batch.position_ids as offset=... to QRoPE so each document resets cleanly (or maintains global offsets in mode='continue').",
        "Pass batch.doc_ids to RaAttention for O(N) block-diagonal document isolation (or batch.causal_doc_mask() when targeting SDPA/Flex).",
        "Optional loss_mask ignores prompt or tool tokens in labels (-100) while keeping full causal attention over them."
      ],
      params: [
        { key: "mode = 'best_fit' | 'continue' | 'pad'", desc: "Bin packing for independent chunks; lane-locked continuation for cross-chunk memory." },
        { key: "position_mode = 'chunk_local' | 'global'", desc: "Reset positions per chunk or preserve monotonic offsets across chunks." },
        { key: "cont_token_id = None", desc: "Optional continuation marker token prepended on continuing lanes." }
      ],
      snippet: [
        "packer = SequencePacker(",
        "    batch_size=8,",
        "    seq_len=4096,",
        '    mode="continue",',
        '    position_mode="global",',
        ")",
        "packer.add_document(",
        "    tokens,",
        "    loss_mask=mask,",
        ")",
        "batch = packer.pop_ready_batches()[0]"
      ].join("\n")
    },
    sin3d: {
      title: "Sinusoidal3DEmbedding",
      module: "luminamoon.nn.position",
      tier: "optional",
      kicker: "Optional · 3D / Multimodal",
      inputShape: "(p_z, p_y, p_x) each [...]",
      outputShape: "[..., dim]  (even dim >= 6)",
      desc: "Encodes 3D (z, y, x) coordinate grids using log-spaced sinusoidal frequency bands, allocating frequency bands across the (z, y, x) axes.",
      whenTitle: "Optional Add-on",
      when: "Omit for standard 1D text models. Add before the backbone when encoding volumetric, video, or spatial coordinates.",
      notes: [
        "Requires an even width dim >= 6.",
        "Accepts an explicit dtype so outputs match BF16/FP16 embeddings directly."
      ],
      params: [
        { key: "dim", desc: "Output embedding width (even integer >= 6)." },
        { key: "theta = 10000.0", desc: "Base frequency period shared across axes." }
      ],
      snippet: [
        "pos3d = Sinusoidal3DEmbedding(",
        "    dim=512,",
        "    theta=10000.0,",
        ")",
        "coord = pos3d(",
        "    z, y, x,",
        "    dtype=tok_emb.dtype,",
        ")",
        "emb = tok_emb + coord"
      ].join("\n")
    },
    hub: {
      title: "OrthogonalHub",
      module: "luminamoon.nn.memory",
      tier: "optional",
      kicker: "Optional · Prefix Hub",
      inputShape: "batch_size B",
      outputShape: "[B, H, D]  (prepended → [B, H+S, D])",
      desc: "Produces H learned prefix hub tokens rotated by an SO(H) orthogonal matrix via a float32 Cayley transform Q = (I + S)^{-1}(I - S). Acts as a structured attention sink and global scratchpad.",
      whenTitle: "Optional Add-on",
      when: "Skip (hub_size=0) for a standard Transformer layout without prefix tokens. Enable when pairing with DistanceDecayBias to give distant tokens an un-decayed anchor.",
      notes: [
        "Cayley solve runs in float32 so BF16/FP16 training remains numerically stable.",
        "Keep use_context_gate=False for causal LMs unless context contains past/prompt tokens only.",
        "Slice [:, H:, :] after the backbone before computing token loss."
      ],
      params: [
        { key: "hub_size = 128, dim = 512", desc: "Prefix hub length H and model width D." },
        { key: "use_context_gate = False", desc: "Optional prefix-only context gate." }
      ],
      snippet: [
        "hub = OrthogonalHub(",
        "    hub_size=16,",
        "    dim=512,",
        "    use_context_gate=False,",
        ")",
        "h = torch.cat(",
        "    [hub(B), tok_emb],",
        "    dim=1,",
        ")",
        "# After backbone, slice off prefix",
        "x = h[:, 16:, :]"
      ].join("\n")
    },
    dkd: {
      title: "ReversibleDKDStack",
      module: "luminamoon.nn.blocks",
      tier: "core",
      kicker: "Core · Backbone",
      inputShape: "(q, p) each [B, L, D/2]",
      outputShape: "(q_next, p_next, kv_caches)",
      desc: "Volume-preserving Drift-Kick-Drift (Strang-split) backbone over split hidden halves (q, p). Each layer executes Norm → Drift 1 FFN → Position/Bias → Kick Attention → Drift 2 FFN, supporting selective analytic inverse recomputation.",
      whenTitle: "Recommended Default",
      when: "Core backbone for both standard and cross-chunk pipelines. Use selective_type='none' with compile_blocks=True for higher throughput, or selective_type='every' (every=4) to reduce activation VRAM.",
      notes: [
        "Per-layer factories kick_attn_fn, drift_ffn_fn, and norm_cls compose LatentKVAttention, periodic Global RaAttention, RaSwiGLU/RaMoE, and RaNorm/DynamicRaTanh in one stack.",
        "state_dict() keys remain identical between eager and compiled stacks.",
        "Whole-stack torch.compile engages automatically when no layer is reversible."
      ],
      params: [
        { key: "selective_type = 'none' | 'every' | 'all'", desc: "Selects which layers recompute activations analytically." },
        { key: "kick_attn_fn / drift_ffn_fn", desc: "Per-layer factories for hybrid attention or sparse MoE." },
        { key: "norm_cls = None", desc: "Defaults to RaNorm; pass DynamicRaTanh for norm-free layers." }
      ],
      snippet: [
        "stack = ReversibleDKDStack(",
        "    num_layers=16,",
        "    dim=1024,",
        "    num_heads=8,",
        '    selective_type="every",',
        "    every=4,",
        "    kick_attn_fn=hybrid_attn,",
        "    drift_ffn_fn=hybrid_ffn,",
        ")",
        "q, p = x.chunk(2, dim=-1)",
        "q, p, _ = stack(q, p)"
      ].join("\n")
    },
    ranorm: {
      title: "RaNorm",
      module: "luminamoon.nn.norm",
      tier: "core",
      kicker: "Core · Default Normalization",
      inputShape: "x [..., D]",
      outputShape: "out [..., D]",
      desc: "Rational L1-scale normalization normalizing by mean absolute magnitude rather than variance square-roots, eliminating per-element sqrt() while maintaining stable scaling in BF16/FP16.",
      whenTitle: "Default Normalization",
      when: "Core default across DKD blocks, QK-norm, memory modules, and pre-readout. Compare against DynamicRaTanh if testing reduction-free blocks.",
      notes: [
        "Backed by closed-form autograd and fused Triton/Rust-SIMD kernels.",
        "On Gaussian inputs, output variance is pi / 2 (~1.571), aligned with RaAttention's default ra_scale=0.0625."
      ],
      params: [
        { key: "normalized_shape, eps = 1e-6", desc: "Normalized width and numerical floor." },
        { key: "elementwise_affine = True, bias = False", desc: "Learnable scale weight and optional additive bias." }
      ],
      snippet: [
        "norm = RaNorm(",
        "    normalized_shape=512,",
        "    eps=1e-6,",
        "    bias=False,",
        ")",
        "y = norm(x)"
      ].join("\n")
    },
    dyt: {
      title: "DynamicRaTanh",
      module: "luminamoon.nn.dynamic_tanh",
      tier: "optional",
      kicker: "Optional · Norm-Free Layer",
      inputShape: "x [..., D]",
      outputShape: "weight * RaTanh(alpha * x + shift, b) + bias",
      desc: "Norm-free dynamic rational tanh drop-in replacement for RaNorm / LayerNorm. Applies a learnable scalar scale alpha, optional shift, rational RaTanh saturation, and affine weights with zero cross-feature reductions.",
      whenTitle: "Optional Drop-in",
      when: "Pass norm_cls=DynamicRaTanh to ReversibleDKDStack when exploring reduction-free Transformer layers for lower memory-bandwidth overhead.",
      notes: [
        "Eliminates mean, variance, and L1 reductions across the hidden dimension.",
        "Promotes integer inputs to float32 cleanly and rejects complex tensors."
      ],
      params: [
        { key: "alpha_init = 0.5, shift_init = 0.0", desc: "Initial learnable input scale and pre-activation shift." },
        { key: "learnable_shift = True, b = 1.0", desc: "Toggle shift parameter and rational saturation sharpness." }
      ],
      snippet: [
        "def make_norm(d):",
        "    return DynamicRaTanh(",
        "        d,",
        "        alpha_init=0.5,",
        "        learnable_shift=True,",
        "    )",
        "",
        "stack = ReversibleDKDStack(",
        "    num_layers=12,",
        "    dim=1024,",
        "    norm_cls=make_norm,",
        ")"
      ].join("\n")
    },
    swiglu: {
      title: "RaSwiGLU / RaGLU",
      module: "luminamoon.nn.activation",
      tier: "core",
      kicker: "Core · Default Drift FFN",
      inputShape: "x [B, L, D/2]",
      outputShape: "out [B, L, D/2]",
      desc: "Rational gated feed-forward layers replacing transcendental SiLU/sigmoid with low-degree rational gates. Serves as the default Drift 1 and Drift 2 FFN inside ReversibleDKDBlock.",
      whenTitle: "Default Dense FFN",
      when: "Core FFN for dense layers across all training regimes. Replace selected layers with RaMoE via drift_ffn_fn only when scaling sparse capacity.",
      notes: [
        "Uses closed-form analytic autograd and packed CPU/Triton kernels with zero exp() calls.",
        "Use RaSwiGLU for general LM layers; RaGLU when bounded gate outputs are desired."
      ],
      params: [
        { key: "in_features, hidden_features, out_features", desc: "Projection dimensions (width D/2 inside DKD blocks)." },
        { key: "b = 1.0, bias = False", desc: "Rational gate sharpness and optional linear bias." }
      ],
      snippet: [
        "ffn = RaSwiGLU(",
        "    in_features=512,",
        "    hidden_features=1408,",
        "    out_features=512,",
        "    bias=False,",
        ")",
        "y = ffn(p_normed)"
      ].join("\n")
    },
    moe: {
      title: "RaMoE",
      module: "luminamoon.nn.moe",
      tier: "optional",
      kicker: "Optional · Sparse MoE",
      inputShape: "x [B, L, D_ffn]",
      outputShape: "out [B, L, D_ffn]",
      desc: "Rational Mixture-of-Experts with packed 3D expert weights, optional always-on shared experts, Triton grouped GEMM, and opt-in Auxiliary-Loss-Free Load Balancing (ALF-LB) via a dynamic router bias.",
      whenTitle: "Optional Sparse Capacity",
      when: "Keep dense RaSwiGLU for compact models or baselines. Swap selected DKD layers to RaMoE via drift_ffn_fn when expanding parameter count at fixed active FLOPs.",
      notes: [
        "Pair loss_free_balance=True with router_gate='ra_sigmoid' to balance load without auxiliary loss interference.",
        "Set router_logit_bound (e.g., 8.0–12.0) when using ra_softmax to keep lagging experts inside compact support.",
        "Updates expert_bias automatically during eager training; under torch.compile or DDP, call update_expert_bias(counts) explicitly."
      ],
      params: [
        { key: "num_experts = 8, top_k = 2, num_shared_experts = 0", desc: "Routed experts, active top-k, and optional shared experts." },
        { key: "router_gate = 'ra_softmax' | 'ra_sigmoid'", desc: "Compact-support softmax or normalized rational sigmoid gate." },
        { key: "loss_free_balance = False, bias_update_speed = 1e-3", desc: "Opt-in ALF-LB dynamic per-expert routing bias." }
      ],
      snippet: [
        "moe = RaMoE(",
        "    in_features=512,",
        "    num_experts=8,",
        "    top_k=2,",
        "    num_shared_experts=1,",
        '    router_gate="ra_sigmoid",',
        "    loss_free_balance=True,",
        ")",
        "y = moe(x)",
        "# Eager training updates expert_bias automatically;",
        "# under torch.compile or DDP: moe.update_expert_bias(counts)"
      ].join("\n")
    },
    ddb: {
      title: "DistanceDecayBias",
      module: "luminamoon.nn.position",
      tier: "core",
      kicker: "Core · Local Recency Bias",
      inputShape: "(seq_len, num_all, device, dtype)",
      outputShape: "bias [1, num_heads, seq_len, num_all]",
      desc: "Per-head additive distance decay bias (-s · d in linear mode or -log(1 + s · d) in rational mode, clamped to [-10, 0]) with optional hub-token damping. Feeds LatentKVAttention only, leaving Global RaFA un-decayed.",
      whenTitle: "Default on LatentKV Layers",
      when: "Enabled by default on LatentKVAttention for smooth length extrapolation and recency bias. Omitted on periodic Global RaAttention layers.",
      notes: [
        "When learnable=False under attention_backend='ra' or 'flex', the bias is fused in SRAM with zero [N, N] allocation.",
        "When learnable=True, per-head slopes stay positive via softplus."
      ],
      params: [
        { key: "mode = 'linear' | 'rational'", desc: "Linear slope or slower logarithmic rational decay." },
        { key: "hub_size = 0, learnable = False", desc: "Prefix hub damping count and fixed vs learned slopes." }
      ],
      snippet: [
        "ddb = DistanceDecayBias(",
        "    num_heads=8,",
        "    hub_size=0,",
        '    mode="linear",',
        "    learnable=False,",
        ")"
      ].join("\n")
    },
    qrope: {
      title: "QRoPE",
      module: "luminamoon.nn.position",
      tier: "core",
      kicker: "Core · Positional Encoding",
      inputShape: "x [B, H, L, head_dim] + position_ids [B, L]",
      outputShape: "x_rot [B, H, L, head_dim]",
      desc: "Double-Quaternion Rotary Position Embedding applying Spin(4) left-right rotations on 4-element head blocks (head_dim % 4 == 0). Preserves L2 norms and relative inner products across both 1D and 2D packed position_ids.",
      whenTitle: "Shared Positional Encoding",
      when: "Core positional encoding shared by LatentKVAttention and Global RaAttention. Pass 2D batch.position_ids from SequencePacker whenever packing multiple documents or continuing chunks.",
      notes: [
        "Dispatches to Triton CUDA (analytic inverse backward), AVX2 / ARM64 NEON Rust SIMD on CPU, or PyTorch fallback.",
        "Supports scalar offset for incremental KV-cache decoding and 2D [B, L] positions for packed training."
      ],
      params: [
        { key: "head_dim = 32, max_seq_len = 4096", desc: "Head width divisible by 4 and initial table length." },
        { key: "offset = 0", desc: "Scalar decode offset, 1D [L], or per-batch 2D [B, L] position_ids tensor." }
      ],
      snippet: [
        "rope = QRoPE(",
        "    head_dim=64,",
        "    max_seq_len=8192,",
        ")",
        "q, k = rope.apply_qk(",
        "    q,",
        "    k,",
        "    offset=batch.position_ids,",
        ")"
      ].join("\n")
    },
    lkv: {
      title: "LatentKVAttention",
      module: "luminamoon.nn.attention",
      tier: "core",
      kicker: "Core · Default Attention Kick",
      inputShape: "x [B, L, D/2]",
      outputShape: "(out [B, L, D/2], cache)",
      desc: "Low-rank latent Key-Value attention with pre-transpose QK-RaNorm, QRoPE, DistanceDecayBias, and compact KV-cache decoding. Compresses keys and values through a shared latent bottleneck before head expansion.",
      whenTitle: "Default Kick Layer",
      when: "Primary attention block inside ReversibleDKDStack. Pair with periodic full-rank Global RaAttention (every 4–6 layers) so local KV compression combines with exact long-range retrieval.",
      notes: [
        "Fuses non-learnable distance decay and hub causal masking in SRAM under attention_backend='ra' or 'flex'.",
        "cache_mode='latent' stores compressed latent states during decoding."
      ],
      params: [
        { key: "kv_latent_dim", desc: "Shared low-rank bottleneck dimension for K and V." },
        { key: "attention_backend = 'auto' | 'ra' | 'sdpa' | 'flex'", desc: "Selects Triton Flash-RaAttention, SDPA, FlexAttention, or context default." },
        { key: "cache_mode = 'latent' | 'kv'", desc: "Compressed latent cache or materialized per-head KV cache." }
      ],
      snippet: [
        "attn = LatentKVAttention(",
        "    dim=512,",
        "    num_heads=8,",
        "    kv_latent_dim=128,",
        '    bias_mode="linear",',
        '    attention_backend="ra",',
        ")",
        "out, cache = attn(q_normed)"
      ].join("\n")
    },
    rafa: {
      title: "RaAttention (Global RaFA)",
      module: "luminamoon.nn.attention",
      tier: "core",
      kicker: "Recommended Hybrid · Every Nth Layer",
      inputShape: "x [B, L, D_attn] + doc_ids [B, L]",
      outputShape: "out [B, L, D_attn]",
      desc: "Full-rank Grouped-Query Rational Attention using compact-support ra_softmax (zero per-element exp/sqrt/tanh). Runs a Triton Flash-RaAttention kernel with GQA-grouped LPT CTA swizzling and SRAM-fused doc_ids isolation.",
      whenTitle: "Hybrid Backbone Role",
      when: "Recommended on periodic layers (e.g., every 4th layer via kick_attn_fn) without distance decay. Gives long-range token retrieval an un-attenuated path alongside LatentKVAttention.",
      notes: [
        "Enable qk_norm=True when training from scratch to keep logits comfortably inside ra_softmax support (1 / ra_scale = 16.0).",
        "Pass doc_ids=batch.doc_ids for O(N) packed-document isolation with zero mask allocation.",
        "LPT CTA swizzling balances causal workload across streaming multiprocessors."
      ],
      params: [
        { key: "num_heads = 8, num_kv_heads = None", desc: "Full MHA or GQA grouping (num_heads % num_kv_heads == 0)." },
        { key: "qk_norm = False, is_causal = False", desc: "Set both True for causal LM training (pre-attention QK-RaNorm and causal masking)." },
        { key: "ra_scale = 0.0625", desc: "Compact-support slope (horizon width 1 / ra_scale)." }
      ],
      snippet: [
        "global_attn = RaAttention(",
        "    dim=512,",
        "    num_heads=8,",
        "    num_kv_heads=2,",
        "    qk_norm=True,",
        "    is_causal=True,",
        ")",
        "out = global_attn(",
        "    x,",
        "    doc_ids=batch.doc_ids,",
        ")"
      ].join("\n")
    },
    tap: {
      title: "CausalMemoryTap",
      module: "luminamoon.nn.memory",
      tier: "stage2",
      kicker: "Cross-Chunk Memory · Recommended for continue",
      inputShape: "x [B, S, D], past_chunks [B, N, D], is_continuation [B]",
      outputShape: "x + gated_delta [B, S, D]",
      desc: "Cross-chunk causal memory module executing TwoTierMemory → DirectiveGate → SlotCrossAttention solely on past_chunks, then letting each token in x query the compressed slots via multi-head cross-attention through a zero-initialized fuse_proj.",
      whenTitle: "When to Enable (Cross-Chunk / mode='continue')",
      when: "Optional during short independent-chunk pretraining (past_chunks=None acts as a pass-through). Recommended whenever training or serving multi-chunk continuation with SequencePacker(mode='continue')—zero-init fuse_proj keeps step 0 an identity map, and is_continuation masks fresh lanes cleanly.",
      notes: [
        "Zero future-token leakage: keys and values depend only on past_chunks (verified by assert_causal_no_leak at atol=0.0).",
        "Per-token cross-attention gives each token content-addressed memory readout with O(D^2) fuse_proj parameters.",
        "Passing is_continuation=batch.is_continuation leaves non-continuing lanes untouched in forward and zero-gradient in backward."
      ],
      params: [
        { key: "max_l1 = 2, max_l2 = 4, num_terminals = 4, slots_per_terminal = 2", desc: "Two-tier retrieval and slot compression budget (M = T * K)." },
        { key: "memory_dropout = 0.15", desc: "Randomly drops past chunks during training to keep cold starts strong." },
        { key: "is_continuation = None", desc: "1D bool [B] lane mask from SequencePacker(mode='continue')." }
      ],
      snippet: [
        "tap = CausalMemoryTap(",
        "    dim=1024,",
        "    num_heads=8,",
        '    attention_backend="ra",',
        ")",
        "# Single-chunk: past_chunks=None -> identity",
        "# Cross-chunk (mode='continue'):",
        "h = tap(",
        "    h,",
        "    past_chunks,",
        "    is_continuation=batch.is_continuation,",
        ")"
      ].join("\n")
    },
    twotier: {
      title: "TwoTierMemory",
      module: "luminamoon.nn.memory",
      tier: "stage2",
      kicker: "Cross-Chunk Memory · Step 1 of CausalMemoryTap",
      inputShape: "past_chunks [B, N, D]",
      outputShape: "(l1 [B, <= max_l1, D], l2 [B, <= max_l2, D])",
      desc: "First step inside CausalMemoryTap. Combines leading fixed Tier-1 (L1) slots with query-gated Tier-2 (L2) slots scored via multi-head token-max cosine similarity and normalized LogSumExp across heads.",
      whenTitle: "Cross-Chunk Internal Stage",
      when: "Runs automatically inside CausalMemoryTap. When reusing a stored chunk bank across multiple steps, call encode_keys(past_chunks) once and pass cached_keys.",
      notes: [
        "Default query=None reads only trailing past chunks to prevent causal leakage.",
        "Supports soft-only warmup (use_topk=False) before enabling top-k selection."
      ],
      params: [
        { key: "max_l1 = 16, max_l2 = 32, num_heads = 4", desc: "Fixed Tier-1 budget, gated Tier-2 budget, and scoring heads." },
        { key: "use_topk = True, threshold = 0.0, temperature = 0.25", desc: "Top-k gating switch and sigmoid sharpness." }
      ],
      snippet: [
        "keys = tap.memory.encode_keys(",
        "    past_chunks,",
        ")",
        "l1, l2 = tap.memory(",
        "    past_chunks,",
        "    cached_keys=keys,",
        ")"
      ].join("\n")
    },
    dgate: {
      title: "DirectiveGate",
      module: "luminamoon.nn.memory",
      tier: "stage2",
      kicker: "Cross-Chunk Memory · Step 2 of CausalMemoryTap",
      inputShape: "cat(l1, l2) [B, N_mem, D]",
      outputShape: "mem_ctx [B, N_mem, D]",
      desc: "Second step inside CausalMemoryTap. Applies pre-norm cosine alignment gating (bounded to (0.25, 2.0)) and FiLM scale-and-shift modulation conditioned on recent past-chunk summaries.",
      whenTitle: "Cross-Chunk Internal Stage",
      when: "Runs immediately after TwoTierMemory to highlight relevant stored chunks and suppress stale context before slot compression.",
      notes: [
        "Applies RaNorm prior to FiLM so channel-wise scaling is preserved.",
        "Always pass past or prefix tokens only as directive_tokens in causal LMs."
      ],
      params: [
        { key: "dim, init_logit_scale = 4.0, eps = 1e-6", desc: "Feature width and initial cosine gate sharpness." }
      ],
      snippet: [
        "dgate = DirectiveGate(",
        "    dim=1024,",
        "    init_logit_scale=4.0,",
        ")",
        "chunks = torch.cat((l1, l2), dim=1)",
        "mem_ctx = dgate(chunks)"
      ].join("\n")
    },
    slot: {
      title: "SlotCrossAttention",
      module: "luminamoon.nn.attention",
      tier: "stage2",
      kicker: "Cross-Chunk Memory · Step 3 of CausalMemoryTap",
      inputShape: "(term_base [B, T, D], mem_ctx [B, N_mem, D])",
      outputShape: "slots [B, T·K, D]",
      desc: "Third step inside CausalMemoryTap. Compresses variable-length gated memory states into a fixed M = T · K slot bank using orthogonally initialized per-slot queries modulated by FiLM from terminal_base.",
      whenTitle: "Cross-Chunk Internal Stage",
      when: "Runs before per-token readout so the final cross-attention attends over a compact, fixed-size slot bank (O(S · M)) independent of history length.",
      notes: [
        "Orthogonal query initialization + FiLM reduces intra-terminal slot collapse.",
        "Empty context (N_mem = 0) returns zeros safely without NaNs."
      ],
      params: [
        { key: "num_terminals = 16, slots_per_terminal = 4", desc: "Total output slots M = T * K." },
        { key: "attention_backend = 'auto' | 'ra' | 'sdpa'", desc: "Attention backend shared with CausalMemoryTap." }
      ],
      snippet: [
        "slot_ca = SlotCrossAttention(",
        "    dim=1024,",
        "    num_heads=8,",
        "    num_terminals=4,",
        "    slots_per_terminal=2,",
        ")",
        "slots = slot_ca(term_base, mem_ctx)"
      ].join("\n")
    },
    rollout: {
      title: "ResidualRollout",
      module: "luminamoon.nn.blocks",
      tier: "optional",
      kicker: "Optional · Readout Refinement",
      inputShape: "x [B, S, D]",
      outputShape: "h [B, S, D]",
      desc: "Weight-tied iterative residual refinement block repeated for num_steps passes (h = RaNorm(h + ra_tanh(h W))) prior to final normalization and loss computation.",
      whenTitle: "Optional Pre-Head Refinement",
      when: "Skip for a lean standard Transformer head (route directly from backbone / CausalMemoryTap into RaNorm → LinearCrossEntropy). Enable with num_steps=2–4 for weight-tied pre-head refinement.",
      notes: [
        "Defaults to rational ra_tanh activation with zero transcendental calls.",
        "Adds a single shared D x D matrix regardless of num_steps."
      ],
      params: [
        { key: "num_steps = 2", desc: "Number of weight-tied refinement passes." },
        { key: "activation = 'ra_tanh' | 'tanh'", desc: "Rational tanh default or standard tanh." }
      ],
      snippet: [
        "rollout = ResidualRollout(",
        "    dim=1024,",
        "    num_steps=2,",
        '    activation="ra_tanh",',
        ")",
        "h = rollout(h)"
      ].join("\n")
    },
    lce: {
      title: "RaNorm → LinearCrossEntropy",
      module: "luminamoon.nn.loss",
      tier: "core",
      kicker: "Core · Readout & Loss",
      inputShape: "h [B, S, D], lm_head.weight [V, D], labels [B, S]",
      outputShape: "scalar loss  (or [B, S] with reduction='none')",
      desc: "Final RaNorm followed by chunked fused LinearCrossEntropy. Computes exact cross-entropy loss and gradients without materializing the full [B · S, V] logit matrix in VRAM, honoring ignore_index=-100 from SequencePacker.",
      whenTitle: "Recommended Default Head",
      when: "Core training loss across both standard and cross-chunk pipelines. Avoids peak logit-memory spikes on large vocabularies (32k–128k+) and long sequences.",
      notes: [
        "Works directly with weight-tied embedding tables (pass emb.weight).",
        "Supports label_smoothing, logit_scale, and torch.compile custom ops."
      ],
      params: [
        { key: "ignore_index = -100, reduction = 'mean'", desc: "Matches SequencePacker padding and loss_mask labels." },
        { key: "chunk_size = None, label_smoothing = 0.0", desc: "Auto-tuned token chunking for low peak VRAM." }
      ],
      snippet: [
        "h = final_norm(h)",
        "loss = linear_cross_entropy(",
        "    h,",
        "    lm_head.weight,",
        "    batch.labels,",
        "    ignore_index=-100,",
        ")"
      ].join("\n")
    },

    /* ===== TRAINING PIPELINE MODULES (Tab 2) ===== */
    tr_data: {
      title: "DataPipeline & QualityFilter",
      module: "luminamoon.data",
      tier: "core",
      kicker: "01 · Data Curation & Sharding",
      inputShape: "Raw JSONL / Parquet / iterable streams",
      outputShape: "Cleaned, filtered, deduplicated text stream",
      desc: "Rust-backed streaming curation pipeline combining multi-source weighted mixing, DDP rank/worker sharding, text normalization, FineWeb quality heuristics (with ASCII fast-path), exact/MinHash deduplication, and optional PII masking.",
      whenTitle: "Pre-Tokenization Stage",
      when: "Runs on CPU workers ahead of tokenization and packing. Supports deterministic shuffling via seed and shuffle_buffer.",
      notes: [
        "QualityFilter exposes FineWeb-style document heuristics with fast Rust ASCII scanning.",
        "Distributed rank and world_size are resolved automatically or passed explicitly."
      ],
      params: [
        { key: "clean = True, quality = 'fineweb' | QualityFilter", desc: "Built-in text cleaning and document quality heuristics." },
        { key: "dedup = 'exact' | 'minhash' | None", desc: "Stream deduplication before tokenization." },
        { key: "checkpoint = './data_ckpt'", desc: "Enables resumable stream coordinates via commit()." }
      ],
      snippet: [
        "pipe = DataPipeline(",
        "    source=corpus_iter,",
        "    tokenizer=tok,",
        "    batch_size=8,",
        "    seq_len=2048,",
        '    quality="fineweb",',
        '    dedup="exact",',
        '    packing="best_fit",',
        '    checkpoint="./ckpt/data",',
        ")"
      ].join("\n")
    },
    tr_pack: {
      title: "SequencePacker & TokenBatch",
      module: "luminamoon.data.packing",
      tier: "core",
      kicker: "02 · Packing & Batch Metadata",
      inputShape: "Tokenized documents (+ optional loss_mask)",
      outputShape: "TokenBatch on target GPU device",
      desc: "Packs documents into dense [B, S] tensors and emits input_ids, shifted labels (-100 on padding/boundaries/masked tokens), doc_ids (and causal_doc_mask() for attention isolation), 2D position_ids, and is_continuation (in mode='continue').",
      whenTitle: "Choosing Packing Mode",
      when: "Use packing='best_fit' for standard independent-chunk training, or packing='continue' with position_mode='global' when pairing with CausalMemoryTap.",
      notes: [
        "Call batch = batch.to(device, non_blocking=True) to move all tensors in one call.",
        "Use prefetch_batches > 0 in DataPipeline to overlap CPU packing with GPU compute."
      ],
      params: [
        { key: "packing = 'best_fit' | 'continue' | 'pad'", desc: "Selects bin packing or lane-locked chunk continuation." },
        { key: "position_mode = 'global' | 'chunk_local'", desc: "Controls QRoPE 2D position numbering across continued chunks." }
      ],
      snippet: [
        "for batch in pipe:",
        "    batch = batch.to(",
        "        device,",
        "        non_blocking=True,",
        "    )",
        "    # input_ids, labels, doc_ids,",
        "    # position_ids, is_continuation"
      ].join("\n")
    },
    tr_model: {
      title: "Model Forward",
      module: "luminamoon.nn + experimental.nn",
      tier: "core",
      kicker: "03 · Backbone & Cross-Chunk Memory",
      inputShape: "batch.input_ids (+ optional past_chunks, is_continuation)",
      outputShape: "hidden states h [B, S, D]",
      desc: "Runs Loomy in your chosen training precision: embeds input_ids, splits (q, p) through ReversibleDKDStack (mixing LatentKVAttention with periodic Global RaAttention), merges back to [B, S, D], and optionally applies CausalMemoryTap over past_chunks. Standalone QRoPE / RaAttention calls also accept batch.position_ids (as offset) and batch.doc_ids directly.",
      whenTitle: "Precision Choice",
      when: "Leave precision up to your training setup: run FP32, cast to BF16/FP16 paired with LuminaV(master_weights='none' | 'semi' | 'full'), or optionally wrap linear layers with luminamoon.experimental.nn.PrecisionWrapper.",
      notes: [
        "All luminamoon.nn layers (RaNorm, QRoPE, OrthogonalHub, LinearCrossEntropy) run cleanly across FP32, BF16, and FP16.",
        "LuminaV exposes master_weights='none' | 'semi' | 'full' so parameter precision stays configurable per run.",
        "Optional experimental wrap_scale_resilient(model, mode='auto' | 'fp16_e8m0') or PrecisionWrapper lives in luminamoon.experimental.nn (PrecisionWrapper exposes the wrapped model at model.module).",
        "Detach past_chunks (past_chunks = h_prev.detach()) between sequential chunks for truncated BPTT."
      ],
      params: [
        { key: "model.to(device)", desc: "Optionally specify your own dtype (e.g., float32, bfloat16, or float16)." },
        { key: "wrap_scale_resilient(model, mode='auto')", desc: "Optional experimental in-place E8M0 low-bit / FP16 wrapper (or PrecisionWrapper)." }
      ],
      snippet: [
        "model = Loomy(vocab_size=32000).to(device)",
        "# Precision is up to you (dtype, LuminaV master_weights,",
        "# or optional experimental wrap_scale_resilient / PrecisionWrapper):",
        '# model = wrap_scale_resilient(model, mode="auto")',
        "h = model(batch.input_ids)"
      ].join("\n")
    },
    tr_loss: {
      title: "LinearCrossEntropy",
      module: "luminamoon.nn.loss",
      tier: "core",
      kicker: "04 · Fused Chunked Loss",
      inputShape: "h [B, S, D], lm_head.weight [V, D], batch.labels [B, S]",
      outputShape: "scalar cross-entropy loss",
      desc: "Computes exact cross-entropy over large vocabularies in token chunks without allocating the full [B * S, V] logit matrix. Respects ignore_index=-100 from padding, document ends, and SFT loss_mask.",
      whenTitle: "Memory Savings",
      when: "Replaces F.cross_entropy(lm_head(h), labels) directly—eliminates the largest single activation spike during long-context LM training.",
      notes: [
        "Compatible with weight-tied embedding weights (pass tok_emb.weight).",
        "Works cleanly inside gradient accumulation loops (divide loss by accum_steps)."
      ],
      params: [
        { key: "ignore_index = -100", desc: "Skips masked prompt/tool/pad positions automatically." },
        { key: "chunk_size = None", desc: "Auto-selects token tile size for low peak VRAM." }
      ],
      snippet: [
        "loss = linear_cross_entropy(",
        "    h,",
        "    model.lm_head.weight,",
        "    batch.labels,",
        "    ignore_index=-100,",
        ")",
        "loss = loss / accum_steps"
      ].join("\n")
    },
    tr_bwd: {
      title: "Backward Pass",
      module: "torch.autograd + luminamoon.optimizer",
      tier: "core",
      kicker: "05 · Autograd & Activation Savings",
      inputShape: "scalar loss",
      outputShape: "accumulated parameter gradients",
      desc: "Backpropagates gradients through LinearCrossEntropy and the DKD backbone. Layers marked reversible=True analytically reconstruct (q, p) during backward instead of retaining intermediate activations.",
      whenTitle: "No External Grad Clipping Needed (With LuminaV)",
      when: "LuminaV applies cautious updates and trust-region bounding internally, so external clip_grad_norm_ is not required. If you swap in another optimizer (such as AdamW), adding clip_grad_norm_ before step() may still be helpful. Optionally use attach_in_backward to step and free gradients layer-by-layer.",
      notes: [
        "LuminaV's built-in trust-region bound controls update norms directly; external clip_grad_norm_ is only needed when using other optimizers (e.g., AdamW).",
        "Use attach_in_backward(opt) (or opt.attach_in_backward()) when peak gradient memory is tight.",
        "For DDP with CausalMemoryTap, keep parameter participation uniform across ranks."
      ],
      params: [
        { key: "loss.backward()", desc: "Standard autograd plus analytic recomputation on reversible DKD layers." },
        { key: "attach_in_backward(opt)", desc: "Optional memory-saving hook stepping parameters during backward." }
      ],
      snippet: [
        "loss.backward()",
        "# LuminaV does not need clip_grad_norm_ (built-in trust bound).",
        "# If using another optimizer (e.g. AdamW), you may want:",
        "# torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)"
      ].join("\n")
    },
    tr_opt: {
      title: "LuminaV Optimizer & AutoTune",
      module: "luminamoon.optimizer",
      tier: "core",
      kicker: "06 · Cautious Trust-Bounded Optimization",
      inputShape: "model.parameters() + gradients",
      outputShape: "updated weights + trust-bounded states",
      desc: "Cautious trust-bounded adaptive optimizer with Rust/Triton fused execution, configurable master_weights ('none' | 'semi' | 'full'), stochastic rounding, built-in update bounding, and AutoTune profiling.",
      whenTitle: "Optimizer & Precision Setup",
      when: "Drop-in replacement for AdamW with built-in trust-region bounding (no external clip_grad_norm_ needed). Configure master_weights or AutoTune(model) to match your chosen model dtype and VRAM budget.",
      notes: [
        "Built-in trust-region bounding (bound=True) replaces external gradient norm clipping.",
        "master_weights='none' | 'semi' | 'full' lets the trainer choose precision vs. memory trade-offs.",
        "Always clear gradients with opt.zero_grad(set_to_none=True) after stepping."
      ],
      params: [
        { key: "lr, weight_decay", desc: "Learning rate and decoupled (or cautious) weight decay." },
        { key: "master_weights = 'none' | 'semi' | 'full'", desc: "Configurable master weight precision for low-precision training." },
        { key: "buffer = 2, bound = True", desc: "State buffer mode and built-in trust-region update bounding." },
        { key: "tuning = AutoTune(model)", desc: "Optional hardware- and profile-aware configuration." }
      ],
      snippet: [
        "tuning = AutoTune(model)",
        "opt = LuminaV(",
        "    model.parameters(),",
        "    lr=3e-4,",
        "    weight_decay=0.1,",
        '    master_weights="semi",',
        "    tuning=tuning,",
        ")",
        "opt.step()",
        "opt.zero_grad(set_to_none=True)"
      ].join("\n")
    },
    tr_moe: {
      title: "RaMoE ALF-LB Bias Sync",
      module: "luminamoon.nn.moe",
      tier: "optional",
      kicker: "07 · Optional · Sparse MoE Balance",
      inputShape: "per-expert token counts [num_experts]",
      outputShape: "updated expert_bias buffer",
      desc: "Auxiliary-Loss-Free Load Balancing (ALF-LB) nudges per-expert routing bias from per-expert token counts—keeping expert utilization balanced without adding an interfering auxiliary loss term.",
      whenTitle: "When Using RaMoE(loss_free_balance=True)",
      when: "Optional. Skip for dense models. In eager training, RaMoE updates expert_bias automatically during forward(). Under torch.compile or DDP, call mod.update_expert_bias(counts) explicitly with your synced per-expert counts.",
      notes: [
        "Uses a non-trainable float32 buffer so it never perturbs gradient norms or weight decay.",
        "Automatic during eager training; pass explicit counts to update_expert_bias(counts) under torch.compile or DDP."
      ],
      params: [
        { key: "loss_free_balance = True", desc: "Enables dynamic routing bias tracking (automatic in eager training)." },
        { key: "update_expert_bias(counts)", desc: "Manual/DDP bias update from a [num_experts] token-count tensor." }
      ],
      snippet: [
        "# Eager training updates expert_bias automatically in forward().",
        "# Under torch.compile or DDP, pass synced counts explicitly:",
        "moe_layer.update_expert_bias(synced_counts)"
      ].join("\n")
    },
    tr_ckpt: {
      title: "Checkpoint & Resumable Commit",
      module: "luminamoon.data + torch",
      tier: "core",
      kicker: "08 · Fault-Tolerant Checkpointing",
      inputShape: "model, optimizer, DataPipeline stream state",
      outputShape: "atomic checkpoint + committed stream offset",
      desc: "Saves model weights, LuminaV optimizer state, and DataPipeline stream coordinates so interrupted runs resume from the last committed stream coordinate without duplicating already committed samples.",
      whenTitle: "Checkpoint Rhythm",
      when: "Commit DataPipeline coordinates right after writing model/optimizer checkpoints so data state and weights stay strictly synchronized.",
      notes: [
        "DataPipeline.state_dict() can be embedded directly inside torch.save(...) or persisted via pipe.commit().",
        "ReversibleDKDStack state_dict() keys remain identical across eager and compiled runs."
      ],
      params: [
        { key: "pipe.commit()", desc: "Atomically flushes current stream coordinates to checkpoint path." },
        { key: "pipe.state_dict() / load_state_dict()", desc: "Embeds exact data cursor inside PyTorch checkpoints." }
      ],
      snippet: [
        "torch.save(",
        "    {",
        '        "model": model.state_dict(),',
        '        "opt": opt.state_dict(),',
        '        "data": pipe.state_dict(),',
        '        "step": step,',
        "    },",
        '    "ckpt/latest.pt",',
        ")",
        "pipe.commit()"
      ].join("\n")
    }
  };

  var RECIPES = {
    full: {
      file: "train_loomy_full.py",
      summary: "Complete end-to-end Loomy pipeline combining the core and optional v2.0 pipeline modules: DataPipeline (FineWeb + exact dedup + continue packing), OrthogonalHub, optional Sinusoidal3DEmbedding, ReversibleDKDStack (LatentKVAttention + QRoPE + DistanceDecayBias + periodic Global RaAttention + dense RaSwiGLU / sparse RaMoE ALF-LB), CausalMemoryTap, ResidualRollout, LinearCrossEntropy, and AutoTune + LuminaV.",
      code: [
        "import torch",
        "import torch.nn as nn",
        "from luminamoon.data import DataPipeline",
        "from luminamoon.nn import (",
        "    CausalMemoryTap,",
        "    DynamicRaTanh,",
        "    OrthogonalHub,",
        "    RaAttention,",
        "    RaMoE,",
        "    RaNorm,",
        "    ResidualRollout,",
        "    ReversibleDKDStack,",
        "    Sinusoidal3DEmbedding,",
        "    linear_cross_entropy,",
        ")",
        "from luminamoon.optimizer import AutoTune, LuminaV",
        "# Optional experimental wrapper (e.g. FP16 E8M0 / low-bit):",
        "# from luminamoon.experimental.nn import wrap_scale_resilient",
        "",
        "",
        "class Loomy(nn.Module):",
        "    def __init__(self, vocab_size, dim=1024, num_layers=16, hub_size=16):",
        "        super().__init__()",
        "        half_dim = dim // 2",
        "        self.hub_size = hub_size",
        "        self.tok_emb = nn.Embedding(vocab_size, dim)",
        "        self.hub = OrthogonalHub(hub_size=hub_size, dim=dim)",
        "        self.pos_3d = Sinusoidal3DEmbedding(dim)",
        "",
        "        # LatentKVAttention + QRoPE + DistanceDecayBias by default,",
        "        # periodic Global RaAttention, and RaSwiGLU / RaMoE ALF-LB",
        "        self.stack = ReversibleDKDStack(",
        "            num_layers=num_layers,",
        "            dim=dim,",
        "            num_heads=8,",
        "            hub_size=hub_size,",
        '            selective_type="every",',
        "            every=4,",
        '            bias_mode="linear",',
        '            attention_backend="ra",',
        "            norm_cls=RaNorm,  # or DynamicRaTanh for norm-free",
        "            kick_attn_fn=lambda i: (",
        "                RaAttention(",
        "                    dim=half_dim,",
        "                    num_heads=8,",
        "                    num_kv_heads=2,",
        "                    qk_norm=True,",
        "                    is_causal=True,",
        "                )",
        "                if (i + 1) % 4 == 0",
        "                else None",
        "            ),",
        "            drift_ffn_fn=lambda i: (",
        "                RaMoE(",
        "                    in_features=half_dim,",
        "                    num_experts=8,",
        "                    top_k=2,",
        "                    num_shared_experts=1,",
        '                    router_gate="ra_sigmoid",',
        "                    loss_free_balance=True,",
        "                    bias_update_speed=1e-3,",
        "                )",
        "                if i % 2 == 1",
        "                else None",
        "            ),",
        "        )",
        "",
        "        # TwoTierMemory -> DirectiveGate -> SlotCrossAttention -> readout",
        "        self.memory_tap = CausalMemoryTap(",
        "            dim=dim,",
        "            num_heads=8,",
        '            attention_backend="ra",',
        "        )",
        "        self.rollout = ResidualRollout(",
        "            dim=dim,",
        "            num_steps=2,",
        '            activation="ra_tanh",',
        "        )",
        "        self.final_norm = RaNorm(dim)",
        "        self.lm_head = nn.Linear(dim, vocab_size, bias=False)",
        "        self.lm_head.weight = self.tok_emb.weight",
        "",
        "    def forward(",
        "        self,",
        "        input_ids,",
        "        past_chunks=None,",
        "        is_continuation=None,",
        "        coords_3d=None,",
        "    ):",
        "        x = self.tok_emb(input_ids)",
        "        if coords_3d is not None:",
        "            x = x + self.pos_3d(*coords_3d, dtype=x.dtype)",
        "        hub = self.hub(batch_size=input_ids.size(0))",
        "        q, p = torch.cat((hub, x), dim=1).chunk(2, dim=-1)",
        "        q, p, _ = self.stack(q, p)",
        "        h = torch.cat((q, p), dim=-1)[:, self.hub_size :, :]",
        "        h = self.memory_tap(",
        "            h,",
        "            past_chunks,",
        "            is_continuation=is_continuation,",
        "        )",
        "        h = self.rollout(h)",
        "        return self.final_norm(h), h",
        "",
        "",
        "# 1. Streaming data pipeline (curate -> dedup -> continue pack)",
        "pipe = DataPipeline(",
        "    source=corpus_iter,",
        "    tokenizer=tokenizer,",
        "    batch_size=8,",
        "    seq_len=4096,",
        '    quality="fineweb",',
        '    dedup="exact",',
        '    packing="continue",',
        '    position_mode="global",',
        '    checkpoint="./ckpt/data",',
        ")",
        "",
        "# 2. Model & LuminaV (choose your own dtype / master_weights / wrap_scale_resilient)",
        'device = torch.device("cuda")',
        "model = Loomy(vocab_size=32000).to(device)",
        '# model = wrap_scale_resilient(model, mode="auto")',
        "tuning = AutoTune(model)",
        "opt = LuminaV(",
        "    model.parameters(),",
        "    tuning=tuning,",
        '    # master_weights="semi",  # "none" | "semi" | "full"',
        ")",
        "",
        "# 3. Training loop",
        "past_chunks = None",
        "for step, batch in enumerate(pipe):",
        "    batch = batch.to(device, non_blocking=True)",
        "    h_norm, h_raw = model(",
        "        batch.input_ids,",
        "        past_chunks=past_chunks,",
        "        is_continuation=batch.is_continuation,",
        "    )",
        "    loss = linear_cross_entropy(",
        "        h_norm,",
        "        model.lm_head.weight,",
        "        batch.labels,",
        "        ignore_index=-100,",
        "    )",
        "",
        "    loss.backward()",
        "    # LuminaV does not require clip_grad_norm_ (built-in trust bound).",
        "    # If you use another optimizer (e.g. AdamW), you may still need it.",
        "    opt.step()",
        "    opt.zero_grad(set_to_none=True)",
        "",
        "    # Note: RaMoE ALF-LB updates expert_bias automatically in eager",
        "    # training (for DDP / torch.compile, call mod.update_expert_bias(counts)).",
        "    past_chunks = h_raw[:, -16:, :].detach()",
        "",
        "    if (step + 1) % 500 == 0:",
        "        torch.save(",
        "            {",
        '                "model": model.state_dict(),',
        '                "opt": opt.state_dict(),',
        '                "data": pipe.state_dict(),',
        "            },",
        '            "ckpt/latest.pt",',
        "        )",
        "        pipe.commit()"
      ].join("\n")
    },
    standard: {
      file: "train_loomy_standard.py",
      summary: "Minimal single-chunk training loop combining DataPipeline (best_fit packing + FineWeb filter), a dense hybrid Loomy backbone (ReversibleDKDStack + periodic Global RaAttention), chunked LinearCrossEntropy, and LuminaV.",
      code: [
        "import torch",
        "import torch.nn as nn",
        "from luminamoon.data import DataPipeline",
        "from luminamoon.nn import (",
        "    RaAttention,",
        "    RaNorm,",
        "    ReversibleDKDStack,",
        "    linear_cross_entropy,",
        ")",
        "from luminamoon.optimizer import LuminaV",
        "# Optional experimental wrapper (e.g. FP16 E8M0 / low-bit):",
        "# from luminamoon.experimental.nn import wrap_scale_resilient",
        "",
        "",
        "class Loomy(nn.Module):",
        "    def __init__(self, vocab_size, dim=1024, num_layers=16):",
        "        super().__init__()",
        "        self.tok_emb = nn.Embedding(vocab_size, dim)",
        "        self.stack = ReversibleDKDStack(",
        "            num_layers=num_layers,",
        "            dim=dim,",
        "            num_heads=8,",
        '            selective_type="every",',
        "            every=4,",
        '            attention_backend="ra",',
        "            kick_attn_fn=lambda i: (",
        "                RaAttention(",
        "                    dim=dim // 2,",
        "                    num_heads=8,",
        "                    num_kv_heads=2,",
        "                    qk_norm=True,",
        "                    is_causal=True,",
        "                )",
        "                if (i + 1) % 4 == 0",
        "                else None",
        "            ),",
        "        )",
        "        self.final_norm = RaNorm(dim)",
        "        self.lm_head = nn.Linear(dim, vocab_size, bias=False)",
        "        self.lm_head.weight = self.tok_emb.weight",
        "",
        "    def forward(self, input_ids):",
        "        x = self.tok_emb(input_ids)",
        "        q, p = x.chunk(2, dim=-1)",
        "        q, p, _ = self.stack(q, p)",
        "        h = torch.cat((q, p), dim=-1)",
        "        return self.final_norm(h)",
        "",
        "",
        "# 1. Data pipeline (clean -> quality -> dedup -> best_fit pack)",
        "pipe = DataPipeline(",
        "    source=corpus_iter,",
        "    tokenizer=tokenizer,",
        "    batch_size=8,",
        "    seq_len=2048,",
        '    quality="fineweb",',
        '    dedup="exact",',
        '    packing="best_fit",',
        '    checkpoint="./ckpt/data",',
        ")",
        "",
        "# 2. Loomy + LuminaV (choose your own dtype / master_weights)",
        'device = torch.device("cuda")',
        "model = Loomy(vocab_size=32000).to(device)",
        '# model = wrap_scale_resilient(model, mode="auto")',
        "opt = LuminaV(",
        "    model.parameters(),",
        "    lr=3e-4,",
        "    weight_decay=0.1,",
        '    # master_weights="semi",',
        ")",
        "",
        "# 3. Training loop",
        "for step, batch in enumerate(pipe):",
        "    batch = batch.to(device, non_blocking=True)",
        "    h = model(batch.input_ids)",
        "    loss = linear_cross_entropy(",
        "        h,",
        "        model.lm_head.weight,",
        "        batch.labels,",
        "        ignore_index=-100,",
        "    )",
        "",
        "    loss.backward()",
        "    # LuminaV does not require clip_grad_norm_; other optimizers (e.g. AdamW) may need it.",
        "    opt.step()",
        "    opt.zero_grad(set_to_none=True)",
        "",
        "    if (step + 1) % 500 == 0:",
        "        pipe.commit()"
      ].join("\n")
    },
    continue_mem: {
      file: "train_loomy_cross_chunk.py",
      summary: "Long-context continuation loop pairing DataPipeline(packing='continue', position_mode='global') with Loomy + CausalMemoryTap gated per lane via batch.is_continuation.",
      code: [
        "import torch",
        "import torch.nn as nn",
        "from luminamoon.data import DataPipeline",
        "from luminamoon.nn import (",
        "    CausalMemoryTap,",
        "    RaNorm,",
        "    ReversibleDKDStack,",
        "    linear_cross_entropy,",
        ")",
        "from luminamoon.optimizer import LuminaV",
        "",
        "",
        "class Loomy(nn.Module):",
        "    def __init__(self, vocab_size, dim=1024, num_layers=16):",
        "        super().__init__()",
        "        self.tok_emb = nn.Embedding(vocab_size, dim)",
        "        self.stack = ReversibleDKDStack(",
        "            num_layers=num_layers,",
        "            dim=dim,",
        "            num_heads=8,",
        '            selective_type="every",',
        "            every=4,",
        '            attention_backend="ra",',
        "        )",
        "        # Zero-init fuse_proj keeps step 0 an identity map",
        "        self.memory_tap = CausalMemoryTap(",
        "            dim=dim,",
        "            num_heads=8,",
        '            attention_backend="ra",',
        "        )",
        "        self.final_norm = RaNorm(dim)",
        "        self.lm_head = nn.Linear(dim, vocab_size, bias=False)",
        "",
        "    def forward(self, input_ids, past_chunks=None, is_continuation=None):",
        "        x = self.tok_emb(input_ids)",
        "        q, p = x.chunk(2, dim=-1)",
        "        q, p, _ = self.stack(q, p)",
        "        h = torch.cat((q, p), dim=-1)",
        "        h = self.memory_tap(",
        "            h,",
        "            past_chunks,",
        "            is_continuation=is_continuation,",
        "        )",
        "        return self.final_norm(h), h",
        "",
        "",
        "# Lane-locked continuation packing",
        "pipe = DataPipeline(",
        "    source=long_doc_iter,",
        "    tokenizer=tokenizer,",
        "    batch_size=8,",
        "    seq_len=4096,",
        '    packing="continue",',
        '    position_mode="global",',
        ")",
        "",
        'device = torch.device("cuda")',
        "model = Loomy(vocab_size=32000).to(device)",
        "opt = LuminaV(model.parameters(), lr=1e-4, weight_decay=0.1)",
        "",
        "past_chunks = None",
        "for batch in pipe:",
        "    batch = batch.to(device, non_blocking=True)",
        "    h_norm, h_raw = model(",
        "        batch.input_ids,",
        "        past_chunks=past_chunks,",
        "        is_continuation=batch.is_continuation,",
        "    )",
        "    loss = linear_cross_entropy(",
        "        h_norm,",
        "        model.lm_head.weight,",
        "        batch.labels,",
        "        ignore_index=-100,",
        "    )",
        "",
        "    loss.backward()",
        "    # LuminaV does not require clip_grad_norm_; other optimizers (e.g. AdamW) may need it.",
        "    opt.step()",
        "    opt.zero_grad(set_to_none=True)",
        "",
        "    # Store detached trailing summaries for the next chunk",
        "    past_chunks = h_raw[:, -16:, :].detach()"
      ].join("\n")
    },
    moe_alflb: {
      file: "train_loomy_ramoe_alflb.py",
      summary: "Sparse Mixture-of-Experts recipe inserting RaMoE (ALF-LB + ra_sigmoid routing) into Loomy's ReversibleDKDStack with AutoTune + LuminaV.",
      code: [
        "import torch",
        "from luminamoon.nn import RaMoE, ReversibleDKDStack",
        "from luminamoon.optimizer import AutoTune, LuminaV",
        "",
        "",
        "def make_drift_ffn(layer_idx, half_dim):",
        "    # Use sparse RaMoE on every odd layer, dense RaSwiGLU on even",
        "    if layer_idx % 2 == 1:",
        "        return RaMoE(",
        "            in_features=half_dim,",
        "            num_experts=8,",
        "            top_k=2,",
        "            num_shared_experts=1,",
        '            router_gate="ra_sigmoid",',
        "            loss_free_balance=True,",
        "            bias_update_speed=1e-3,",
        "        )",
        "    return None",
        "",
        "",
        'device = torch.device("cuda")',
        "dim = 1024",
        "stack = ReversibleDKDStack(",
        "    num_layers=16,",
        "    dim=dim,",
        "    num_heads=8,",
        "    drift_ffn_fn=lambda i: make_drift_ffn(i, dim // 2),",
        ").to(device)",
        "",
        "# AutoTune profiles model size and hardware automatically",
        "tuning = AutoTune(stack)",
        "opt = LuminaV(stack.parameters(), tuning=tuning)",
        "",
        "# Inside each training step:",
        "# loss.backward()",
        "# (LuminaV does not require clip_grad_norm_; other optimizers like AdamW may need it)",
        "# opt.step()",
        "# opt.zero_grad(set_to_none=True)",
        "#",
        "# RaMoE updates expert_bias automatically during eager forward().",
        "# Under torch.compile or DDP, pass synced counts explicitly:",
        "# moe_layer.update_expert_bias(synced_counts)"
      ].join("\n")
    }
  };

  var PY_KEYWORDS = {
    class: 1,
    def: 1,
    return: 1,
    from: 1,
    import: 1,
    as: 1,
    if: 1,
    else: 1,
    elif: 1,
    for: 1,
    in: 1,
    with: 1,
    lambda: 1,
    True: 1,
    False: 1,
    None: 1,
    and: 1,
    or: 1,
    not: 1,
    super: 1
  };

  var PY_TOKEN_RE =
    /(#[^\n]*)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|\b(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\b|\b([A-Za-z_][A-Za-z0-9_]*)\b|([=+\-*/:,()[\]{}.%]+)/g;

  function renderHighlightedCode(container, src) {
    if (!container) return;
    while (container.firstChild) container.removeChild(container.firstChild);
    if (!src) return;

    var lastIdx = 0;
    PY_TOKEN_RE.lastIndex = 0;
    var match;
    while ((match = PY_TOKEN_RE.exec(src)) !== null) {
      if (match.index > lastIdx) {
        container.appendChild(document.createTextNode(src.slice(lastIdx, match.index)));
      }
      var token = match[0];
      var cls = null;
      if (match[1]) {
        cls = "nn-tok-cm";
      } else if (match[2]) {
        cls = "nn-tok-str";
      } else if (match[3]) {
        cls = "nn-tok-num";
      } else if (match[4]) {
        var nextChar = src.charAt(PY_TOKEN_RE.lastIndex);
        if (PY_KEYWORDS[token]) {
          cls = "nn-tok-kw";
        } else if (/^[A-Z][A-Za-z0-9_]*$/.test(token) && token.length > 1) {
          cls = "nn-tok-cls";
        } else if (nextChar === "(") {
          cls = "nn-tok-fn";
        } else if (nextChar === "=" && src.charAt(PY_TOKEN_RE.lastIndex + 1) !== "=") {
          cls = "nn-tok-arg";
        }
      } else if (match[5]) {
        cls = "nn-tok-op";
      }

      if (cls) {
        var span = document.createElement("span");
        span.className = cls;
        span.textContent = token;
        container.appendChild(span);
      } else {
        container.appendChild(document.createTextNode(token));
      }
      lastIdx = PY_TOKEN_RE.lastIndex;
    }
    if (lastIdx < src.length) {
      container.appendChild(document.createTextNode(src.slice(lastIdx)));
    }
  }

  function bindWorkbench(root, orderList) {
    var stageLayout = root.querySelector("[data-stage-layout]");
    if (!stageLayout) return null;
    var svg = root.querySelector("[data-pipeline-svg]");
    var nodes = root.querySelectorAll("[data-mod]");
    var drawer = root.querySelector("[data-drawer]");
    var insKicker = root.querySelector('[data-ins="kicker"]');
    var insTitle = root.querySelector('[data-ins="title"]');
    var insMod = root.querySelector('[data-ins="module"]');
    var insIn = root.querySelector('[data-ins="in"]');
    var insOut = root.querySelector('[data-ins="out"]');
    var insDesc = root.querySelector('[data-ins="desc"]');
    var insWhenTitle = root.querySelector('[data-ins="when-title"]');
    var insWhen = root.querySelector('[data-ins="when"]');
    var insNotes = root.querySelector('[data-ins="notes"]');
    var insParams = root.querySelector('[data-ins="params"]');
    var insSnippet = root.querySelector('[data-ins="snippet"]');
    var insCount = root.querySelector('[data-ins="count"]');
    var prevBtn = root.querySelector("[data-ins-prev]");
    var nextBtn = root.querySelector("[data-ins-next]");
    var closeBtn = root.querySelector("[data-ins-close]");
    var copyBtn = root.querySelector("[data-ins-copy]");

    var activeMod = null;
    var activeSnippetText = "";
    var copyTimer = null;

    function closeDrawer() {
      activeMod = null;
      stageLayout.setAttribute("data-drawer-open", "false");
      if (drawer) drawer.setAttribute("aria-hidden", "true");
      nodes.forEach(function (node) {
        node.classList.remove("is-selected");
        node.setAttribute("aria-pressed", "false");
      });
    }

    function renderList(container, items) {
      if (!container) return;
      while (container.firstChild) container.removeChild(container.firstChild);
      items.forEach(function (text) {
        var li = document.createElement("li");
        li.textContent = text;
        container.appendChild(li);
      });
    }

    function renderParams(container, params) {
      if (!container) return;
      while (container.firstChild) container.removeChild(container.firstChild);
      params.forEach(function (p) {
        var row = document.createElement("div");
        row.className = "nn-param-item";
        var name = document.createElement("code");
        name.className = "nn-param-name";
        name.textContent = p.key;
        var desc = document.createElement("span");
        desc.className = "nn-param-desc";
        desc.textContent = p.desc;
        row.appendChild(name);
        row.appendChild(desc);
        container.appendChild(row);
      });
    }

    function selectModule(modId) {
      var info = MODULES[modId];
      if (!info) return;
      activeMod = modId;
      activeSnippetText = info.snippet || "";
      stageLayout.setAttribute("data-drawer-open", "true");
      if (drawer) {
        drawer.setAttribute("data-active-tier", info.tier);
        drawer.setAttribute("aria-hidden", "false");
      }
      nodes.forEach(function (node) {
        var selected = node.getAttribute("data-mod") === modId;
        node.classList.toggle("is-selected", selected);
        node.setAttribute("aria-pressed", selected ? "true" : "false");
      });
      if (insKicker) insKicker.textContent = info.kicker;
      if (insTitle) insTitle.textContent = info.title;
      if (insMod) insMod.textContent = info.module;
      if (insIn) insIn.textContent = info.inputShape;
      if (insOut) insOut.textContent = info.outputShape;
      if (insDesc) insDesc.textContent = info.desc;
      if (insWhenTitle) insWhenTitle.textContent = info.whenTitle;
      if (insWhen) insWhen.textContent = info.when;
      renderList(insNotes, info.notes || []);
      renderParams(insParams, info.params || []);
      renderHighlightedCode(insSnippet, activeSnippetText);
      if (insCount) {
        var idx = orderList.indexOf(modId);
        insCount.textContent = (idx >= 0 ? idx + 1 : 1) + " / " + orderList.length;
      }
      if (copyBtn) copyBtn.textContent = "Copy";
    }

    function stepModule(delta) {
      var idx = activeMod ? orderList.indexOf(activeMod) : 0;
      if (idx < 0) idx = 0;
      var nextIdx = (idx + delta + orderList.length) % orderList.length;
      selectModule(orderList[nextIdx]);
    }

    nodes.forEach(function (node) {
      node.addEventListener("click", function (ev) {
        ev.stopPropagation();
        var modId = node.getAttribute("data-mod");
        if (activeMod === modId) {
          closeDrawer();
        } else {
          selectModule(modId);
        }
      });
      node.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          selectModule(node.getAttribute("data-mod"));
        }
      });
    });

    if (svg) {
      svg.addEventListener("click", function () {
        if (activeMod) closeDrawer();
      });
    }
    if (prevBtn) prevBtn.addEventListener("click", function () { stepModule(-1); });
    if (nextBtn) nextBtn.addEventListener("click", function () { stepModule(1); });
    if (closeBtn) closeBtn.addEventListener("click", closeDrawer);
    if (copyBtn) {
      copyBtn.addEventListener("click", function () {
        if (!activeSnippetText || !navigator.clipboard) return;
        navigator.clipboard.writeText(activeSnippetText).then(function () {
          copyBtn.textContent = "Copied";
          if (copyTimer) clearTimeout(copyTimer);
          copyTimer = setTimeout(function () { copyBtn.textContent = "Copy"; }, 1500);
        });
      });
    }

    closeDrawer();
    return {
      svg: svg,
      close: closeDrawer,
      select: selectModule,
      isOpen: function () { return activeMod !== null; }
    };
  }

  function initNnArch() {
    var shells = document.querySelectorAll("[data-nn-arch]");
    shells.forEach(function (shell) {
      if (shell.dataset.nnArchBound === "1") return;
      shell.dataset.nnArchBound = "1";

      var tabs = shell.querySelectorAll("[data-arch-tab]");
      var views = shell.querySelectorAll("[data-arch-view]");
      var presetWrap = shell.querySelector("[data-preset-wrap]");
      var presetBtns = shell.querySelectorAll("[data-preset]");

      var archView = shell.querySelector('[data-arch-view="pipeline"]');
      var trainView = shell.querySelector('[data-arch-view="training"]');
      var archWb = archView ? bindWorkbench(archView, MODULE_ORDER) : null;
      var trainWb = trainView ? bindWorkbench(trainView, TRAIN_ORDER) : null;

      /* Recipe code tab */
      var recipeBtns = shell.querySelectorAll("[data-recipe]");
      var recipeFile = shell.querySelector("[data-recipe-file]");
      var recipeSummary = shell.querySelector("[data-recipe-summary]");
      var recipeCode = shell.querySelector("[data-recipe-code]");
      var recipeCopy = shell.querySelector("[data-recipe-copy]");
      var activeRecipeText = "";
      var recipeCopyTimer = null;

      function selectRecipe(id) {
        var r = RECIPES[id];
        if (!r) return;
        activeRecipeText = r.code;
        recipeBtns.forEach(function (btn) {
          var active = btn.getAttribute("data-recipe") === id;
          btn.classList.toggle("is-active", active);
          btn.setAttribute("aria-pressed", active ? "true" : "false");
        });
        if (recipeFile) recipeFile.textContent = r.file;
        if (recipeSummary) recipeSummary.textContent = r.summary;
        renderHighlightedCode(recipeCode, r.code);
        if (recipeCopy) recipeCopy.textContent = "Copy Code";
      }

      recipeBtns.forEach(function (btn) {
        btn.addEventListener("click", function () {
          selectRecipe(btn.getAttribute("data-recipe"));
        });
      });

      if (recipeCopy) {
        recipeCopy.addEventListener("click", function () {
          if (!activeRecipeText || !navigator.clipboard) return;
          navigator.clipboard.writeText(activeRecipeText).then(function () {
            recipeCopy.textContent = "Copied";
            if (recipeCopyTimer) clearTimeout(recipeCopyTimer);
            recipeCopyTimer = setTimeout(function () { recipeCopy.textContent = "Copy Code"; }, 1600);
          });
        });
      }

      /* DKD view */
      var dirBtns = shell.querySelectorAll("[data-dkd-dir]");
      var dkdSvg = shell.querySelector("[data-dkd-svg]");
      var dkdFwd = shell.querySelector('[data-dkd-edges="fwd"]');
      var dkdBwd = shell.querySelector('[data-dkd-edges="bwd"]');
      var dkdOps = shell.querySelectorAll("[data-dkd-op]");
      var dkdSummary = shell.querySelector("[data-dkd-summary]");

      function setDkdDirection(dir) {
        var isFwd = dir !== "bwd";
        dirBtns.forEach(function (btn) {
          var active = btn.getAttribute("data-dkd-dir") === (isFwd ? "fwd" : "bwd");
          btn.classList.toggle("is-active", active);
          btn.setAttribute("aria-pressed", active ? "true" : "false");
        });
        if (dkdSvg) dkdSvg.classList.toggle("is-inverse", !isFwd);
        if (dkdFwd) dkdFwd.style.display = isFwd ? "" : "none";
        if (dkdBwd) dkdBwd.style.display = isFwd ? "none" : "";
        dkdOps.forEach(function (op) { op.textContent = isFwd ? "+" : "\u2212"; });
        if (dkdSummary) {
          dkdSummary.textContent = isFwd
            ? "Forward: Drift 1 \u2192 Kick \u2192 Drift 2 on split streams (q, p)"
            : "Analytic Inverse (reversible=True): reconstructs (q, p) via Drift 2 \u2192 Kick \u2192 Drift 1 without storing internal intermediates";
        }
      }

      dirBtns.forEach(function (btn) {
        btn.addEventListener("click", function () {
          setDkdDirection(btn.getAttribute("data-dkd-dir"));
        });
      });

      /* Tabs & Architecture pipeline mode */
      function selectTab(tabId) {
        tabs.forEach(function (btn) {
          var active = btn.getAttribute("data-arch-tab") === tabId;
          btn.classList.toggle("is-active", active);
          btn.setAttribute("aria-selected", active ? "true" : "false");
        });
        views.forEach(function (view) {
          view.classList.toggle("is-active", view.getAttribute("data-arch-view") === tabId);
        });
        if (presetWrap) {
          presetWrap.style.display = tabId === "pipeline" ? "" : "none";
        }
      }

      function setPreset(presetId) {
        presetBtns.forEach(function (btn) {
          var active = btn.getAttribute("data-preset") === presetId;
          btn.classList.toggle("is-active", active);
          btn.setAttribute("aria-pressed", active ? "true" : "false");
        });
        if (archWb && archWb.svg) {
          archWb.svg.classList.toggle("is-preset-stage1", presetId === "stage1");
          archWb.svg.classList.toggle("is-preset-stage2", presetId === "stage2");
        }
        if (presetId === "stage2" && archWb && archWb.isOpen()) {
          archWb.select("tap");
        }
      }

      tabs.forEach(function (btn) {
        btn.addEventListener("click", function () {
          selectTab(btn.getAttribute("data-arch-tab"));
        });
      });

      presetBtns.forEach(function (btn) {
        btn.addEventListener("click", function () {
          setPreset(btn.getAttribute("data-preset"));
        });
      });

      document.addEventListener("keydown", function (ev) {
        if (ev.key === "Escape") {
          if (archWb && archWb.isOpen()) archWb.close();
          if (trainWb && trainWb.isOpen()) trainWb.close();
        }
      });

      selectRecipe("full");
      setDkdDirection("fwd");
    });
  }

  if (window.__lmNnArchInitialized) return;
  window.__lmNnArchInitialized = true;

  if (typeof document$ !== "undefined" && document$.subscribe) {
    document$.subscribe(initNnArch);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initNnArch);
  } else {
    initNnArch();
  }
})();
