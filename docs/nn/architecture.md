---
search:
  boost: 1.5
hide:
  - toc
---

# Architecture Explorer (`luminamoon.nn`)

Interactive blueprints of the `luminamoon` v2.1 architecture, end-to-end training loop (`luminamoon.data` + `luminamoon.nn` + `luminamoon.optimizer`), and copy-ready PyTorch training recipes. Click any block to open its pinned explanation panel on the right.

<div class="nn-arch-shell" data-nn-arch>
  <div class="nn-arch-nav">
    <div class="nn-arch-tabs" role="tablist" aria-label="Architecture and training views">
      <button type="button" class="nn-arch-tab is-active" role="tab" aria-selected="true" data-arch-tab="pipeline">
        Architecture
      </button>
      <button type="button" class="nn-arch-tab" role="tab" aria-selected="false" data-arch-tab="training">
        Training Pipeline
      </button>
      <button type="button" class="nn-arch-tab" role="tab" aria-selected="false" data-arch-tab="code">
        Training Code
      </button>
      <button type="button" class="nn-arch-tab" role="tab" aria-selected="false" data-arch-tab="dkd">
        Reversible DKD
      </button>
      <button type="button" class="nn-arch-tab" role="tab" aria-selected="false" data-arch-tab="glossary">
        Reference
      </button>
    </div>

    <div class="nn-segmented" data-preset-wrap role="group" aria-label="Highlight pipeline mode">
      <button type="button" class="nn-seg-btn is-active" aria-pressed="true" data-preset="all">All</button>
      <button type="button" class="nn-seg-btn" aria-pressed="false" data-preset="stage1">Standard</button>
      <button type="button" class="nn-seg-btn" aria-pressed="false" data-preset="stage2">Cross-Chunk Memory</button>
    </div>
  </div>

  <!-- VIEW 1: ARCHITECTURE SCHEMATIC + PINNED RIGHT PANEL -->
  <div class="nn-arch-view is-active" role="tabpanel" data-arch-view="pipeline">
    <div class="nn-stage-layout" data-stage-layout data-drawer-open="false">
      <div class="nn-canvas-col">
        <div class="nn-canvas-pane">
          <div class="nn-svg-wrap">
            <svg class="nn-svg-diagram" data-pipeline-svg viewBox="0 0 760 1156" role="img" aria-label="Input-to-output luminamoon v2.1 architecture schematic">
              <defs>
                <marker id="nn-arr-core" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 1.4 L 9 5 L 0 8.6 z" class="nn-arrow-core"></path>
                </marker>
                <marker id="nn-arr-muted" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 1.4 L 9 5 L 0 8.6 z" class="nn-arrow-muted"></path>
                </marker>
                <marker id="nn-arr-stage2" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 1.4 L 9 5 L 0 8.6 z" class="nn-arrow-stage2"></path>
                </marker>
              </defs>

              <!-- Left-Aligned Phase & Step Indices (x=22) + Dotted Leader Guides -->
              <text x="22" y="37" class="nn-phase-label">01 &middot; INPUT</text>
              <line x1="94" y1="33" x2="186" y2="33" class="nn-leader"></line>
              <circle cx="186" cy="33" r="1.8" class="nn-leader-dot"></circle>

              <text x="22" y="296" class="nn-phase-label">02 &middot; BACKBONE</text>
              <line x1="112" y1="292" x2="126" y2="292" class="nn-leader"></line>
              <circle cx="126" cy="292" r="1.8" class="nn-leader-dot"></circle>

              <text x="22" y="351" class="nn-step-label">1 &middot; NORM</text>
              <line x1="84" y1="347" x2="144" y2="347" class="nn-leader"></line>
              <circle cx="144" cy="347" r="1.8" class="nn-leader-dot"></circle>

              <text x="22" y="427" class="nn-step-label">2 &middot; DRIFT 1</text>
              <line x1="100" y1="423" x2="144" y2="423" class="nn-leader"></line>
              <circle cx="144" cy="423" r="1.8" class="nn-leader-dot"></circle>

              <text x="22" y="505" class="nn-step-label">3 &middot; POS</text>
              <line x1="78" y1="501" x2="206" y2="501" class="nn-leader"></line>
              <circle cx="206" cy="501" r="1.8" class="nn-leader-dot"></circle>

              <text x="22" y="655" class="nn-step-label">4 &middot; KICK</text>
              <line x1="84" y1="651" x2="144" y2="651" class="nn-leader"></line>
              <circle cx="144" cy="651" r="1.8" class="nn-leader-dot"></circle>

              <text x="22" y="753" class="nn-step-label">5 &middot; DRIFT 2</text>
              <line x1="100" y1="749" x2="174" y2="749" class="nn-leader"></line>
              <circle cx="174" cy="749" r="1.8" class="nn-leader-dot"></circle>

              <text x="22" y="1124" class="nn-phase-label">03 &middot; OUTPUT</text>
              <line x1="102" y1="1120" x2="186" y2="1120" class="nn-leader"></line>
              <circle cx="186" cy="1120" r="1.8" class="nn-leader-dot"></circle>

              <!-- ===== CONNECTORS (drawn behind nodes) ===== -->
              <path d="M 310 50 L 310 70" class="nn-edge nn-edge-core" marker-end="url(#nn-arr-core)"></path>

              <path d="M 310 122 L 310 146" class="nn-edge nn-edge-core" marker-end="url(#nn-arr-core)"></path>
              <text x="320" y="138" class="nn-edge-label">input_ids [B, S]</text>

              <!-- Parallel Right Metadata Rails from SequencePacker -->
              <path d="M 432 106 L 518 106 L 518 501 L 410 501" class="nn-edge nn-edge-meta" marker-end="url(#nn-arr-muted)"></path>
              <text x="532" y="304" text-anchor="middle" class="nn-edge-label" transform="rotate(-90 532 304)">pos_ids (offset)</text>

              <path d="M 518 501 L 518 651 L 474 651" class="nn-edge nn-edge-meta" marker-end="url(#nn-arr-muted)"></path>
              <text x="532" y="566" text-anchor="middle" class="nn-edge-label" transform="rotate(-90 532 566)">doc_ids</text>

              <g data-stage="stage2">
                <path d="M 432 88 L 644 88 L 644 586" class="nn-edge nn-edge-stage2" marker-end="url(#nn-arr-stage2)"></path>
                <text x="634" y="336" text-anchor="middle" class="nn-edge-label-stage2" transform="rotate(-90 634 336)">is_continuation [B]</text>
              </g>

              <g data-stage="optional">
                <path d="M 154 169 L 212 169" class="nn-edge nn-edge-opt" marker-end="url(#nn-arr-muted)"></path>
              </g>

              <path d="M 310 190 L 310 210" class="nn-edge nn-edge-core" marker-end="url(#nn-arr-core)"></path>

              <g data-stage="optional">
                <path d="M 154 229 L 212 229" class="nn-edge nn-edge-opt" marker-end="url(#nn-arr-muted)"></path>
              </g>

              <path d="M 310 246 L 310 272" class="nn-edge nn-edge-core" marker-end="url(#nn-arr-core)"></path>
              <text x="320" y="263" class="nn-edge-label">[B, L, D]</text>

              <path d="M 310 806 L 310 832" class="nn-edge nn-edge-core" marker-end="url(#nn-arr-core)"></path>
              <text x="320" y="823" class="nn-edge-label">(q_next, p_next)</text>

              <g data-stage="stage2">
                <path d="M 430 851 L 520 851 L 520 659 L 556 659" class="nn-edge nn-edge-stage2" marker-end="url(#nn-arr-stage2)"></path>
                <text x="510" y="756" text-anchor="middle" class="nn-edge-label-stage2" transform="rotate(-90 510 756)">past chunk [B, N, D]</text>
              </g>

              <path d="M 310 868 L 310 899" class="nn-edge nn-edge-core" marker-end="url(#nn-arr-core)"></path>

              <g data-stage="stage2">
                <path d="M 644 864 L 644 914 L 325 914" class="nn-edge nn-edge-stage2" marker-end="url(#nn-arr-stage2)"></path>
                <text x="486" y="905" text-anchor="middle" class="nn-edge-label-stage2">delta (if is_continuation)</text>
              </g>

              <path d="M 297 914 L 154 914 L 154 1048 L 184 1048" class="nn-edge nn-edge-core" marker-end="url(#nn-arr-core)"></path>
              <text x="145" y="982" text-anchor="middle" class="nn-edge-label" transform="rotate(-90 145 982)">direct</text>

              <g data-stage="optional">
                <path d="M 310 927 L 310 948" class="nn-edge nn-edge-opt" marker-end="url(#nn-arr-muted)"></path>
                <path d="M 310 994 L 310 1020" class="nn-edge nn-edge-opt" marker-end="url(#nn-arr-muted)"></path>
              </g>

              <path d="M 310 1074 L 310 1100" class="nn-edge nn-edge-core" marker-end="url(#nn-arr-core)"></path>

              <!-- ===== 01. INPUT & PACKING ===== -->
              <g class="nn-svg-static" data-stage="core">
                <rect x="192" y="16" width="236" height="34" rx="17" class="nn-node-static"></rect>
                <text x="310" y="37" text-anchor="middle" class="nn-svg-sub">Input &middot; Tokenized Docs</text>
              </g>

              <g class="nn-svg-node" data-mod="packer" data-tier="core" data-stage="core" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect SequencePacker">
                <rect x="188" y="72" width="244" height="50" rx="6" class="nn-node-rect"></rect>
                <text x="310" y="94" text-anchor="middle" class="nn-svg-title">SequencePacker</text>
                <text x="310" y="112" text-anchor="middle" class="nn-svg-sub">best_fit | continue &middot; loss_mask</text>
              </g>

              <g class="nn-svg-node" data-mod="sin3d" data-tier="optional" data-stage="optional" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect Sinusoidal3DEmbedding">
                <rect x="22" y="148" width="132" height="42" rx="6" class="nn-node-rect nn-node-opt"></rect>
                <text x="88" y="167" text-anchor="middle" class="nn-svg-title-sm">Sinusoidal3D</text>
                <text x="88" y="182" text-anchor="middle" class="nn-svg-sub">3D coords &middot; opt</text>
              </g>

              <g class="nn-svg-static" data-stage="core">
                <rect x="214" y="148" width="192" height="42" rx="6" class="nn-node-static"></rect>
                <text x="310" y="167" text-anchor="middle" class="nn-svg-title-sm">Token Embeddings</text>
                <text x="310" y="182" text-anchor="middle" class="nn-svg-sub">[B, S, D]</text>
              </g>

              <g class="nn-svg-node" data-mod="hub" data-tier="optional" data-stage="optional" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect OrthogonalHub">
                <rect x="22" y="208" width="132" height="42" rx="6" class="nn-node-rect nn-node-opt"></rect>
                <text x="88" y="227" text-anchor="middle" class="nn-svg-title-sm">OrthogonalHub</text>
                <text x="88" y="242" text-anchor="middle" class="nn-svg-sub">[B, H, D] &middot; opt</text>
              </g>

              <g class="nn-svg-static" data-stage="core">
                <rect x="214" y="212" width="192" height="34" rx="5" class="nn-node-static"></rect>
                <text x="310" y="233" text-anchor="middle" class="nn-svg-sub">cat(hub, tok) &rarr; [B, L, D]</text>
              </g>

              <!-- ===== 02. HYBRID REVERSIBLE DKD BACKBONE ===== -->
              <g class="nn-svg-node" data-mod="dkd" data-tier="core" data-stage="core" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect ReversibleDKDStack">
                <rect x="130" y="274" width="360" height="532" rx="8" class="nn-node-rect nn-node-container"></rect>
                <text x="310" y="297" text-anchor="middle" class="nn-svg-title">ReversibleDKDStack (&times; N)</text>
                <line x1="130" y1="310" x2="490" y2="310" class="nn-divider-line"></line>
              </g>

              <g class="nn-svg-node" data-mod="ranorm" data-tier="core" data-stage="core" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect RaNorm">
                <rect x="148" y="324" width="152" height="46" rx="5" class="nn-node-rect nn-node-inner"></rect>
                <text x="224" y="344" text-anchor="middle" class="nn-svg-title-sm">RaNorm</text>
                <text x="224" y="361" text-anchor="middle" class="nn-svg-sub">L1 norm &middot; core</text>
              </g>
              <g class="nn-svg-node" data-mod="dyt" data-tier="optional" data-stage="optional" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect DynamicRaTanh">
                <rect x="320" y="324" width="152" height="46" rx="5" class="nn-node-rect nn-node-opt"></rect>
                <text x="396" y="344" text-anchor="middle" class="nn-svg-title-sm">DynamicRaTanh</text>
                <text x="396" y="361" text-anchor="middle" class="nn-svg-sub">norm-free &middot; opt</text>
              </g>

              <path d="M 310 370 L 310 398" class="nn-edge nn-edge-core" marker-end="url(#nn-arr-core)"></path>

              <g class="nn-svg-node" data-mod="swiglu" data-tier="core" data-stage="core" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect RaSwiGLU">
                <rect x="148" y="400" width="152" height="46" rx="5" class="nn-node-rect nn-node-inner"></rect>
                <text x="224" y="420" text-anchor="middle" class="nn-svg-title-sm">RaSwiGLU</text>
                <text x="224" y="437" text-anchor="middle" class="nn-svg-sub">dense FFN &middot; core</text>
              </g>
              <g class="nn-svg-node" data-mod="moe" data-tier="optional" data-stage="optional" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect RaMoE">
                <rect x="320" y="400" width="152" height="46" rx="5" class="nn-node-rect nn-node-opt"></rect>
                <text x="396" y="420" text-anchor="middle" class="nn-svg-title-sm">RaMoE</text>
                <text x="396" y="437" text-anchor="middle" class="nn-svg-sub">ALF-LB &middot; opt</text>
              </g>

              <path d="M 310 446 L 310 476" class="nn-edge nn-edge-core" marker-end="url(#nn-arr-core)"></path>
              <text x="320" y="465" class="nn-edge-label">q_half</text>

              <g class="nn-svg-node" data-mod="qrope" data-tier="core" data-stage="core" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect QRoPE">
                <rect x="212" y="478" width="196" height="46" rx="5" class="nn-node-rect nn-node-inner"></rect>
                <text x="310" y="498" text-anchor="middle" class="nn-svg-title-sm">QRoPE</text>
                <text x="310" y="515" text-anchor="middle" class="nn-svg-sub">Spin(4) &middot; 2D pos_ids</text>
              </g>

              <path d="M 224 524 L 224 552" class="nn-edge nn-edge-core" marker-end="url(#nn-arr-core)"></path>
              <path d="M 396 524 L 396 624" class="nn-edge nn-edge-core" marker-end="url(#nn-arr-core)"></path>
              <text x="405" y="578" class="nn-edge-label">no decay</text>

              <g class="nn-svg-node" data-mod="ddb" data-tier="core" data-stage="core" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect DistanceDecayBias">
                <rect x="148" y="554" width="152" height="44" rx="5" class="nn-node-rect nn-node-inner"></rect>
                <text x="224" y="573" text-anchor="middle" class="nn-svg-title-sm">DistanceDecay</text>
                <text x="224" y="589" text-anchor="middle" class="nn-svg-sub">SRAM local bias</text>
              </g>
              <path d="M 224 598 L 224 624" class="nn-edge nn-edge-core" marker-end="url(#nn-arr-core)"></path>

              <g class="nn-svg-node" data-mod="lkv" data-tier="core" data-stage="core" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect LatentKVAttention">
                <rect x="148" y="626" width="152" height="50" rx="5" class="nn-node-rect nn-node-inner"></rect>
                <text x="224" y="647" text-anchor="middle" class="nn-svg-title-sm">LatentKVAttn</text>
                <text x="224" y="665" text-anchor="middle" class="nn-svg-sub">low-rank KV &middot; core</text>
              </g>

              <g class="nn-svg-node" data-mod="rafa" data-tier="core" data-stage="core" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect Global RaAttention">
                <rect x="320" y="626" width="152" height="50" rx="5" class="nn-node-rect nn-node-inner"></rect>
                <text x="396" y="647" text-anchor="middle" class="nn-svg-title-sm">RaAttention</text>
                <text x="396" y="665" text-anchor="middle" class="nn-svg-sub">global &middot; hybrid</text>
              </g>

              <path d="M 224 676 L 224 694 L 396 694 L 396 676" class="nn-edge nn-edge-core"></path>
              <path d="M 310 694 L 310 722" class="nn-edge nn-edge-core" marker-end="url(#nn-arr-core)"></path>
              <text x="320" y="712" class="nn-edge-label">p_next</text>

              <g class="nn-svg-node" data-mod="swiglu" data-tier="core" data-stage="core" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect Drift 2 FFN">
                <rect x="178" y="724" width="264" height="50" rx="5" class="nn-node-rect nn-node-inner"></rect>
                <text x="310" y="745" text-anchor="middle" class="nn-svg-title-sm">Drift 2 &middot; RaSwiGLU / RaMoE</text>
                <text x="310" y="763" text-anchor="middle" class="nn-svg-sub">q_half + 0.5 &middot; dt &middot; FFN(norm(p_next))</text>
              </g>

              <g class="nn-svg-static" data-stage="core">
                <rect x="190" y="834" width="240" height="34" rx="5" class="nn-node-static"></rect>
                <text x="310" y="855" text-anchor="middle" class="nn-svg-sub">Concat (q, p) &amp; Slice &rarr; [B, S, D]</text>
              </g>

              <!-- ===== RIGHT DOCK: CROSS-CHUNK CAUSAL MEMORY TAP ===== -->
              <g class="nn-svg-node" data-mod="tap" data-tier="stage2" data-stage="stage2" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect CausalMemoryTap">
                <rect x="546" y="588" width="196" height="276" rx="8" class="nn-node-rect nn-node-stage2"></rect>
                <text x="644" y="607" text-anchor="middle" class="nn-svg-tag-stage2">CROSS-CHUNK MEMORY</text>
                <text x="644" y="625" text-anchor="middle" class="nn-svg-title">CausalMemoryTap</text>
              </g>

              <g class="nn-svg-node" data-mod="twotier" data-tier="stage2" data-stage="stage2" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect TwoTierMemory">
                <rect x="558" y="638" width="172" height="42" rx="5" class="nn-node-rect nn-node-stage2-step"></rect>
                <text x="644" y="656" text-anchor="middle" class="nn-svg-title-sm">1. TwoTierMemory</text>
                <text x="644" y="671" text-anchor="middle" class="nn-svg-sub">past &rarr; L1 + L2</text>
              </g>
              <g data-stage="stage2">
                <path d="M 644 680 L 644 692" class="nn-edge nn-edge-stage2-solid" marker-end="url(#nn-arr-stage2)"></path>
              </g>

              <g class="nn-svg-node" data-mod="dgate" data-tier="stage2" data-stage="stage2" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect DirectiveGate">
                <rect x="558" y="694" width="172" height="42" rx="5" class="nn-node-rect nn-node-stage2-step"></rect>
                <text x="644" y="712" text-anchor="middle" class="nn-svg-title-sm">2. DirectiveGate</text>
                <text x="644" y="727" text-anchor="middle" class="nn-svg-sub">cosine + FiLM</text>
              </g>
              <g data-stage="stage2">
                <path d="M 644 736 L 644 748" class="nn-edge nn-edge-stage2-solid" marker-end="url(#nn-arr-stage2)"></path>
              </g>

              <g class="nn-svg-node" data-mod="slot" data-tier="stage2" data-stage="stage2" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect SlotCrossAttention">
                <rect x="558" y="750" width="172" height="42" rx="5" class="nn-node-rect nn-node-stage2-step"></rect>
                <text x="644" y="768" text-anchor="middle" class="nn-svg-title-sm">3. SlotCrossAttn</text>
                <text x="644" y="783" text-anchor="middle" class="nn-svg-sub">&rarr; slots [B, M, D]</text>
              </g>
              <g data-stage="stage2">
                <path d="M 644 792 L 644 804" class="nn-edge nn-edge-stage2-solid" marker-end="url(#nn-arr-stage2)"></path>
              </g>

              <g class="nn-svg-static" data-stage="stage2">
                <rect x="558" y="806" width="172" height="44" rx="5" class="nn-node-stage2-readout"></rect>
                <text x="644" y="824" text-anchor="middle" class="nn-svg-sub">4. Token Cross-Attn</text>
                <text x="644" y="839" text-anchor="middle" class="nn-svg-sub">Q=x, K/V=slots</text>
              </g>

              <!-- ===== 03. READOUT & OUTPUT ===== -->
              <circle cx="310" cy="914" r="13" class="nn-op-circle"></circle>
              <text x="310" y="914" text-anchor="middle" dominant-baseline="central" class="nn-op-symbol">+</text>

              <g class="nn-svg-node" data-mod="rollout" data-tier="optional" data-stage="optional" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect ResidualRollout">
                <rect x="200" y="950" width="220" height="44" rx="6" class="nn-node-rect nn-node-opt"></rect>
                <text x="310" y="969" text-anchor="middle" class="nn-svg-title-sm">ResidualRollout</text>
                <text x="310" y="985" text-anchor="middle" class="nn-svg-sub">N-step refinement &middot; opt</text>
              </g>

              <g class="nn-svg-node" data-mod="lce" data-tier="core" data-stage="core" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect LinearCrossEntropy">
                <rect x="186" y="1022" width="248" height="52" rx="6" class="nn-node-rect"></rect>
                <text x="310" y="1044" text-anchor="middle" class="nn-svg-title">RaNorm &rarr; LinearCrossEntropy</text>
                <text x="310" y="1062" text-anchor="middle" class="nn-svg-sub">chunked fused CE &middot; loss_mask</text>
              </g>

              <g class="nn-svg-static" data-stage="core">
                <rect x="176" y="1102" width="268" height="36" rx="18" class="nn-node-static"></rect>
                <text x="310" y="1124" text-anchor="middle" class="nn-svg-sub">Output &middot; Loss | Logits (lm_head)</text>
              </g>
            </svg>
          </div>

          <div class="nn-canvas-footer">
            <div class="nn-key-group">
              <span class="nn-key-item"><span class="nn-key-swatch is-core"></span>Core</span>
              <span class="nn-key-item"><span class="nn-key-swatch is-opt"></span>Optional</span>
              <span class="nn-key-item"><span class="nn-key-swatch is-stage2"></span>Cross-Chunk Memory</span>
            </div>
            <span class="nn-canvas-tip">Click any block to inspect</span>
          </div>
        </div>
      </div>

      <!-- Pinned Auto-Open Inspection Panel -->
      <aside class="nn-drawer" data-drawer data-active-tier="core" aria-hidden="true" aria-live="polite">
        <div class="nn-drawer-inner">
          <div class="nn-ins-top">
            <span class="nn-ins-kicker" data-ins="kicker"></span>
            <div class="nn-ins-controls" aria-label="Module panel controls">
              <button type="button" class="nn-icon-btn" data-ins-prev aria-label="Previous module">&larr;</button>
              <span class="nn-ins-count" data-ins="count"></span>
              <button type="button" class="nn-icon-btn" data-ins-next aria-label="Next module">&rarr;</button>
              <button type="button" class="nn-icon-btn is-close" data-ins-close aria-label="Close panel">&times;</button>
            </div>
          </div>
          <div class="nn-ins-head">
            <h3 class="nn-ins-title" data-ins="title"></h3>
            <span class="nn-ins-module" data-ins="module"></span>
          </div>
          <div class="nn-ins-sig">
            <div class="nn-sig-row"><span class="nn-sig-key">In</span><span class="nn-sig-val" data-ins="in"></span></div>
            <div class="nn-sig-row"><span class="nn-sig-key">Out</span><span class="nn-sig-val" data-ins="out"></span></div>
          </div>
          <p class="nn-ins-desc" data-ins="desc"></p>
          <div class="nn-ins-guidance">
            <span class="nn-ins-guidance-label" data-ins="when-title"></span>
            <p class="nn-ins-guidance-text" data-ins="when"></p>
          </div>
          <div class="nn-ins-section">
            <span class="nn-ins-label">Parameters</span>
            <div class="nn-param-table" data-ins="params"></div>
          </div>
          <div class="nn-ins-section">
            <span class="nn-ins-label">Notes</span>
            <ul class="nn-notes-list" data-ins="notes"></ul>
          </div>
          <div class="nn-ins-section">
            <div class="nn-ins-section-head">
              <span class="nn-ins-label">Usage</span>
              <button type="button" class="nn-copy-btn" data-ins-copy>Copy</button>
            </div>
            <div class="nn-code-wrap">
              <pre class="nn-code-pre"><code class="nn-code-el" data-ins="snippet"></code></pre>
            </div>
          </div>
        </div>
      </aside>
    </div>
  </div>

  <!-- VIEW 2: END-TO-END TRAINING PIPELINE SCHEMATIC + PINNED RIGHT PANEL -->
  <div class="nn-arch-view" role="tabpanel" data-arch-view="training">
    <div class="nn-stage-layout" data-stage-layout data-drawer-open="false">
      <div class="nn-canvas-col">
        <div class="nn-canvas-pane">
          <div class="nn-svg-wrap">
            <svg class="nn-svg-diagram" data-pipeline-svg viewBox="0 0 600 842" role="img" aria-label="End-to-end luminamoon training pipeline schematic from data curation to LuminaV optimizer and checkpointing">
              <defs>
                <marker id="tr-arr-core" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 1.4 L 9 5 L 0 8.6 z" class="nn-arrow-core"></path>
                </marker>
                <marker id="tr-arr-muted" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 1.4 L 9 5 L 0 8.6 z" class="nn-arrow-muted"></path>
                </marker>
              </defs>

              <!-- Left-Aligned Phase Indices + Dotted Leader Guides -->
              <text x="24" y="106" class="nn-phase-label">01 &middot; DATA</text>
              <line x1="88" y1="102" x2="178" y2="102" class="nn-leader"></line>
              <circle cx="178" cy="102" r="1.8" class="nn-leader-dot"></circle>

              <text x="24" y="291" class="nn-phase-label">02 &middot; MODEL</text>
              <line x1="94" y1="287" x2="168" y2="287" class="nn-leader"></line>
              <circle cx="168" cy="287" r="1.8" class="nn-leader-dot"></circle>

              <text x="24" y="384" class="nn-phase-label">03 &middot; LOSS</text>
              <line x1="88" y1="380" x2="186" y2="380" class="nn-leader"></line>
              <circle cx="186" cy="380" r="1.8" class="nn-leader-dot"></circle>

              <text x="24" y="558" class="nn-phase-label">04 &middot; OPTIM</text>
              <line x1="94" y1="554" x2="178" y2="554" class="nn-leader"></line>
              <circle cx="178" cy="554" r="1.8" class="nn-leader-dot"></circle>

              <text x="24" y="772" class="nn-phase-label">05 &middot; STATE</text>
              <line x1="94" y1="768" x2="178" y2="768" class="nn-leader"></line>
              <circle cx="178" cy="768" r="1.8" class="nn-leader-dot"></circle>

              <!-- Connectors -->
              <path d="M 320 52 L 320 74" class="nn-edge nn-edge-core" marker-end="url(#tr-arr-core)"></path>
              <path d="M 320 128 L 320 164" class="nn-edge nn-edge-core" marker-end="url(#tr-arr-core)"></path>
              <text x="330" y="150" class="nn-edge-label">cleaned text</text>

              <path d="M 320 218 L 320 258" class="nn-edge nn-edge-core" marker-end="url(#tr-arr-core)"></path>
              <text x="330" y="242" class="nn-edge-label">TokenBatch (GPU)</text>

              <path d="M 320 314 L 320 352" class="nn-edge nn-edge-core" marker-end="url(#tr-arr-core)"></path>
              <text x="330" y="337" class="nn-edge-label">hidden [B, S, D]</text>

              <path d="M 320 406 L 320 444" class="nn-edge nn-edge-core" marker-end="url(#tr-arr-core)"></path>
              <text x="330" y="429" class="nn-edge-label">scalar loss</text>

              <path d="M 320 498 L 320 538" class="nn-edge nn-edge-core" marker-end="url(#tr-arr-core)"></path>
              <text x="330" y="522" class="nn-edge-label">param grads</text>

              <!-- Direct bypass around optional MoE ALF-LB bias update -->
              <path d="M 184 567 L 142 567 L 142 758 L 182 758" class="nn-edge nn-edge-core" marker-end="url(#tr-arr-core)"></path>
              <text x="133" y="662" text-anchor="middle" class="nn-edge-label" transform="rotate(-90 133 662)">dense</text>

              <path d="M 320 594 L 320 632" class="nn-edge nn-edge-opt" marker-end="url(#tr-arr-muted)"></path>
              <path d="M 320 684 L 320 728" class="nn-edge nn-edge-opt" marker-end="url(#tr-arr-muted)"></path>

              <!-- Loop return arrow from Checkpoint / Next Step back to SequencePacker -->
              <path d="M 456 758 L 528 758 L 528 191 L 458 191" class="nn-edge nn-edge-meta" marker-end="url(#tr-arr-muted)"></path>
              <text x="518" y="474" text-anchor="middle" class="nn-edge-label" transform="rotate(-90 518 474)">next step / resume</text>

              <!-- Nodes (all centered text, snug widths) -->
              <g class="nn-svg-static">
                <rect x="200" y="18" width="240" height="34" rx="17" class="nn-node-static"></rect>
                <text x="320" y="39" text-anchor="middle" class="nn-svg-sub">Raw Corpora (JSONL / Parquet)</text>
              </g>

              <g class="nn-svg-node" data-mod="tr_data" data-tier="core" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect DataPipeline">
                <rect x="184" y="76" width="272" height="52" rx="6" class="nn-node-rect"></rect>
                <text x="320" y="98" text-anchor="middle" class="nn-svg-title">DataPipeline &amp; QualityFilter</text>
                <text x="320" y="116" text-anchor="middle" class="nn-svg-sub">clean &rarr; FineWeb &rarr; dedup &rarr; shard</text>
              </g>

              <g class="nn-svg-node" data-mod="tr_pack" data-tier="core" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect SequencePacker">
                <rect x="184" y="166" width="272" height="52" rx="6" class="nn-node-rect"></rect>
                <text x="320" y="188" text-anchor="middle" class="nn-svg-title">SequencePacker</text>
                <text x="320" y="206" text-anchor="middle" class="nn-svg-sub">best_fit | continue &middot; pos_ids, doc_ids</text>
              </g>

              <g class="nn-svg-node" data-mod="tr_model" data-tier="core" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect Model Forward">
                <rect x="174" y="260" width="292" height="54" rx="6" class="nn-node-rect"></rect>
                <text x="320" y="282" text-anchor="middle" class="nn-svg-title">Model Forward</text>
                <text x="320" y="300" text-anchor="middle" class="nn-svg-sub">Loomy &middot; opt. PrecisionWrapper</text>
              </g>

              <g class="nn-svg-node" data-mod="tr_loss" data-tier="core" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect LinearCrossEntropy">
                <rect x="192" y="354" width="256" height="52" rx="6" class="nn-node-rect"></rect>
                <text x="320" y="376" text-anchor="middle" class="nn-svg-title">LinearCrossEntropy</text>
                <text x="320" y="394" text-anchor="middle" class="nn-svg-sub">chunked CE &middot; ignore_index=-100</text>
              </g>

              <g class="nn-svg-node" data-mod="tr_bwd" data-tier="core" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect Backward Pass">
                <rect x="192" y="446" width="256" height="52" rx="6" class="nn-node-rect"></rect>
                <text x="320" y="468" text-anchor="middle" class="nn-svg-title">Backward Pass</text>
                <text x="320" y="486" text-anchor="middle" class="nn-svg-sub">reversible recompute &middot; opt in_backward</text>
              </g>

              <g class="nn-svg-node" data-mod="tr_opt" data-tier="core" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect LuminaV Optimizer">
                <rect x="184" y="540" width="272" height="54" rx="6" class="nn-node-rect"></rect>
                <text x="320" y="562" text-anchor="middle" class="nn-svg-title">LuminaV (+ AutoTune)</text>
                <text x="320" y="580" text-anchor="middle" class="nn-svg-sub">step() &rarr; zero_grad(set_to_none=True)</text>
              </g>

              <g class="nn-svg-node" data-mod="tr_moe" data-tier="optional" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect RaMoE Bias Update">
                <rect x="192" y="634" width="256" height="50" rx="6" class="nn-node-rect nn-node-opt"></rect>
                <text x="320" y="655" text-anchor="middle" class="nn-svg-title-sm">RaMoE ALF-LB Bias Sync</text>
                <text x="320" y="672" text-anchor="middle" class="nn-svg-sub">auto in eager &middot; update_expert_bias(counts)</text>
              </g>

              <g class="nn-svg-node" data-mod="tr_ckpt" data-tier="core" tabindex="0" role="button" aria-pressed="false" aria-label="Inspect Checkpointing">
                <rect x="184" y="730" width="272" height="56" rx="6" class="nn-node-rect"></rect>
                <text x="320" y="753" text-anchor="middle" class="nn-svg-title">Checkpoint &amp; Stream Commit</text>
                <text x="320" y="772" text-anchor="middle" class="nn-svg-sub">model + LuminaV + pipe.commit()</text>
              </g>
            </svg>
          </div>

          <div class="nn-canvas-footer">
            <div class="nn-key-group">
              <span class="nn-key-item"><span class="nn-key-swatch is-core"></span>Core Loop</span>
              <span class="nn-key-item"><span class="nn-key-swatch is-opt"></span>Optional (MoE)</span>
            </div>
            <span class="nn-canvas-tip">Click any stage to inspect</span>
          </div>
        </div>
      </div>

      <!-- Pinned Auto-Open Inspection Panel for Training Pipeline -->
      <aside class="nn-drawer" data-drawer data-active-tier="core" aria-hidden="true" aria-live="polite">
        <div class="nn-drawer-inner">
          <div class="nn-ins-top">
            <span class="nn-ins-kicker" data-ins="kicker"></span>
            <div class="nn-ins-controls" aria-label="Training stage controls">
              <button type="button" class="nn-icon-btn" data-ins-prev aria-label="Previous stage">&larr;</button>
              <span class="nn-ins-count" data-ins="count"></span>
              <button type="button" class="nn-icon-btn" data-ins-next aria-label="Next stage">&rarr;</button>
              <button type="button" class="nn-icon-btn is-close" data-ins-close aria-label="Close panel">&times;</button>
            </div>
          </div>
          <div class="nn-ins-head">
            <h3 class="nn-ins-title" data-ins="title"></h3>
            <span class="nn-ins-module" data-ins="module"></span>
          </div>
          <div class="nn-ins-sig">
            <div class="nn-sig-row"><span class="nn-sig-key">In</span><span class="nn-sig-val" data-ins="in"></span></div>
            <div class="nn-sig-row"><span class="nn-sig-key">Out</span><span class="nn-sig-val" data-ins="out"></span></div>
          </div>
          <p class="nn-ins-desc" data-ins="desc"></p>
          <div class="nn-ins-guidance">
            <span class="nn-ins-guidance-label" data-ins="when-title"></span>
            <p class="nn-ins-guidance-text" data-ins="when"></p>
          </div>
          <div class="nn-ins-section">
            <span class="nn-ins-label">Parameters</span>
            <div class="nn-param-table" data-ins="params"></div>
          </div>
          <div class="nn-ins-section">
            <span class="nn-ins-label">Notes</span>
            <ul class="nn-notes-list" data-ins="notes"></ul>
          </div>
          <div class="nn-ins-section">
            <div class="nn-ins-section-head">
              <span class="nn-ins-label">Usage</span>
              <button type="button" class="nn-copy-btn" data-ins-copy>Copy</button>
            </div>
            <div class="nn-code-wrap">
              <pre class="nn-code-pre"><code class="nn-code-el" data-ins="snippet"></code></pre>
            </div>
          </div>
        </div>
      </aside>
    </div>
  </div>

  <!-- VIEW 3: COPYABLE TRAINING CODE RECIPES -->
  <div class="nn-arch-view" role="tabpanel" data-arch-view="code">
    <div class="nn-recipe-bar">
      <div class="nn-segmented" role="group" aria-label="Select training recipe">
        <button type="button" class="nn-seg-btn is-active" aria-pressed="true" data-recipe="full">Full</button>
        <button type="button" class="nn-seg-btn" aria-pressed="false" data-recipe="standard">Standard Hybrid</button>
        <button type="button" class="nn-seg-btn" aria-pressed="false" data-recipe="continue_mem">Cross-Chunk Memory</button>
        <button type="button" class="nn-seg-btn" aria-pressed="false" data-recipe="moe_alflb">Sparse MoE (ALF-LB)</button>
      </div>
    </div>

    <p class="nn-recipe-summary" data-recipe-summary></p>

    <div class="nn-recipe-card">
      <div class="nn-recipe-head">
        <span class="nn-recipe-file" data-recipe-file>train_loomy_full.py</span>
        <button type="button" class="nn-recipe-copy" data-recipe-copy>Copy Code</button>
      </div>
      <pre class="nn-recipe-pre"><code class="nn-code-el" data-recipe-code></code></pre>
    </div>
  </div>

  <!-- VIEW 4: REVERSIBLE DKD SCHEMATIC -->
  <div class="nn-arch-view" role="tabpanel" data-arch-view="dkd">
    <div class="nn-dkd-bar">
      <div class="nn-segmented" role="group" aria-label="DKD pass direction">
        <button type="button" class="nn-seg-btn is-active" aria-pressed="true" data-dkd-dir="fwd">Forward (+)</button>
        <button type="button" class="nn-seg-btn" aria-pressed="false" data-dkd-dir="bwd">Analytic Inverse (&minus;)</button>
      </div>
      <span class="nn-dkd-subtitle" data-dkd-summary>Forward: Drift 1 &rarr; Kick &rarr; Drift 2 on split streams (q, p)</span>
    </div>

    <div class="nn-dkd-frame">
      <svg class="nn-svg-diagram" data-dkd-svg viewBox="0 0 1240 364" role="img" aria-label="Reversible Drift-Kick-Drift dual-stream schematic">
        <defs>
          <marker id="dkd-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
            <path d="M 0 1.4 L 9 5 L 0 8.6 z" class="nn-arrow-accent"></path>
          </marker>
          <marker id="dkd-arrow-rev" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
            <path d="M 0 1.4 L 9 5 L 0 8.6 z" class="nn-arrow-stage2"></path>
          </marker>
        </defs>

        <rect x="18" y="54" width="132" height="56" rx="6" class="nn-node-static"></rect>
        <text x="84" y="79" text-anchor="middle" class="nn-svg-title-sm">q (Position)</text>
        <text x="84" y="97" text-anchor="middle" class="nn-svg-sub">[B, L, D/2]</text>

        <rect x="18" y="254" width="132" height="56" rx="6" class="nn-node-static"></rect>
        <text x="84" y="279" text-anchor="middle" class="nn-svg-title-sm">p (Momentum)</text>
        <text x="84" y="297" text-anchor="middle" class="nn-svg-sub">[B, L, D/2]</text>

        <rect x="1090" y="54" width="132" height="56" rx="6" class="nn-node-static"></rect>
        <text x="1156" y="79" text-anchor="middle" class="nn-svg-title-sm">q_next</text>
        <text x="1156" y="97" text-anchor="middle" class="nn-svg-sub">[B, L, D/2]</text>

        <rect x="1090" y="254" width="132" height="56" rx="6" class="nn-node-static"></rect>
        <text x="1156" y="279" text-anchor="middle" class="nn-svg-title-sm">p_next</text>
        <text x="1156" y="297" text-anchor="middle" class="nn-svg-sub">[B, L, D/2]</text>

        <g data-dkd-edges="fwd">
          <path d="M 150 82 L 298 82" class="nn-edge nn-edge-core" marker-end="url(#dkd-arrow)"></path>
          <path d="M 336 82 L 904 82" class="nn-edge nn-edge-core" marker-end="url(#dkd-arrow)"></path>
          <path d="M 942 82 L 1090 82" class="nn-edge nn-edge-core" marker-end="url(#dkd-arrow)"></path>
          <path d="M 150 282 L 601 282" class="nn-edge nn-edge-core" marker-end="url(#dkd-arrow)"></path>
          <path d="M 639 282 L 1090 282" class="nn-edge nn-edge-core" marker-end="url(#dkd-arrow)"></path>
          <path d="M 317 282 L 317 222" class="nn-edge nn-edge-core" marker-end="url(#dkd-arrow)"></path>
          <path d="M 317 142 L 317 101" class="nn-edge nn-edge-core" marker-end="url(#dkd-arrow)"></path>
          <path d="M 620 82 L 620 142" class="nn-edge nn-edge-core" marker-end="url(#dkd-arrow)"></path>
          <path d="M 620 222 L 620 263" class="nn-edge nn-edge-core" marker-end="url(#dkd-arrow)"></path>
          <path d="M 923 282 L 923 222" class="nn-edge nn-edge-core" marker-end="url(#dkd-arrow)"></path>
          <path d="M 923 142 L 923 101" class="nn-edge nn-edge-core" marker-end="url(#dkd-arrow)"></path>
        </g>

        <g data-dkd-edges="bwd" style="display: none;">
          <path d="M 1090 82 L 942 82" class="nn-edge nn-edge-stage2-solid" marker-end="url(#dkd-arrow-rev)"></path>
          <path d="M 904 82 L 336 82" class="nn-edge nn-edge-stage2-solid" marker-end="url(#dkd-arrow-rev)"></path>
          <path d="M 298 82 L 150 82" class="nn-edge nn-edge-stage2-solid" marker-end="url(#dkd-arrow-rev)"></path>
          <path d="M 1090 282 L 639 282" class="nn-edge nn-edge-stage2-solid" marker-end="url(#dkd-arrow-rev)"></path>
          <path d="M 601 282 L 150 282" class="nn-edge nn-edge-stage2-solid" marker-end="url(#dkd-arrow-rev)"></path>
          <path d="M 923 282 L 923 222" class="nn-edge nn-edge-stage2" marker-end="url(#dkd-arrow-rev)"></path>
          <path d="M 923 142 L 923 101" class="nn-edge nn-edge-stage2" marker-end="url(#dkd-arrow-rev)"></path>
          <path d="M 620 82 L 620 142" class="nn-edge nn-edge-stage2" marker-end="url(#dkd-arrow-rev)"></path>
          <path d="M 620 222 L 620 263" class="nn-edge nn-edge-stage2" marker-end="url(#dkd-arrow-rev)"></path>
          <path d="M 317 282 L 317 222" class="nn-edge nn-edge-stage2" marker-end="url(#dkd-arrow-rev)"></path>
          <path d="M 317 142 L 317 101" class="nn-edge nn-edge-stage2" marker-end="url(#dkd-arrow-rev)"></path>
        </g>

        <text x="468" y="68" text-anchor="middle" class="nn-edge-label">q_half</text>
        <text x="772" y="68" text-anchor="middle" class="nn-edge-label">q_half</text>
        <text x="468" y="305" text-anchor="middle" class="nn-edge-label">p</text>
        <text x="772" y="305" text-anchor="middle" class="nn-edge-label">p_next</text>

        <circle cx="317" cy="282" r="3.2" class="nn-tap-dot"></circle>
        <circle cx="620" cy="82" r="3.2" class="nn-tap-dot"></circle>
        <circle cx="923" cy="282" r="3.2" class="nn-tap-dot"></circle>

        <rect x="178" y="142" width="278" height="80" rx="6" class="nn-node-rect"></rect>
        <text x="317" y="173" text-anchor="middle" class="nn-svg-title">Drift 1 (FFN)</text>
        <text x="317" y="196" text-anchor="middle" class="nn-svg-sub">0.5 &middot; dt &middot; drift_ffn(norm_p(p))</text>

        <rect x="481" y="142" width="278" height="80" rx="6" class="nn-node-rect nn-dkd-kick"></rect>
        <text x="620" y="173" text-anchor="middle" class="nn-svg-title">Kick (Attention)</text>
        <text x="620" y="196" text-anchor="middle" class="nn-svg-sub">dt &middot; kick_attn(norm_q(q_half))</text>

        <rect x="784" y="142" width="278" height="80" rx="6" class="nn-node-rect"></rect>
        <text x="923" y="173" text-anchor="middle" class="nn-svg-title">Drift 2 (FFN)</text>
        <text x="923" y="196" text-anchor="middle" class="nn-svg-sub">0.5 &middot; dt &middot; drift_ffn(norm_p(p_next))</text>

        <circle cx="317" cy="82" r="17" class="nn-op-circle"></circle>
        <text x="317" y="82" text-anchor="middle" dominant-baseline="central" class="nn-op-symbol" data-dkd-op>+</text>

        <circle cx="620" cy="282" r="17" class="nn-op-circle"></circle>
        <text x="620" y="282" text-anchor="middle" dominant-baseline="central" class="nn-op-symbol" data-dkd-op>+</text>

        <circle cx="923" cy="82" r="17" class="nn-op-circle"></circle>
        <text x="923" y="82" text-anchor="middle" dominant-baseline="central" class="nn-op-symbol" data-dkd-op>+</text>
      </svg>
    </div>

    <div class="nn-mode-grid">
      <div class="nn-mode-card">
        <div class="nn-mode-head">
          <code>selective_type="none"</code>
          <span class="nn-mode-tag">Throughput</span>
        </div>
        <p>Standard autograd on all layers. Enables whole-stack <code>torch.compile</code> and automatic CUDA Graph guards under <code>mode="reduce-overhead"</code>.</p>
      </div>
      <div class="nn-mode-card">
        <div class="nn-mode-head">
          <code>selective_type="every", every=4</code>
          <span class="nn-mode-tag">Balanced</span>
        </div>
        <p>Applies analytic reversible recomputation on every 4th layer while keeping standard autograd elsewhere to balance VRAM and training throughput.</p>
      </div>
      <div class="nn-mode-card">
        <div class="nn-mode-head">
          <code>selective_type="all"</code>
          <span class="nn-mode-tag">Low VRAM</span>
        </div>
        <p>Reconstructs <code>(q, p)</code> analytically during backward at every layer instead of storing internal FFN and attention intermediates.</p>
      </div>
    </div>
  </div>

  <!-- VIEW 5: REFERENCE GLOSSARY -->
  <div class="nn-arch-view" role="tabpanel" data-arch-view="glossary">
    <div class="nn-glossary-grid">
      <div class="nn-glossary-item">
        <strong>DKD</strong>
        <span>Drift-Kick-Drift: volume-preserving split-stream update alternating FFN drift steps and attention kick steps on <code>(q, p)</code>.</span>
      </div>
      <div class="nn-glossary-item">
        <strong>RaFA / Global RaAttention</strong>
        <span>Full-rank GQA attention with compact-support <code>ra_softmax</code>, LPT CTA swizzling, and SRAM-fused <code>doc_ids</code> masking.</span>
      </div>
      <div class="nn-glossary-item">
        <strong>QRoPE</strong>
        <span>Double-Quaternion Rotary Position Embedding: <code>Spin(4)</code> left-right rotation on 4-element head blocks (<code>head_dim % 4 == 0</code>), supporting 2D per-batch <code>position_ids</code>.</span>
      </div>
      <div class="nn-glossary-item">
        <strong>ALF-LB</strong>
        <span>Auxiliary-Loss-Free Load Balancing in <code>RaMoE</code>: balances expert routing via a dynamic per-expert bias buffer without an auxiliary loss penalty.</span>
      </div>
      <div class="nn-glossary-item">
        <strong>mode="continue" &amp; is_continuation</strong>
        <span>Lane-locked document continuation in <code>SequencePacker</code> that pairs with <code>CausalMemoryTap</code> to gate cross-chunk memory per batch row.</span>
      </div>
      <div class="nn-glossary-item">
        <strong>FiLM</strong>
        <span>Feature-wise Linear Modulation: learned per-channel scale and shift conditioning used inside <code>DirectiveGate</code> and <code>SlotCrossAttention</code>.</span>
      </div>
      <div class="nn-glossary-item">
        <strong>Tier-1 (L1) / Tier-2 (L2)</strong>
        <span>The two slot tiers inside <code>TwoTierMemory</code>: leading fixed slots (Tier-1 <code>L1</code>) paired with query-gated multi-head selected slots (Tier-2 <code>L2</code>).</span>
      </div>
      <div class="nn-glossary-item">
        <strong>Tensor Axes</strong>
        <span><code>B</code> = batch size, <code>S</code> = sequence length, <code>H</code> = optional hub tokens, <code>L = H + S</code>, <code>D</code> = model width, <code>N</code> = past chunks, <code>T</code> = <code>num_terminals</code>, <code>K</code> = <code>slots_per_terminal</code> (<code>M = T &middot; K</code>).</span>
      </div>
    </div>
  </div>
</div>

For API signatures, formulas, and runnable PyTorch examples, see the [Neural Network Components Overview](README.md) and [Configuration & API Reference](../en/03_configuration_api.md).
