"""Tests for SequencePacker `loss_mask`, `carry_boundary_label`, and `mode='continue'`."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

ROOT_PYTHON = Path(__file__).resolve().parents[1] / "python"
if str(ROOT_PYTHON) not in sys.path:
    sys.path.insert(0, str(ROOT_PYTHON))

from luminamoon.data import DataPipeline, SequencePacker, TokenBatch


def _collect_batches(packer: SequencePacker) -> list[TokenBatch]:
    out = packer.pop_ready_batches()
    out.extend(packer.flush())
    return out


class TestLossMaskAndBoundaryLabels:
    """Verify token-level loss masking for multi-turn SFT and agentic trajectories."""

    def test_multiturn_agentic_loss_mask_shift_alignment(self) -> None:
        # [SYS, U0, U1, A0, A1, TOOL0, TOOL1, A2, EOT]
        tokens = [10, 11, 12, 20, 21, 30, 31, 22, 2]
        mask = [False, False, False, True, True, False, False, True, True]

        packer = SequencePacker(batch_size=1, seq_len=12, mode="pad")
        packer.add_document(tokens, loss_mask=mask)
        batch = _collect_batches(packer)[0]

        lbl = batch.labels[0].tolist()
        # labels[t] predicts tokens[t + 1] iff mask[t + 1] is True.
        expected = [-100, -100, 20, 21, -100, -100, 22, 2, -100, -100, -100, -100]
        assert lbl == expected
        assert batch.attention_mask[0, : len(tokens)].all()
        assert not batch.attention_mask[0, len(tokens) :].any()

    def test_all_tool_output_chunk_stays_attended_with_all_ignored_labels(self) -> None:
        tokens = list(range(100, 112))
        mask = [False] * 6 + [True] * 6
        packer = SequencePacker(batch_size=1, seq_len=6, mode="continue")
        packer.add_document(tokens, loss_mask=mask)
        batches = _collect_batches(packer)
        assert len(batches) == 2

        # Chunk 0: indices 0..5 all masked, but index 5 predicts token 6 (mask[6] == True).
        assert batches[0].attention_mask[0].all()
        assert batches[0].labels[0].tolist() == [-100, -100, -100, -100, -100, 106]
        assert batches[0].is_continuation.tolist() == [False]

        # Chunk 1: indices 6..11 all supervised (6->7, ..., 10->11, 11->end=-100).
        assert batches[1].labels[0].tolist() == [107, 108, 109, 110, 111, -100]
        assert batches[1].is_continuation.tolist() == [True]

    def test_loss_mask_length_mismatch_raises(self) -> None:
        packer = SequencePacker(batch_size=1, seq_len=8, mode="best_fit")
        with pytest.raises(ValueError, match="loss_mask length"):
            packer.add_document([1, 2, 3, 4], loss_mask=[True, False])

    @pytest.mark.parametrize("mode", ["best_fit", "concat"])
    def test_carry_boundary_label_opt_in_for_best_fit_and_concat(self, mode: str) -> None:
        tokens = list(range(10, 22))
        p_default = SequencePacker(batch_size=1, seq_len=6, mode=mode)
        p_default.add_document(tokens)
        b_default = _collect_batches(p_default)
        assert b_default[0].labels[0, -1].item() == -100

        p_carry = SequencePacker(batch_size=1, seq_len=6, mode=mode, carry_boundary_label=True)
        p_carry.add_document(tokens)
        b_carry = _collect_batches(p_carry)
        assert b_carry[0].labels[0, -1].item() == 16


class TestContinueLaneMode:
    """Verify lane-locked streaming, overlap, continuation token, and position modes."""

    def test_lane_locking_and_flush_lane_alignment(self) -> None:
        # Lane 0 receives a 15-token doc (3 chunks at seq_len=6).
        # Lane 1 receives a 4-token doc (1 chunk), then a 5-token doc (1 chunk), then idles on step 3.
        packer = SequencePacker(batch_size=2, seq_len=6, mode="continue", drop_last=False)
        packer.add_document(list(range(100, 115)), source_name="code", row_idx=0)
        packer.add_document([200, 201, 202, 203], source_name="math", row_idx=1)
        packer.add_document([300, 301, 302, 303, 304], source_name="prose", row_idx=2)

        batches = _collect_batches(packer)
        assert len(batches) == 3

        # Step 1: Lane 0 starts code[0..5], Lane 1 starts math[0..3].
        assert batches[0].is_continuation.tolist() == [False, False]
        assert batches[0].input_ids[0].tolist() == [100, 101, 102, 103, 104, 105]
        assert batches[0].input_ids[1, :4].tolist() == [200, 201, 202, 203]
        assert batches[0].source_refs == [("math", 1)]

        # Step 2: Lane 0 continues code[6..11], Lane 1 starts prose[0..4].
        assert batches[1].is_continuation.tolist() == [True, False]
        assert batches[1].input_ids[0].tolist() == [106, 107, 108, 109, 110, 111]
        assert batches[1].input_ids[1, :5].tolist() == [300, 301, 302, 303, 304]
        assert batches[1].source_refs == [("prose", 2)]

        # Step 3 (flush): Lane 0 finishes code[12..14] at row 0; Lane 1 stays empty pad row at row 1.
        assert batches[2].is_continuation.tolist() == [True, False]
        assert batches[2].input_ids[0, :3].tolist() == [112, 113, 114]
        assert batches[2].doc_ids[1].tolist() == [0] * 6
        assert not batches[2].attention_mask[1].any()
        assert batches[2].labels[1].tolist() == [-100] * 6
        assert batches[2].source_refs == [("code", 0)]

    def test_drop_last_drops_partial_tail_batch(self) -> None:
        packer = SequencePacker(batch_size=2, seq_len=6, mode="continue", drop_last=True)
        packer.add_document(list(range(10, 22)), row_idx=0)
        packer.add_document([50, 51, 52], row_idx=1)
        batches = _collect_batches(packer)
        # Only step 1 has both lanes occupied; step 2 (lane 1 idle) is dropped.
        assert len(batches) == 1
        assert batches[0].is_continuation.tolist() == [False, False]

    @pytest.mark.parametrize(
        ("overlap", "cont_token_id", "carry_boundary"),
        [
            (0, None, True),
            (2, None, True),
            (2, None, False),
            (0, 999, True),
            (2, 999, True),
            (2, 999, False),
        ],
    )
    def test_single_supervision_per_token_across_continue_configs(
        self, overlap: int, cont_token_id: int | None, carry_boundary: bool
    ) -> None:
        tokens = list(range(100, 119))
        # Mix masked (user/tool) and unmasked (assistant) tokens across boundaries.
        mask = [(i % 3) != 0 for i in range(len(tokens))]
        packer = SequencePacker(
            batch_size=1,
            seq_len=6,
            mode="continue",
            overlap=overlap,
            cont_token_id=cont_token_id,
            carry_boundary_label=carry_boundary,
        )
        packer.add_document(tokens, loss_mask=mask)
        batches = _collect_batches(packer)
        assert len(batches) >= 3

        supervised: list[int] = []
        for idx, b in enumerate(batches):
            assert b.is_continuation.tolist() == [idx > 0]
            if idx > 0 and cont_token_id is not None:
                assert b.input_ids[0, 0].item() == cont_token_id
                assert b.labels[0, 0].item() == -100
            for val in b.labels[0].tolist():
                if val != -100:
                    supervised.append(val)

        expected = [tokens[i] for i in range(1, len(tokens)) if mask[i]]
        if not carry_boundary and overlap == 0:
            # With neither carry_boundary nor overlap, one transition target per chunk split is masked.
            assert set(supervised).issubset(set(expected))
            assert len(supervised) == len(set(supervised))
        else:
            assert supervised == expected

    def test_position_mode_chunk_local_vs_global(self) -> None:
        tokens = list(range(10, 24))
        p_global = SequencePacker(batch_size=1, seq_len=6, mode="continue", position_mode="global")
        p_global.add_document(tokens)
        b_global = _collect_batches(p_global)
        assert b_global[0].position_ids[0].tolist() == [0, 1, 2, 3, 4, 5]
        assert b_global[1].position_ids[0].tolist() == [6, 7, 8, 9, 10, 11]
        assert b_global[2].position_ids[0, :2].tolist() == [12, 13]

        p_local = SequencePacker(batch_size=1, seq_len=6, mode="continue", position_mode="chunk_local")
        p_local.add_document(tokens)
        b_local = _collect_batches(p_local)
        assert b_local[0].position_ids[0].tolist() == [0, 1, 2, 3, 4, 5]
        assert b_local[1].position_ids[0].tolist() == [0, 1, 2, 3, 4, 5]
        assert b_local[2].position_ids[0, :2].tolist() == [0, 1]

    def test_position_mode_global_with_cont_token_preserves_doc_offsets(self) -> None:
        tokens = list(range(20))
        p_no_ov = SequencePacker(
            batch_size=1, seq_len=6, mode="continue", overlap=0, cont_token_id=999, position_mode="global"
        )
        p_no_ov.add_document(tokens)
        b_no_ov = _collect_batches(p_no_ov)
        assert b_no_ov[0].position_ids[0].tolist() == [0, 1, 2, 3, 4, 5]
        # Continuation token sits at pos start - 1 so real tokens 6..10 keep positions 6..10.
        assert b_no_ov[1].input_ids[0].tolist() == [999, 6, 7, 8, 9, 10]
        assert b_no_ov[1].position_ids[0].tolist() == [5, 6, 7, 8, 9, 10]
        assert b_no_ov[2].input_ids[0].tolist() == [999, 11, 12, 13, 14, 15]
        assert b_no_ov[2].position_ids[0].tolist() == [10, 11, 12, 13, 14, 15]

        p_ov = SequencePacker(
            batch_size=1, seq_len=6, mode="continue", overlap=2, cont_token_id=999, position_mode="global"
        )
        p_ov.add_document(tokens[:12])
        b_ov = _collect_batches(p_ov)
        assert b_ov[0].position_ids[0].tolist() == [0, 1, 2, 3, 4, 5]
        # Overlap tokens 4, 5 preserve positions 4, 5 in chunk 1 alongside new tokens 6, 7, 8.
        assert b_ov[1].input_ids[0].tolist() == [999, 4, 5, 6, 7, 8]
        assert b_ov[1].position_ids[0].tolist() == [3, 4, 5, 6, 7, 8]

    def test_option_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="overlap"):
            SequencePacker(batch_size=2, seq_len=6, mode="continue", overlap=-1)
        with pytest.raises(ValueError, match="overlap"):
            SequencePacker(batch_size=2, seq_len=6, mode="continue", overlap=6)
        with pytest.raises(ValueError, match="cont_token_id"):
            SequencePacker(batch_size=2, seq_len=6, mode="continue", overlap=5, cont_token_id=99)
        with pytest.raises(ValueError, match="cont_token_id"):
            SequencePacker(batch_size=2, seq_len=6, mode="continue", cont_token_id=-1)
        with pytest.raises(ValueError, match="only supported"):
            SequencePacker(batch_size=2, seq_len=6, mode="best_fit", overlap=2)
        with pytest.raises(ValueError, match="position_mode"):
            SequencePacker(batch_size=2, seq_len=6, mode="continue", position_mode="unknown")


class TestDataPipelineContinueIntegration:
    """Verify DataPipeline integrates document-level shuffle with continue packing and loss_mask."""

    def test_document_shuffle_preserves_chunk_order_in_continue_mode(self) -> None:
        class _IntTok:
            eos_token_id = None
            pad_token_id = 0

            def encode(self, text: str) -> list[int]:
                return [int(tok) for tok in text.split()]

        # 8 distinct documents, each 12 tokens long with unique doc prefix d*1000 + offset.
        records = [
            {
                "text": " ".join(str(d * 1000 + t) for t in range(12)),
                "loss_mask": [False, False] + [True] * 10,
            }
            for d in range(1, 9)
        ]
        loader = DataPipeline(
            records,
            tokenizer=_IntTok(),
            batch_size=2,
            seq_len=6,
            packing="continue",
            overlap=2,
            position_mode="chunk_local",
            shuffle_buffer=6,
            seed=42,
            clean=False,
        )
        batches = list(loader)
        assert len(batches) > 0

        # Track each lane's active document prefix across steps; chunks of a doc must stay contiguous on the same lane.
        active_doc: list[int | None] = [None, None]
        seen_docs: set[int] = set()
        for batch in batches:
            assert batch.is_continuation is not None
            assert batch.position_ids.max().item() < 6
            for lane in range(2):
                if not batch.attention_mask[lane].any():
                    active_doc[lane] = None
                    continue
                first_tok = int(batch.input_ids[lane, 0].item())
                doc_id = first_tok // 1000
                if batch.is_continuation[lane].item():
                    assert doc_id == active_doc[lane], "Continuation chunk jumped to another document!"
                else:
                    active_doc[lane] = doc_id
                    seen_docs.add(doc_id)

        assert seen_docs == set(range(1, 9))

    def test_datapipeline_loss_mask_extends_auto_appended_eos(self) -> None:
        class _HfLikeTok:
            eos_token_id = 2
            pad_token_id = 0

            def encode(self, text: str) -> list[int]:
                return [int(tok) for tok in text.split()]

        records = [
            {"text": "10 11 20 21 22", "loss_mask": [False, False, True, True, True]},
            {"text": "30 31 32 33 34", "loss_mask": [False, False, False, False, False]},
        ]
        loader = DataPipeline(
            records,
            tokenizer=_HfLikeTok(),
            batch_size=2,
            seq_len=8,
            packing="continue",
            clean=False,
        )
        batches = list(loader)
        assert len(batches) == 1
        b = batches[0]
        # Row 0: [10, 11, 20, 21, 22, EOS=2] with extended mask [F, F, T, T, T, T].
        assert b.input_ids[0, :6].tolist() == [10, 11, 20, 21, 22, 2]
        assert b.labels[0, :6].tolist() == [-100, 20, 21, 22, 2, -100]
        # Row 1: all masked, including auto-appended EOS (inherits final False).
        assert b.input_ids[1, :6].tolist() == [30, 31, 32, 33, 34, 2]
        assert b.labels[1, :6].tolist() == [-100, -100, -100, -100, -100, -100]

        # Genuine length mismatch (e.g. len 3 vs encoded len 5 + EOS) must still raise.
        bad_loader = DataPipeline(
            [{"text": "10 11 20 21 22", "loss_mask": [True, True, True]}],
            tokenizer=_HfLikeTok(),
            batch_size=1,
            seq_len=8,
            packing="continue",
            clean=False,
        )
        with pytest.raises(ValueError, match="loss_mask length"):
            list(bad_loader)
