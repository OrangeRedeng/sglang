import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from campaign import (
    MARKERS,
    check_chunk,
    check_media,
    check_window,
    compile_plan,
    expected_video_seams,
    load_plan,
    run_client,
    summarize,
    validate_receipts,
)


def test_plan_keeps_sparse_isolated_and_variants_conditional():
    cases = load_plan()
    plan = compile_plan(cases)
    assert plan["device_budget_minutes"] == 600
    assert plan["launch_authorized"] is False
    assert plan["phases"][2]["cases"] == ["S0", "S1", "S2", "S3", "S4"]
    assert cases["S4"]["state"] == "conditional"
    assert cases["S4"]["devices"] == 8
    assert cases["S0"]["sparse_steps"] == []
    assert cases["S0"]["lane"] == cases["S1"]["lane"]
    assert cases["W1"]["devices"] == 16
    assert cases["W1"]["expected_forwards"] == 10
    assert cases["C5-A0-o22"]["expected_updates"] == 20
    assert cases["W7"]["state"] == "deferred-implementation"


def test_sparse_receipt_rejects_dense_fallback_and_missing_rank(tmp_path):
    case = load_plan()["S2"]
    records = [
        dict(
            request_id="matched",
            rank=rank,
            step=step,
            num_steps=4,
            status="returned",
            calls={
                "mindiesd.sparse_attention": int(step in (1, 2)) * 40,
                "dense_executor": int(step in (0, 3)) * 40,
            },
            layout=dict(
                video_span=dict(start=1210, latent_shape=[107, 24, 42]),
                text_rows=4,
                audio_rows=1206,
                live_rows=109066,
                padded_rows=109120,
            ),
            **case["backend_options"],
        )
        for rank in range(8)
        for step in range(4)
    ]
    log = tmp_path / "server.log"

    def write(rows):
        unrelated = dict(records[0], request_id="other", status="error")
        log.write_text(
            "\n".join(
                "INFO " + MARKERS["sparse"] + json.dumps(row)
                for row in [unrelated, *rows]
            )
        )

    write(records)
    result = validate_receipts(case, log, "matched")
    assert result["native_profile_required"]
    assert len(result["records"]) == 32
    write(records[:-1])
    with pytest.raises(ValueError, match="one receipt per rank and step"):
        validate_receipts(case, log, "matched")
    records[1]["calls"] = {"mindiesd.sparse_attention": 0, "dense_executor": 40}
    write(records)
    with pytest.raises(ValueError, match="unexpected dense/sparse call"):
        validate_receipts(case, log, "matched")


def test_chunk_checks_absolute_coverage():
    case = load_plan()["C3-A0-o22"]
    row = {
        "chunks": [
            dict(
                chunk=index,
                frames=frames,
                audio_grid=audio,
                guide_video_t=guide_v,
                guide_audio_t=guide_a,
                committed_video_t=video_t,
                committed_audio_t=audio[-1],
                scheduler_updates=4,
                dit_evaluations=4,
                memory_variant="A0",
                persistent_references=[],
                persistent_reference_tokens=0,
            )
            for index, (frames, audio, guide_v, guide_a, video_t) in enumerate(
                [
                    ([0, 141], [0, 235], 0, 0, 42),
                    ([119, 260], [198, 433], 7, 37, 77),
                    ([238, 362], [397, 603], 7, 36, 107),
                ]
            )
        ]
    }
    assert len(check_chunk(case, row)) == 3
    row["chunks"][-1]["committed_audio_t"] = 602
    with pytest.raises(ValueError, match="AV grid mismatch"):
        check_chunk(case, row)


def test_window_receipts_validate_geometry_and_distinguish_global_steps():
    case = load_plan()["W1"]
    windows = dict(
        mode="L",
        dit_evaluations=3,
        fusion="linear",
        offset=0,
        video_ranges=[[0, 38], [35, 73], [70, 107]],
        video_right_weights=[[0.2, 0.5, 0.8]] * 2,
        audio_ranges=[[0, 211], [194, 412], [395, 603]],
        audio_right_weights=[[0.5] * 17] * 2,
    )
    row = {
        "steps": [
            dict(step=0, mode="G", dit_evaluations=1),
            *[dict(windows, step=step) for step in (1, 2, 3)],
        ]
    }
    assert len(check_window(case, row)) == 4
    row["steps"][1]["video_right_weights"] = [[0.2, 0.5, 1.1]] * 2
    with pytest.raises(ValueError, match="invalid video overlap or weights"):
        check_window(case, row)


def test_half_overlap_receipt_cannot_pass_as_half_window():
    cases = load_plan()
    steps = []
    for step, (offset, ranges) in enumerate(expected_video_seams(cases["W3"]["env"])):
        steps.append(
            dict(
                step=step,
                mode="L",
                dit_evaluations=3,
                fusion="linear",
                offset=offset,
                video_ranges=ranges,
                video_right_weights=[[0.5] * 3] * 2,
                audio_ranges=[
                    [0, 211 + offset],
                    [194 + offset, 412 + offset],
                    [395 + offset, 603],
                ],
                audio_right_weights=[[0.5] * 17] * 2,
            )
        )
    assert len(check_window(cases["W3"], {"steps": steps})) == 4
    with pytest.raises(
        ValueError, match="video offset or boundaries differ from half-window"
    ):
        check_window(cases["W4"], {"steps": steps})


def test_timing_keeps_slow_samples_and_excludes_warmup(tmp_path):
    cases = load_plan()
    timing = Path(tmp_path, "cases", "W1", "timing.json")
    timing.parent.mkdir(parents=True)
    timing.write_text(
        json.dumps(
            {
                "contract": {"source_sha": cases["W1"]["source_base"]},
                "samples": [
                    {"phase": "warmup", "client_e2e_s": 100},
                    {"phase": "measured", "client_e2e_s": 20},
                    {"phase": "measured", "client_e2e_s": 50},
                    {"phase": "measured", "client_e2e_s": 25},
                ],
            }
        )
    )
    results = summarize(tmp_path, cases)
    assert results["W1"]["timings"]["client_e2e_s"] == dict(
        n=3, median=25, mean=95 / 3, max=50, samples=[20, 50, 25]
    )
    assert results["W2"] == {"status": "pending"}


def test_media_checks_exact_video_geometry_and_complete_audio():
    video = dict(
        codec_type="video",
        width=1344,
        height=768,
        avg_frame_rate="24/1",
        nb_read_frames="362",
        duration="15.083333",
        start_time="0",
    )
    audio = dict(
        codec_type="audio",
        sample_rate="32000",
        nb_read_frames="472",
        duration="15.083333",
        start_time="0",
    )
    assert check_media([video, audio])["media_check"] == "passed"
    with pytest.raises(ValueError, match="duration"):
        check_media([video, dict(audio, duration="14")])
    with pytest.raises(ValueError, match="video frame count"):
        check_media([dict(video, nb_read_frames="361"), audio])


def test_client_records_only_complete_media_and_pins_timing_contract(tmp_path):
    class Client:
        def generate(self, payload, output, _cancelled):
            assert payload["seed"] == 1101
            assert payload["vae_decoder"] == "light"
            output.write_bytes(b"mock media")
            return {"id": "request"}

    contract = tmp_path / "contract.json"
    contract.write_text(
        json.dumps({"source_sha": "1" * 40, "checkpoint_manifest_sha256": "a" * 64})
    )
    args = SimpleNamespace(
        artifact_root=tmp_path,
        contract=contract,
        phase="warmup",
        prompt="test",
        seed=1101,
        quality=None,
    )
    cases = load_plan()
    assert run_client(cases["W1"], args, Client())["media"] == "video/warmup-001.mp4"
    assert summarize(tmp_path, cases)["W1"]["status"] == "awaiting-measurement"
    args.phase = "measured"
    assert run_client(cases["W1"], args, Client())["media"] == "video/measured-002.mp4"
    assert summarize(tmp_path, cases)["W1"]["timings"]["client_e2e_s"]["n"] == 1
    contract.write_text(
        json.dumps({"source_sha": "2" * 40, "checkpoint_manifest_sha256": "a" * 64})
    )
    with pytest.raises(ValueError, match="timing contract differs"):
        run_client(cases["W1"], args, Client())
