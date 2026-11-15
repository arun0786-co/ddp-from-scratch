"""The CUDA side is tested on the GPUs by src/test.cu (exact all-reduce sums, and data-parallel
training equal to one GPU). These tests cover the report on a small synthetic run."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import report  # noqa: E402


def fake_run(d):
    d.mkdir()
    ar = ["algorithm,gpus,bytes,ms,bus_gb_per_s,peer_links"]
    for g in (2, 4):
        for b in (4096, 16384):
            for a, gbs in (("naive", 1.0), ("ring", 4.0), ("nccl", 8.0)):
                ms = b * 2 * (g - 1) / g / (gbs * 1e6)
                ar.append(f"{a},{g},{b},{ms},{gbs},0")
    (d / "allreduce.csv").write_text("\n".join(ar) + "\n")
    tr = ["gpus,local_batch,algorithm,overlap,step_ms,samples_per_s,parameters"]
    for local in (128, 512):
        tr.append(f"1,{local},none,0,10,{local * 100},1000")
        for a in ("naive", "ring", "nccl"):
            for ov in (0, 1):
                tr.append(f"4,{local},{a},{ov},20,{local * 4 * 50 * (1 + ov)},1000")
    (d / "training.csv").write_text("\n".join(tr) + "\n")


def test_summary_and_figures(tmp_path, monkeypatch):
    run = tmp_path / "gpu_x4"
    fake_run(run)
    monkeypatch.setattr(report, "FIGURES", tmp_path / "figures")
    monkeypatch.setattr(report, "SUMMARY", tmp_path / "summary.md")
    report.main(run, quiet=True)
    text = (tmp_path / "summary.md").read_text()
    # 4 GPUs at 2x the per-step time of 1 GPU with 4x the samples: 2x speedup, 50% efficiency
    assert "| 128 | 4 GPUs, ring | 20.00 | 25,600 | 2.00x | 50% |" in text
    assert "| 4 | 1.00 | 4.00 | 8.00 |" in text  # largest message by GPU count
    assert {p.name for p in (tmp_path / "figures").iterdir()} == {"allreduce.png", "training.png"}
