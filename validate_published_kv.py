"""Check published Mistral cache ratios using RAPID-LLM's memory estimator.

This is an architectural KV-storage check, not measured GPU latency validation.
Mistral 7B Table 1 supplies the model shape; its Section 2 reports an 8x cache
reduction at 32K context. The official release reports 2x at 8K context.
"""
import csv
import hashlib
import json
from pathlib import Path

import yaml

import config
from inference_timing import TimeCalculationLLMInference
import llm_util
from memory_estimation import MemoryEstimator
from run_swa_evaluation import ARTIFACTS, HARDWARE, SOURCE, write_metadata


PAPER = "https://arxiv.org/html/2310.06825v1"
RELEASE = "https://mistral.ai/news/announcing-mistral-7b/"


def main():
    archive = ARTIFACTS / "published_validation"
    configs = archive / "configs"
    archive.mkdir(parents=True, exist_ok=True)
    configs.mkdir(parents=True, exist_ok=True)
    write_metadata(archive)
    metadata_path = archive / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["source_sha256"]["validate_published_kv.py"] = hashlib.sha256(
        Path(__file__).read_bytes()).hexdigest()
    metadata["scope"] = "KV-cache storage ratios only; batch 1 and BF16 bytes chosen for absolute sizes."
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    rows = []
    for context, expected, url in ((8192, 2.0, RELEASE), (32768, 8.0, PAPER)):
        storage = {}
        for attention in ("dense", "swa"):
            document = yaml.safe_load(SOURCE.read_text(encoding="utf-8"))
            params = document["model_param"]
            params.update(model_id="mistral_7b_validation", global_batch_size=1,
                          hidden_dim=4096, num_layers=32, intermediate_size=14336,
                          vocab_size=32000, tied_embeddings=False,
                          seq_len=context + 1, decode_len=1)
            params["attention"].update(num_heads=32, kv_heads=8, head_dim=128)
            params["moe"].update(moe_intermediate_size=14336, first_k_dense_replace=32)
            if attention == "dense":
                params["attention"].pop("window")
            else:
                # Every layer is local: the interval exceeds the layer count.
                params["attention"]["window"] = {
                    "window_size": 4096, "local_global_interval": 33,
                    "last_layer_global": False,
                }
            model_path = configs / f"mistral_7b_{attention}_context{context}.yaml"
            model_path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
            model = config.parse_config(str(model_path), "LLM")
            hardware = config.parse_config(str(HARDWARE), "hardware")
            config.validate_configs(hardware, model)
            tc = TimeCalculationLLMInference(hardware, model, "LLM", output_dir=str(archive))
            shapes = llm_util.process_decode_gemm_shapes(
                tc, batch_size=1, current_seq_len=context, d_model=tc.hidden_dim,
                num_heads=tc.num_heads, kv_heads=tc.kv_heads,
                intermediate_size=tc.intermediate_size, vocab_size=tc.vocab_size,
                model_type=tc.model_type,
            )
            data = MemoryEstimator(tc).build_memory_data(
                mode="inference", batch_size=1, seq_len=1,
                gemm_shapes=shapes, kv_cache_tokens=context,
            )
            layer_bytes = data.get("kv_cache_bytes_by_layer",
                                   [data["kv_cache_bytes_per_layer"]] * tc.num_layers)
            storage[attention] = sum(layer_bytes) / 1024**3
        ratio = storage["dense"] / storage["swa"]
        assert ratio == expected, (context, ratio, expected)
        row = {
            "model": "Mistral 7B v0.1", "context_tokens": context, "window_tokens": 4096,
            "dense_kv_gib": storage["dense"], "swa_kv_gib": storage["swa"],
            "published_reduction_ratio": expected, "simulated_reduction_ratio": ratio,
            "ratio_relative_error": abs(ratio - expected) / expected,
            "source_url": url, "scope": "architecture/cache storage ratio",
        }
        rows.append(row)
        print(json.dumps(row))
    (archive / "kv_comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (archive / "kv_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sources = [
        {"title": "Gemma 3 Technical Report", "url": "https://arxiv.org/html/2503.19786v1",
         "locations": ["Section 2", "Section 5.2", "Figures 5 and 6"],
         "use": "5 local:1 global and 1024-token window; qualitative KV-memory scaling reference",
         "limitation": "Figures 5 and 6 report a text-only 2B ablation under a different configuration from the 4B A100 study."},
        {"title": "Mistral 7B", "url": PAPER, "locations": ["Table 1", "Section 2"],
         "use": "8x KV-cache reduction at 32K context and 4K window",
         "limitation": "A different model with all-local attention; this ratio check validates cache sizing, not absolute inference time."},
        {"title": "Mistral 7B official release", "url": RELEASE,
         "locations": ["Flash and Furious: Attention drift"],
         "use": "2x KV-cache reduction at 8K context; reported 2x speed improvement at 16K context/4K window",
         "limitation": "The published speed result does not specify the complete hardware, batch size and measurement protocol needed for a matched comparison with the modeled end-to-end latency."},
    ]
    (archive / "sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
