"""Run and archive both required Project 2 dense baseline cases."""
import json
import os
import shutil
import subprocess
import sys

import yaml

from run_swa_evaluation import ARTIFACTS, HARDWARE, ROOT, SOURCE, source_revision


def main():
    archive = ARTIFACTS / "dense_baseline"
    default_output = ARTIFACTS == ROOT / "artifacts"
    configs = ROOT / "configs/model-config/project2" if default_output else archive / "configs"
    working_dir = ROOT if default_output else archive
    configs.mkdir(parents=True, exist_ok=True)
    archive.mkdir(parents=True, exist_ok=True)
    metadata = {
        "commit": source_revision(),
        "python": sys.version,
        "hardware": HARDWARE.relative_to(ROOT).as_posix(),
        "batch": 16,
        "prompt_tokens": 8192,
        "output_tokens": [128, 256],
    }
    (archive / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    for output in (128, 256):
        model = yaml.safe_load(SOURCE.read_text(encoding="utf-8"))
        params = model["model_param"]
        params["attention"].pop("window", None)
        params.update(global_batch_size=16, seq_len=8192 + output, decode_len=output)
        config = configs / f"gemma_3_4b_dense_b16_s8192_o{output}.yaml"
        config.write_text(yaml.safe_dump(model, sort_keys=False), encoding="utf-8")
        case = archive / f"output_{output}"
        case.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(ROOT / "run_perf.py"), "--hardware_config", str(HARDWARE),
                   "--model_config", str(config)]
        print(f"Running output={output}", flush=True)
        with (case / "console.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=working_dir, stdout=log, stderr=subprocess.STDOUT,
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
        if result.returncode:
            raise SystemExit(f"Run failed; see {case / 'console.log'}")
        shutil.copytree(working_dir / "output/LLM", case / "LLM", dirs_exist_ok=True)
        shutil.copy2(config, case / config.name)
        print(f"Saved {case}", flush=True)


if __name__ == "__main__":
    main()