#!/usr/bin/env python3
"""Fill job_template.yaml to evaluate one finished arm whose training job/pod is
already gone (its checkpoint lives on the persistent volume). Usage:
  python3 gen_eval_job.py <arm> <seed>
Writes the job YAML to jobs_eval/<job_name>.yaml; does not submit it.
"""
import pathlib
import sys

SUP = "${SUP:-/workspace/xiamen_sci_supplement}"
TEMPLATE = pathlib.Path(f"{SUP}/job_template.yaml").read_text()

arm = sys.argv[1]
seed = sys.argv[2] if len(sys.argv) > 2 else "42"
job_name = f"bfrsupp-eval-{arm.replace('_', '-')}-s{seed}"
command = f"SEED={seed} bash {SUP}/eval_only.sh {arm}"
artifact_dir = f"{SUP}/eval/{arm}_seed{seed}"

yaml = (TEMPLATE
        .replace("${JOB_NAME}", job_name)
        .replace("${COMMAND}", command)
        .replace("${ARTIFACT_DIR}", artifact_dir))
out_dir = pathlib.Path(f"{SUP}/jobs_eval")
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / f"{job_name}.yaml").write_text(yaml)
print(job_name)
