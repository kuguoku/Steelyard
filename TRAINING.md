# Training and inference

The paper uses Qwen/Qwen3-4B, one RTX 5090, BF16, seed 42 and rank-16 LoRA. [Run settings](config.json) cover the SFT, CPT, CPT–SFT and ArenaRL runs and the final evaluation. [Environment metadata](environment.json) includes the SHA-256 of each adapter weight file and the API model IDs and call dates. The base configuration hash covers the configuration only. The upstream base revision was not logged.

For the published tables, use [offline replay](README.md#reproduce-the-results). Everything below is optional and requires additional inputs.

## Rebuild the external index for new reviews

1. Obtain the 150 full Chinese annual reports listed in [the frozen manifest](data/history/reports.jsonl) from the issuer filings on [CNINFO](https://www.cninfo.com.cn/) or the relevant exchange. Match the stock code, publication date, report year and full title in `member`. Choose the original PDF matching the recorded CRC-32. The summary and revised editions can differ.
2. Save each PDF at `data/history/pdf/<doc_id>.pdf`, for example `data/history/pdf/600519_2021_ar.pdf`. Keep the supplied manifest. The parser checks the files and applies the [document-specific corrections](data/history/reviewed.json) during indexing.
3. In a fresh clone, build the index and check that it returns 30 test cases. Indexing refreshes `data/external_quality.jsonl`. PDF extraction may vary with library version.

```sh
python -m pip install "pymupdf>=1.25,<3"
python -m steelyard.history --jobs 3
python -m steelyard.corpus external
python -c "from steelyard.evaluate import ensure_external; print(len(ensure_external()))"
```

With Python 3.12, Linux, CUDA and access to the base model, generate reviews using the rebuilt index. This command writes new outputs separately and makes no judge calls. Add `--adapter <directory>` for a trained LoRA adapter and choose a new output file.

```sh
python -m pip install -r requirements.txt
python -m steelyard.evaluate --split external --history --no-quant --length 6144 --generation 1024 --tool-steps 4 --out runs/base-rebuilt.json
```

## Original training recipe

The following commands document the original runs. They require the team's full prepared data folder in a separate working copy. It contains the SFT dialogs, annual-report and brokerage CPT text, training and validation indices, and their audit records. We exclude these materials from the public release because they include third-party text and contact details. The original 1,000 QA examples were drawn from CFQA. For the CPT comparison, brokerage research makes up 12.5% of the sampled windows.

The original run settings are in `config.json`, with machine-specific paths replaced by the model ID and relative paths. Names such as `--reward-v2` are original code identifiers for the ArenaRL implementation. Use a fresh directory for outputs. In Bash, first restore and verify the inputs, then install the GPU dependencies.

```bash
python -m steelyard.setup_data
python -m pip install -r requirements.txt
r=runs/5090_42
sft=(--input data/ready/sft_v2.jsonl data/ready/sft_agent.jsonl --lr 5e-5 --length 4096 --accum 8 --eval-every 181 --eval-history --judge deepseek-v4-pro --seed 42 --rank 16 --no-quant)
python -m steelyard.train sft "${sft[@]}" --out "$r/sft" --steps 362
```

The validation round robin and the external test both include a continued pretraining (CPT) branch. The selected SFT model starts directly from Qwen3-4B.

```bash
python -m steelyard.train cpt --input data/ready/cpt.jsonl data/ready/cpt_analyst.jsonl --broker-share 0.125 --out "$r/cpt" --steps 100 --accum 8 --length 2048 --lr 5e-5 --save-every 25 --judge deepseek-v4-pro --no-quant
python -m steelyard.train sft "${sft[@]}" --adapter "$r/cpt/final" --out "$r/cpt_sft" --steps 181
```

The following commands send inputs to a paid judge. They require `DEEPSEEK_API_KEY` in the environment. The original run selected SFT step 362, trained for 40 updates and finished the same pass at update 50. Fresh sampling and hosted judges can yield different outputs.

```bash
python -m steelyard.start_selection --online-judge
a="$r/grpo_v2_paper_deepseek-v4-pro_n4_k1"
rl=(--adapter "$r/sft/step-362" --input data/ready/grpo_review.jsonl --db data/ready/train.sqlite --reward-v2 --swap --group 4 --groups-per-update 1 --kl-beta 0.01 --tool-steps 4 --length 6144 --generation 1024 --history --lr 1e-6 --save-every 5 --eval-every 20 --eval-history --judge deepseek-v4-pro --online-judge --seed 42 --rank 16 --no-quant)
python -m steelyard.train agent-grpo "${rl[@]}" --steps 40 --out "$a" --max-judge-calls 600
python -m steelyard.train agent-grpo "${rl[@]}" --steps 50 --one-pass --finish-pass-from "$a" --out "${a}_pass50" --max-judge-calls 624
```

Generate reviews on the fixed external split with greedy decoding. These commands produce new trajectories in `runs/` and make no judge calls. The saved judgments in `results/` apply only to the original trajectories.

```bash
test_args=(--split external --history --no-quant --length 6144 --generation 1024 --tool-steps 4)
python -m steelyard.evaluate "${test_args[@]}" --out runs/base.json
python -m steelyard.evaluate "${test_args[@]}" --adapter "$r/sft/step-362" --out runs/sft.json
python -m steelyard.evaluate "${test_args[@]}" --adapter "$r/cpt_sft/step-181" --out runs/cpt_sft.json
python -m steelyard.evaluate "${test_args[@]}" --adapter "${a}_pass50/step-50" --out runs/arena.json
```
