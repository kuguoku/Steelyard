# Steelyard

**Fine-tuning Qwen3-4B for open-ended earnings analysis**  
Zhang Chun, Yujie He and Hongran Wang · MDS5110 · CUHK-Shenzhen

[Read the paper](report.pdf) · [Test inputs](data/test.jsonl) · [Training recipe](TRAINING.md) · [Environment and checkpoint hashes](environment.json)

Does fine-tuning help a model find better evidence in a long annual report, explain the evidence more clearly, or both? We gave each model the same tools and up to four calls to investigate a company before writing a review in Chinese.

Across 30 unseen firms, **Steelyard won 25 of 30 written comparisons against Qwen3-4B**, with a mean advantage of **1.393 points out of 10**. Supervised fine-tuning improved evidence use. After further training with ArenaRL ranking rewards, the largest improvement was in writing clarity.

## Reproduce the results

Use Python 3.12 with the standard library. No GPU, model download, API key or package installation is needed. After cloning or extracting the repository, run the last command from its root.

```sh
git clone https://github.com/kuguoku/Steelyard.git
cd Steelyard
python replay.py
```

The replay runs offline. It checks that all four models saw the same starting inputs, verifies the firm splits, reconstructs each evaluation prompt and checks its hash. It scores both orders of each pair using the recorded judge responses. It also reconstructs the training tournaments and checks each reward against the optimizer logs. A mismatch stops the run.

| Comparison | Full trajectory W/L/T | Mean gap | Text only W/L/T | Mean gap |
| --- | ---: | ---: | ---: | ---: |
| ArenaRL vs Base | 27/1/2 | +2.097 | 25/4/1 | +1.393 |
| SFT vs Base | 26/3/1 | +1.875 | 22/8/0 | +1.130 |
| CPT + SFT vs SFT | 12/16/2 | −0.280 | 18/12/0 | +0.513 |
| ArenaRL vs SFT | 13/10/7 | +0.083 | 17/12/1 | +0.205 |

Wins, losses and ties are for the first model. Each gap is the first model's mean score minus the second model's in the same pairing. Full comparisons give equal weight to search and writing. Text comparisons hide the tool log and provide both reviews' evidence for verification. The two views use different scoring rubrics.

**Why do the CPT results change across views?** CPT + SFT won 18 of 30 text comparisons against SFT. When the judge also saw the tool trace, CPT + SFT scored 0.35 points higher on writing and 0.91 lower on evidence gathering. The two components carry equal weight, leaving CPT + SFT 0.280 points behind overall. The tool rejected 65 of 119 CPT + SFT requests as duplicates, compared with 50 of 120 for SFT. The CPT branch used 100 continued-pretraining steps and 181 supervised steps, while SFT used 362 supervised steps. This comparison cannot isolate the effect of continued pretraining.

## Three evaluations

1. **Select a checkpoint.** [Validation records](results/validation) cover a round robin on 12 firms. SFT step 362 won 18 of 24 comparisons. The folder also contains the comparison between the final model and SFT. See Table 1.
2. **Assign training rewards.** [Training records](results/training) contain 362 supervised updates, 50 ranking updates and 200 candidates with 600 judgments. The first tournament, for firm 603823, shows the four trajectories in Figure 3.
3. **Evaluate on new firms.** [Test records](results/test) contain 120 reviews with tool calls. Four pairs on 30 firms, each scored in two views and both orders, yielded 480 judgments. Replay estimates USD 19.79 for these judgments from recorded token counts and rates. Replay prints the numbers for Table 2 and Figure 4 and checks the subset with identical tool traces. On those 21 firms, ArenaRL won 13 text comparisons against SFT, lost seven and tied one.

## Data card

The task asks a model to identify a material operating change and explain its effect on earnings. [The 30 frozen test cases](data/test.jsonl) contain the exact starting observations in Chinese, including the task, searchable years and initial figures. Each [trajectory](results/test) includes the evidence the model actually retrieved. Page references follow physical PDF pages.

| Split | Selection and sources |
| --- | --- |
| [Continued pretraining](data/cpt_firms.json) | 300 annual reports and 121 brokerage research excerpts covering 300 firms. The CPT branch uses these before supervised fine-tuning. |
| Supervised | 2,350 examples from 653 reports in 2019–2022 covering 298 firms. These include CFQA questions, tool demonstrations and financial writing examples drafted with ChatGPT using supplied evidence. |
| [Preference training](data/ready/grpo_review.jsonl) | 50 filings from 49 firms in 2020–2022. Of these, 41 appear in supervised questions or tool examples. None is the target of a supervised full review. |
| [Validation](data/validation/manifest.json) | 12 firms for FY2022 with prior-year filings available. The validation set determines checkpoint selection. |
| [External test](data/history/reports.jsonl) | 30 FY2025 targets, ten firms each from frozen CSI 300, CSI 500 and CSI 1000 lists. The manifest records all 150 filings from FY2021–2025 available for retrieval. |

Supervised and preference training cover [303 firms](data/train_firms.json). The CPT corpus adds 41 firms for a total of 344. Training, validation and test companies are disjoint. The external sample is small and includes well-known firms. Extraction can separate a financial figure from its unit. Judge preferences measure relative review quality and can miss factual errors.

## What the release covers

The public files support exact replay of the reported comparisons. They include the evaluation inputs, recorded observations, code, model outputs, judgments and [run settings](config.json). Original filings, brokerage research, the complete training corpus and model weights are excluded. The [recipe](TRAINING.md) explains how to rebuild the external search index from the original annual reports and which inputs are needed to train again. New generations and new judge responses may differ from the saved records.
