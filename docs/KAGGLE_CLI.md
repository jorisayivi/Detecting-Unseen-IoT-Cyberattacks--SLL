# Submit and inspect Kaggle jobs from your own terminal

Install and authenticate following [SETUP.md](SETUP.md). Each member uses their own account and job IDs. The owner's Share dialog grants access to private prepared/model inputs once; the official CLI handles code submission, status, logs and saved outputs.

## Check existing work first

```powershell
kaggle kernels status redaabid/iot-main-recon-s17
kaggle kernels status redaabid/iot-baseline-recon
kaggle kernels files redaabid/iot-prepare-cli/1 --page-size 200
```

The prepared version is complete and verified. Core jobs are already submitted; inspect status before duplicating them. A private input must be accessible from the submitting account. The CLI does not expose a collaborator-invitation command.

## Generate your local job folders without launching anything

```powershell
python tools/build_kaggle_jobs.py --username YOUR_KAGGLE_USERNAME --prepared-source redaabid/iot-prepare-cli/1
```

This writes 17 private folders under `artifacts/kaggle_jobs`: optional preparation, nine main GPU chunks, three ablation GPU chunks, three CPU baseline chunks and final collection. `kernel-metadata.json` contains your account ID and pinned inputs. Do not submit the preparation folder or every generated job by default. Agree on ownership from the [team handoff](TEAM_HANDOFF.md).

For an agreed main chunk, for example Recon seed 29:

```powershell
kaggle kernels push -p artifacts/kaggle_jobs/iot-main-recon-s29 --accelerator NvidiaTeslaT4 --timeout 39600
kaggle kernels status YOUR_KAGGLE_USERNAME/iot-main-recon-s29
kaggle kernels logs YOUR_KAGGLE_USERNAME/iot-main-recon-s29
```

The requested NvidiaTeslaT4 shape is T4 x2; verify actual allocation from notebook diagnostics. The app uses two independent GPU workers. It schedules for up to nine hours, with eleven hours requested for the remote run to leave startup/collection headroom. A time limit may produce partial results, not a guaranteed complete chunk.

CPU baseline folders omit GPU requests. Each runs seeds 17/29/43 for one holdout, with a 2.5-hour scheduler budget per seed. The final collector should be submitted only after its selected input outputs exist. Change its source owners if different members ran the jobs.

## Download compact results initially

```powershell
kaggle kernels output redaabid/iot-main-recon-s17 -p artifacts/kaggle_downloads/recon-s17 --file-pattern '.*(session_summary|completion|metrics|history)\.json$'
```

`session_summary.json` should have `status: complete` and nine completed fits for a main chunk; baseline/ablation counts differ. Check failed exits, missing fits and pilot status. A global completion file still expects the entire 105-fit study; missing other chunks is normal for one job.

The API may not expose useful in-progress logs immediately. Status RUNNING is not proof that an epoch or a fit has finished. Use measured epoch/pipeline timings once available, rather than claiming an exact ETA from the requested hardware.

## Resume and source identity

The current two jobs embed commit `cb37cb5eb35d7e55b2773637eebeeb7be37d1387`. To continue an interrupted existing run, pull its original notebook and metadata, keep its embedded pin/settings, attach its saved `runs/` output and set `RESUME_RUNS`. Changed source or configuration requires a fresh namespace; do not weaken identity checks.

The prepared-to-first-GPU controller has finished its handoff. Neither submitted remote job requires the laptop to remain awake. The rest of the study needs explicit submissions; no background agent is scheduling every experiment.

Official references: [CLI installation/login](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md), [job commands](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md), [input/GPU metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md).
