# Entry points (CLAUDE.md Section 5.1). smoke and fallback need a GPU; test and figures run on a CPU.
# On GAIVI, submit slurm/smoke.sbatch or slurm/fallback.sbatch instead of running these on the login node.
DATE := $(shell date +%F)

.PHONY: test smoke fallback figures

test:            ## unit tests (CPU, under a minute)
	python -m pytest -q tests

smoke:           ## end-to-end smoke test, under 10 minutes on one GPU (HF generate backend)
	python -m loradiv.smoke --backend hf

fallback:        ## reduced-scale study, under 2 hours on one GPU
	python -m loradiv.fallback

figures:         ## presentation figures from the committed analysis outputs
	python -m loradiv.analysis.presentation_figures --out analysis/$(DATE)_presentation_figures
