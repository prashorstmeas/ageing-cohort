.PHONY: all evolve cohort analysis test clean

all: evolve cohort analysis

evolve:            ## train all three lineages (writes data/genome_<lineage>.npy)
	uv run python -m ageing_cohort.evolve --lineage homeostatic --prepattern 1.5 --gens 1000 --pop 96 --sigma 0.3 --workers 28
	uv run python -m ageing_cohort.evolve --lineage direct --prepattern 3.0 --gens 1000 --pop 96 --sigma 0.3 --workers 28
	uv run python -m ageing_cohort.evolve --lineage naive --prepattern 3.0 --noise 0 --gens 1000 --pop 96 --sigma 0.3 --workers 28

cohort:            ## simulate the cohort (writes data/cohort.csv, trajectories.csv, maps.npz)
	uv run python -m ageing_cohort.cohort --n 60 --lifespan 1500 --workers 28

analysis:          ## run all statistics and figures (writes reports/results.md)
	uv run python -m ageing_cohort.analysis

test:
	uv run pytest -q

clean:
	rm -f data/cohort.csv data/trajectories.csv data/maps.npz reports/results.md reports/figures/*.png
