.PHONY: all evolve cohort analysis test clean

all: evolve cohort analysis

evolve:            ## train the NCA (writes data/genome.npy)
	uv run python -m aging_cohort.evolve --gens 800 --pop 64

cohort:            ## simulate the cohort (writes data/cohort.csv, trajectories.csv, maps.npz)
	uv run python -m aging_cohort.cohort --n 60 --lifespan 1000

analysis:          ## run all statistics and figures (writes reports/results.md)
	uv run python -m aging_cohort.analysis

test:
	uv run pytest -q

clean:
	rm -f data/cohort.csv data/trajectories.csv data/maps.npz reports/results.md reports/figures/*.png
