# Emergence Scores and Emergeing Areas

Scripts here are for computing emergence scores for fields in
Web of Science (WoS) data set. **Data files are not included**.

---

## Requirements

The required python packages and their versions with which our package was developed and tested are reported in the file requirements.txt. There is no need for installation. Please simply download the package, and run the data pre-processing and the main emergence scoring file as explained below.


## Data

This package runs on the embeddings computed from running the [expert-aware deepwalk algorithm](https://github.com/jsourati/accelerate-discoveries)
on WoS data. To obtain the embedding of keywords used in a given year `yr`, create the author-keyword hypergraph needed by expert-aware
deepwalk using the default parameters and `alpha=1` over all publications between years `yr-5` and `yr`. We also assume all pairwise distances are pre-computed
and saved for all keywords of different years. This algorithm also assumes that the year-wise keyword counts are already computed and stored in `keywords_per_subject_per_year.parquet`.

The pipeline expects the following inputs:

| File | Description |
|------|-------------|
| `keywords_per_subject_per_year.parquet` | Keyword counts with columns `pubyear` (int), `subject` (str, WoS subject category), `keyword` (str), `count` (int, number of papers in that subject and year using the keyword) |
| `WOS_Subfields.tsv` | Mapping between WoS subjects and broader fields (columns `subfields`, `fields`) |
| `<year>/embeddings.pkl` | Keyword embeddings obtained from expert-aware discovery predictor trained on WoS. Columns are `ID` (str), `Keyword` (str), `Embedding` (array of float with length 200), `Frequency` (int) |
| `<year>/distances.pkl` | Pairwise keyword distance matrix for the `<year>` |


`<year>/embeddings.pkl` includes embedding vectors of all keywords with frequency of at least 100 in `<year>`, 
and `<year>/distances.pkl` includes all pairwise distances of keywords included in `<year>/embeddings.pkl`.

**Note:** Keyword IDs are obtained by passing over keywords of all years included in our analysis once, making sure to assign each keyword an
ID of form `k<ID>` (e.g., `k1`, `k107667`, etc.) that is unique across all the years.

All inputs are placed in one data directory, organized by year: 

```
data/
├── WOS_Subfields.tsv
├── 1993/
│   ├── topic_cnts_dict.pkl   # created by step 1
│   ├── embeddings.pkl
│   └── distances.pkl
├── 1994/
│   └── ...
└── ...
```

To analyze year *t*, folder `t/` needs all three files, and folders
`t-1`, `t-2`, `t-3` need `embeddings.pkl` and `distances.pkl`.

## Usage

### Step 1 — Prepare keyword count tables

For keywords involved in a year `t`, extract and save counts (and subjects) for all years in a 5-year time window (`t-5` and `t`).
(see `data_preprocessing.ipynb`)

### Step 2 — Rank emerging keywords

Run the script `emergent_areas_analysis.py` for each year, which will compute the following metrics for each keyword (and for each WoS field separately):

- **Convergence**: change in average embedding distance within the keyword's area over recent years
- **Growth**: exponential growth coefficient of its frequency over the last five years
- **Fit quality**: R² of the exponential fit (this is just to make sure that the pattern is similar enough to exponential trend)
- **Share**: the keyword's share of total keyword counts in the field in year *t*

Keywords are ranked by the average ranking using metrics above, and the top 1% of keywords are selected as the emerging areas.
Example:

```bash
python3 emergent_areas_analysis.py --input data/ --output results/ --year 2000
```

## Output

For each field, there will be a json file saved in the output directory containing a list of lists. Each list will be a selected emerging area with 25 keywords, such that the last keyword is the central keyword and the rest are its nearest neighbors defnining the area. There will also be `stats.json` summarizing the results.


