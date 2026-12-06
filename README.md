# Emergence Scores and Emergeing Areas

Scripts here are for computing emergence scores for fields in
Web of Science (WoS) data set. **Data files are not included**.

---

## Requirements

The required python packages and their versions with which our package was developed and tested are reported in the file requirements.txt. There is no need for installation. Please simply download the package, and run the data pre-processing and the main emergence scoring file as explained below.


## Data

This package runs on two intpus. Each input is detailed below, with examples for running the package for year 1993:

- ***(needed for convergence scores)*** Emeddings obtained by running the [expert-aware deepwalk algorithm](https://github.com/jsourati/accelerate-discoveries)
on WoS data: to obtain the embedding of keywords used in a given year `yr`, we created the author-keyword hypergraph needed by the expert-aware deepwalk using the default parameters of that algorithn and `alpha=1` over all publications between years `yr-5` and `yr`. Note that this has to have been done before running the package. In order to compute the *convergence score*, the package will need have access to embeddings and their pairwise distances for the past three years. Hence, for obtaining the scores for a given year `yr`, the package will look for folders named after years `yr`, `yr-1`, `yr-2` and `yr-3`. In each folder, there should be at least two files: 
    - `embeddings.pkl`, a dataframe with at least columns `Keyword` and `Embedding`, where the former includes the keyword string, and the latter includes an array of numbers representing its embeddings
    - `distances.pkl`, a symmetric `nxn` matrix including pre-computed distances between all pairs of embeddings. Order of rows in the embeddings dataframe (saved in `embeddings.pkl`) and rows/columns of the distances matrix should completely match.
- ***(needed for frequency growth and prevalence scores)*** A dictionary of dataframes with keys `yr`, `yr-1`, ..., `yr-5` (hence, for 1993 example: 1993, 1992, ..., 1988), each of which has at least the following columns: 
    - `subject`: subfield in which the keyword is counted  
    - `keyword`: keyword name string 
    - `count`: count of mentions detected for `keywrod` in the `subject`
    
Here's the head of such dataframe for 1993:

|   pubyear | subject                          | keyword              |   count |
|----------:|:---------------------------------|:---------------------|--------:|
|      1993 | chemistry, organic               | synthesis            |      53 |
|      1993 | chemistry, physical              | materials properties |      15 |
|      1993 | clinical neurology               | embolism             |      17 |
|      1993 | engineering                      | fouling              |      31 |
|      1993 | environmental sciences & ecology | sediments            |      58 |

This dictionary should be saved inside the folder that is associated with the target year and should be named `topic_cnts_dict.pkl`. For our 1993 example, it will be `1993/topic_cnts_dict.pkl`.

**Note-1:** Keywords in dataframes corresponding to previous years `yr-1`, ..., `yr-5` (1992, 1991, ..., 1988) should be a subset of keywords in the target year `yr` (1993).

**Note-2:** The file `WOS_Subfields.tsv` is needed to map each subject to a high-level field (say,`neurosciences & neurology` to Medicine and Biology). The package assumed that this file is located in the data directory, outside the year folders.


Putting everything together, we will need the following ingredients in the data folder:

| File | Description |
|------|-------------|
| `WOS_Subfields.tsv` | Mapping between WoS subjects and broader fields (columns `subfields`, `fields`) |
| `<year>/embeddings.pkl` | Keyword embeddings obtained from expert-aware discovery predictor trained on WoS. Most important columns are `Keyword` (str) and `Embedding` (array of float with length 200) |
| `<year>/distances.pkl` | Pairwise keyword distance matrix for the `<year>` |
| `<year>/topic_cnts_dict.pkl` | (only if`<year>` is the target year) dictionary of count dataframes for the most recent five years preceding the target year |


For running the package for year 1993, the folder should be organized as the following: 

```
data/
├── WOS_Subfields.tsv
├── 1990/
│   ├── embeddings.pkl
│   └── distances.pkl
├── 1991/
│   ├── embeddings.pkl
│   └── distances.pkl
├── 1992/
│   ├── embeddings.pkl
│   └── distances.pkl
├── 1993/
│   ├── topic_cnts_dict.pkl
│   ├── embeddings.pkl
│   └── distances.pkl
```


## Usage

Run the script `emergent_areas_analysis.py` for each target year, which will compute the following metrics for each keyword (and for each WoS field separately):

- **Convergence**: change in average embedding distance within the keyword's area over the last three years (length of this time window can be modified by changing the input argument `m` of `load_dists_embs`, a method for class `EKA` defined in `utils.py`, from its default value (=3) to something else)
- **Frequency Growth**: exponential growth coefficient of its frequency over the last five years
- **Fit quality**: R² of the exponential fit, which is to make sure that the pattern is similar enough to exponential trend
- **Prevalence**: the keyword's share of total keyword counts in the field in the target year `yr`

Keywords are ranked by the average ranking using metrics above, and the top 1% of keywords are selected as the emerging areas.
Example:

```bash
python3 emergent_areas_analysis.py --input data/ --output results/ --year 2000
```


## Output

For each field, there will be a json file saved in the output directory containing a list of lists. Each list will be a selected emerging area with 25 keywords, such that the last keyword is the central keyword and the rest are its nearest neighbors defnining the area. There will also be `stats.json` summarizing the results.


## Example

A small version of our data required for running the package for year 1993 is saved in folder `data/`. Create a `results/` folder and run the package simply by chaning `2000` to `1993` in the example above. 

The package should run in less than 5 minutes in a standard machine.

**NOTE:** The example data saved here is a small subset of the actual data. The outputs shouldn't be interpretted or compared with the findings reported in our paper.