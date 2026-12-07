# NYC Subway Crime and Ridership Analysis

Which NYC subway stations have the most crime per rider, and how did that change from 2019 to 2022?

Capstone project, M.S. in Data Science, CUNY School of Professional Studies (2024).

| | |
|---|---|
| **Live dashboard** | [Open the Streamlit app](https://capstonedata-fbvy2dwbda5hytdqqqwye9.streamlit.app/) (may take about 30 seconds to wake up) |
| **Presentation** | [Watch on YouTube](https://www.youtube.com/watch?v=lHgX__rMGmE) |
| **Tools** | Python, pandas, NumPy, scikit-learn, fuzzywuzzy, Plotly, Streamlit |

## Contents

1. [Key results](#key-results)
2. [Data](#data)
3. [Method](#method)
4. [Limitations](#limitations)
5. [Repository files](#repository-files)
6. [Run the dashboard locally](#run-the-dashboard-locally)

## Key results

| | 2019 | 2022 |
|---|---:|---:|
| Stations matched to ridership | 307 | 309 |
| Complaints at matched stations | 10,010 | 9,160 |
| Median crimes per million riders | 6.2 | 10.2 |

- Median crimes per million riders rose about **1.6x** from 2019 to 2022.
- At the 307 stations matched in both years, ridership fell about 40%, while complaints fell about 9%.
- **Atlantic Av** (Brooklyn) and **Broad Channel** (Queens) had the highest crime per rider in both years.
- Grand larceny was the most common felony in both years: about 30% of felony complaints in 2019 and 28% in 2022.

## Data

| Dataset | Source | What I used |
|---|---|---|
| NYPD Complaint Data Historic | [NYC Open Data](https://data.cityofnewyork.us/Public-Safety/NYPD-Complaint-Data-Historic/qgea-i56i) (8M+ records) | Complaints at subway locations, 2019 and 2022 |
| MTA annual subway ridership by station | `2023 Subway Tables.csv` (covers 2018 to 2023) | The 2019 and 2022 columns |

## Method

**1. Clean and match** (`Cluster_Cleaning.ipynb`)
- Standardized station names in both datasets.
- Matched complaint stations to ridership stations with fuzzy string matching (`fuzzywuzzy`).
- Dropped stations that could not be matched.

**2. Measure** (`KMEanscluster.ipynb`)
- Counted complaints per station.
- Divided by annual ridership to get **crimes per million riders**, so busy and quiet stations can be compared fairly.

**3. Cluster** (`KMEanscluster.ipynb`)
- Scaled features with `StandardScaler` and ran K-Means.
- Picked the number of clusters with the elbow method and silhouette scores: 4 for 2019 and 3 for 2022.

**4. Dashboard** (`app.py`)
- Streamlit app with year, borough and severity filters, a station map and charts.
- Reruns K-Means with 4 clusters on complaint count and crimes per million riders, ordered from lowest to highest crime rate.

## Limitations

- Fuzzy matching can pair a complaint with the wrong station.
- Ridership is an annual total, so the results say nothing about time of day.
- Only two years are compared.

## Repository files

**Code**

| File | Purpose |
|---|---|
| `Cluster_Cleaning.ipynb` | Filtering, name cleaning, fuzzy matching, merging |
| `KMEanscluster.ipynb` | Crimes per million riders and K-Means clustering |
| `app.py` | Streamlit dashboard |
| `requirements.txt` | Packages for the dashboard |

**Data**

| File | Purpose |
|---|---|
| `2023 Subway Tables.csv` / `.xlsx` | MTA annual ridership by station |
| `cleaned_stations_df.csv` | NYPD subway complaints after first cleaning |
| `clean_cluster_2019.csv` | 2019 complaints matched to ridership |
| `clean_cluster.csv` | 2022 complaints matched to ridership |
| `cleaned_stations.csv` | Earlier cleaned complaint file, not used by the notebooks or app |

**Output**

| File | Purpose |
|---|---|
| `station_danger_analysis.html` | Saved interactive map of stations |

## Run the dashboard locally

```
pip install -r requirements.txt
streamlit run app.py
```

## Author

Al Haque · [LinkedIn](https://www.linkedin.com/in/al-haque) · [GitHub](https://github.com/AldataSci)
