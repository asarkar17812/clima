# CLIMA: Scaling of Social Connections & Demographic Analysis

*Ayush Sarkar, May to July 2025, with the Dynamical Systems Lab at NYU. Rechecked by Claude, an AI model, in December 2026.*

This is my part of a larger project on climate change in coastal communities. It focuses on how social connections scale with population, meaning whether people in bigger U.S. counties have more Facebook friends or fewer, inside their own county and in others.

In the average county of over a million people, users have about 75 friends in other counties for every 100 in the average county of 10,000 to 30,000 (95% range 66 to 85). The gap is with friends in nearby counties, and inside their own county the difference is too close to call.

![Chart of Facebook friendships for each user in six sizes of U.S. county, from under 10,000 people to over a million, where the average county of 10,000 to 30,000 people is 100. In the same county they are 77, 100, 103, 98, 95 and 96, with no clear difference above 10,000 people. In other U.S. counties they fall from 106 to 100, 91, 89, 83 and 75.](image/README/friends-by-county-size.svg)

*Each county counts once, and only 50 have over a million people.*

## Background

CLIMA stands for "CiviL Infrastructure research for climate change Mitigation and Adaptation". The part I worked on is about flood risk and moving, and focuses on Hamilton Beach, Howard Beach and Red Hook, here in New York City. It asks whether the people you know affect whether you stay or leave after a flood, but I didn't measure that. The aim was a model of how people move, especially homeowners, and the one we started has no result.

## What I did

Meta's Social Connectedness Index (SCI), from October 2021, says how likely Facebook users in any two counties are to be friends. I combined it with Esri's 2022 estimates of the people and Facebook users in each county, and worked out the friendships inside each one and elsewhere. Meta doesn't publish the scale of its index, so these aren't counts of friends and can only be compared with each other.

From there I followed [a 2014 study of phone contacts](https://pmc.ncbi.nlm.nih.gov/articles/PMC4233681/) by Schläpfer and others. I divided by the share of people who are on Facebook, because otherwise a county where fewer people use it would seem to have fewer friendships. Then I fitted a straight line through the counties on logarithmic scales. If its slope is 1, friendships keep pace with population from smaller counties to bigger ones, and below 1 they fall behind.

<details>
<summary>The math</summary>

For counties $i$ and $j$, the index is

$\displaystyle \text{SCI} _ {ij} = c \frac{F_{ij}}{|S_i| |S_j|}$ &nbsp; and &nbsp; $\displaystyle \text{SCI} _ {ii} = c \frac{F_{ii}}{|S_i| (|S_i| - 1)}$

where $F$ is friendships, $|S_i|$ is the Facebook users in county $i$, and $c$ is the unknown scale. It is the same for every pair, so it can't change a slope. The code also divides the index by $10^9$, which can't either. Meta adds a little noise to the index for privacy.

Multiplying the users back in and adding up gives a total $k_i$ for each county. Inside, it is only $i$ with itself, and elsewhere, it is $i$ with every other county. The share on Facebook is $s_i = |S_i| / N_i$, where $N_i$ is everyone in the county. The line is fitted by ordinary least squares:

$\displaystyle \log_{10}\frac{K_i}{\langle K \rangle} = \beta \log_{10}\frac{N_i}{\langle N \rangle} + \gamma + \varepsilon_i$ &nbsp; with &nbsp; $\displaystyle K_i = \frac{k_i}{s_i}$

The angle brackets are plain averages over counties, $\beta$ is the slope, $\gamma$ is the height of the line, and $\varepsilon_i$ is how far county $i$ is from it. The 95% ranges for $\beta$ let counties in the same state be related (standard errors clustered by state).

The second formula above takes each friendship inside a county to be counted from both ends, which Meta's notes don't say. If that is wrong, only the slope for the two together changes.

</details>

## Results

In counties of 10,000 people or more, where 99% of people live, friendships inside the county keep pace with population, and friendships elsewhere fall behind.

| Slope, with its 95% range | Counties | Inside | Elsewhere | Together |
|---|---|---|---|---|
| **10,000 people or more** | 2,401 | **0.988** (0.957 to 1.020) | **0.945** (0.923 to 0.966) | 0.959 (0.937 to 0.981) |
| Under 10,000 people | 740 | 1.337 (1.187 to 1.488) | 0.932 (0.878 to 0.985) | 0.991 (0.941 to 1.040) |
| All counties, my first fit | 3,141 | 1.062 (1.032 to 1.092) | 0.945 (0.931 to 0.959) | 0.972 (0.959 to 0.986) |

The first two rows, the 95% ranges, the chart at the top and the checks below come from Claude's recheck. Most of its code isn't here.

If you only count friends more than 100 miles away, users in the biggest counties have no fewer than users in counties of 10,000 to 30,000. Comparing counties within their own states, the 75 in the chart becomes about 89 (83 to 95), and the 96 inside becomes about 115 (100 to 132), so there may be more friends inside.

### The first fit

![Three scatter plots of my first fit, with one point for each of 3,141 counties and a line through them, on logarithmic axes. The slopes are 1.062 inside the county, 0.945 elsewhere and 0.972 for both together. In the first plot, many of the smallest counties are below the line.](plots/regressions/county_connection_regressions.png)

*"Inter-County" means inside the county. The ranges in the boxes are too narrow, because they treat counties as unrelated.*

I first put one line through all 3,141 counties, and this README used to say that friendships inside the county outpace population. The recheck showed that this comes from the 740 counties under 10,000 people.

<details>
<summary>Metro areas, the phone study and other checks</summary>

Splitting the counties at 5,000, 20,000 or 50,000 people instead of 10,000 gives the same reading. So does comparing within states, where the slopes from 10,000 people up are 1.015 (0.991 to 1.038) inside and 0.971 (0.958 to 0.983) elsewhere.

For 381 metro areas, my first fit gave a slope of 1.082 inside (1.036 to 1.128), but bigger ones are made of more counties. In the 149 with only one county, it's 0.980 (0.900 to 1.061).

The phone study found a slope of 1.12 in Portugal's cities. It counted contacts wherever they lived, so the column to compare is "Together".

The averages in the chart by county size are geometric means, and their ranges come from drawing whole states at random, 4,000 times.

</details>

## Limitations

- I compared counties at one point in time, so this doesn't say what happens as a county grows. Bigger counties also differ in land area, age and income. I didn't adjust for those, so size may not be the reason.
- People who aren't on Facebook, such as older adults who never joined and people without reliable internet, are treated as if they had as many friends as those who are. I didn't check that. Friends abroad aren't counted.
- Esri's estimates of Facebook users count only adults and put 51 of every 100 people on Facebook, while [Meta counted](https://s21.q4cdn.com/399680738/files/doc_financials/2023/q4/Earnings-Presentation-Q4-2023.pdf) 266 million monthly users in the U.S. and Canada at the end of 2022, or about 71 of every 100. If Esri is low by the same share everywhere, the slopes stay the same. If not, they change, and I don't know by how much.
- I also tried to find groups of counties whose people are mostly friends with each other, but the computer ran out of memory on almost 10 million rows.

## The neighborhoods

I also put together some demographics for the three neighborhoods, to better understand the context and everyday lives of the homeowners there. An earlier README had some numbers wrong, so this table is from the recheck.

| | Hamilton Beach and Howard Beach | Red Hook | New York City |
|---|---|---|---|
| Area | Nine census blocks in Queens, 1,269 people | 11 block groups in Brooklyn, 10,665 people | The whole city |
| Occupied homes lived in by their owner | 63% (286 of 453) | 9% (386 of 4,454) | 30% |
| Adults 25 or older with no high school diploma | 8% (0 to 16) | 29% (21 to 36) | 16% |
| Adults 25 or older with a bachelor's degree or more | 24% (14 to 34) | 32% (29 to 35) | 41% |
| Household income under \$25,000 | 3% (0 to 8) | 39% (32 to 47) | 19% |
| Household income of \$100,000 or more | 58% (31 to 84) | 25% (19 to 31) | 41% |

Most homes in Red Hook are rented, so the other rows aren't only about homeowners.

The people and homes are from the 2020 census, and the rest is from the American Community Survey for 2019 to 2023, with 90% ranges. Howard Beach is much bigger than the nine blocks. The survey covers their whole block group, which is only about 455 households, so its numbers for them are rough.

## Running it

The large files are in [Git LFS](https://git-lfs.com/), so install that first. The commands below download about 230 MB, which is everything except the raw data.

```
git lfs install
git clone -c lfs.fetchexclude=source https://github.com/asarkar17812/clima.git
cd clima
pip install pandas statsmodels
```

To get the slopes and the numbers in the chart at the top, start `python` in that folder, paste this and press Enter.

```python
import numpy as np
import pandas as pd
import statsmodels.api as sm

d = pd.read_csv("export/df_outer_county.csv", dtype={"user_loc": str})
state = d.user_loc.str[:2].astype(int)
kinds = {"inside": "inter_county_connections", "elsewhere": "outer_county_connections",
         "together": "total connections"}
groups = {"10,000 or more": d.pop_est >= 10_000, "under 10,000": d.pop_est < 10_000,
          "all": d.pop_est > 0}

for group, rows in groups.items():
    for kind, column in kinds.items():
        x = sm.add_constant(np.log10(d["normed pop_est"][rows]))
        y = np.log10(d["rescaled " + column][rows])
        fit = sm.OLS(y, x).fit(cov_type="cluster", cov_kwds={"groups": state[rows]}, use_t=True)
        low, high = fit.conf_int().iloc[1]
        print(f"{group:<16}{kind:<11}{fit.params.iloc[1]:.3f} ({low:.3f} to {high:.3f})")

size = pd.cut(d.pop_est, [0, 1e4, 3e4, 1e5, 3e5, 1e6, np.inf], right=False)
for kind in ["inside", "elsewhere"]:
    average = np.log(d[kinds[kind]] / d.user_est).groupby(size, observed=True).mean()
    print(kind, (100 * np.exp(average - average.iloc[1])).round().astype(int).tolist())
```

<details>
<summary>Running all of the scripts</summary>

This needs 16 GB of memory and takes about 8 minutes. It was tested on Linux only.

1. Get the raw data (820 MB) and the packages. `py_chart.py` doesn't work with Matplotlib 3.11.

    ```
    git lfs pull --exclude=""
    pip install pandas numpy scipy statsmodels scikit-learn geopandas esda xlrd "matplotlib<3.11"
    ```

2. The scripts, like the notebook, still have my own file paths. To change the scripts, start `python` in the same folder, paste this and press Enter. It also makes `regression.py` save its plots.

    ```python
    import pathlib, re

    for script in pathlib.Path("scripts").rglob("*.py"):
        code = script.read_text(encoding="utf-8")
        code = re.sub(r"F:\\[^'\"]+", lambda path: re.sub(r"\\+", "/", path[0]), code)
        code = re.sub(r"F:/dsl_CLIMA/(projects/)?submittable/(clima/)?", "", code)
        script.write_text(code.replace("# fig.savefig", "fig.savefig"), encoding="utf-8")
    ```

3. Run them from the same folder. The first line stops the plots from opening in windows.

    ```
    export MPLBACKEND=Agg
    python scripts/data/data_cleaning.py
    python "scripts/visualization/regression and ests/regression.py"
    python scripts/visualization/choropleths/choropleth.py
    python scripts/visualization/histograms/histograms.py
    python scripts/visualization/demographics/demographics.py
    python scripts/visualization/demographics/py_chart.py
    ```

This writes over `export/` and `plots/`, and `git restore export plots scripts` undoes it.

</details>

## What's in here

| Where | What |
|---|---|
| [`clima.ipynb`](clima.ipynb) | The notebook, with all of the code and none of the pictures |
| [`clima.html`](clima.html) | An older copy of the notebook, from before the recheck, with pictures. Download it to open it |
| [`clima_figures.pdf`](clima_figures.pdf) | Slides with the main plots and the first fit |
| [`urban_scaling_of_connections_supplement.pdf`](urban_scaling_of_connections_supplement.pdf) | The table of the first fit, for counties and metro areas |
| [`HB_blocks_demographics.pdf`](HB_blocks_demographics.pdf) | The nine blocks in Hamilton Beach and Howard Beach, one by one |
| [`scripts/`](scripts/) | The notebook's code as six scripts. `data_cleaning.py` makes the tables in `export/`, and the others draw the plots |
| [`export/`](export/) | The tables. `df_outer_county.csv` has all 3,141 counties, `df_cbsa.csv` has 917 metro and small-town areas, and `df_msa.csv` (381) and `df_musa.csv` (536) split those in two |
| [`plots/`](plots/) | The maps, histograms, fits and neighborhood charts |
| [`source/`](source/) | The raw data |

In the code and plots, "inter" means inside a place and "outer" or "outgoing" means elsewhere.

<details>
<summary>Mistakes in some of the saved files</summary>

- The histograms named `msa` and `musa` show all 917 areas.
- "NYC" on the neighborhood bar charts means all of New York State.
- The `$60k–85k` slice of the income charts goes up to \$100,000.
- The files in `household size/` are named `raceDistribution`.
- In `HB_blocks_demographics.pdf`, block 6003 has 36 occupied homes, not 0.

</details>

## Data

| Data | Used for | Where it's from | Terms |
|---|---|---|---|
| Meta's Social Connectedness Index, October 2021 | Friendships between counties | [Meta's page](https://data.humdata.org/dataset/social-connectedness-index), which now has only a newer release | CC0 for the newer release. The 2021 terms weren't found |
| Esri, 2022 | People, and adults on Facebook, in each county. Two areas in Alaska are added together to match Meta's file, and Kalawao County, Hawaii, isn't in it | [Esri's Market Potential data](https://doc.esri.com/en/arcgis-data/latest/esri-demographics/market-potential.html), with an account | [Esri limits who may use and share it](https://www.esri.com/en-us/legal/terms/data-attributions) |
| Census Bureau, February 2013 | Which counties make up a metro area | [list1.xls](https://www2.census.gov/programs-surveys/metro-micro/geographies/reference-files/2013/delineation-files/list1.xls) | Public |
| Census Bureau, 2020 census | Bar charts of the nine blocks | [data.census.gov](https://data.census.gov/), tables H3, H4, H9, P5 and P12 | Public |
| American Community Survey, 2019 to 2023 | Pie charts of schooling and income | [IPUMS NHGIS](https://www.nhgis.org/), University of Minnesota, with a free account | [Not to be shared again without permission](https://www.nhgis.org/citation-and-use-nhgis-data) |
| Census Bureau, TIGER/Line 2021 | Outlines on the maps | [County file](https://www2.census.gov/geo/tiger/TIGER2021/COUNTY/tl_2021_us_county.zip) | Public, with credit to the Census Bureau |

## Credits

I did all the coding and analysis from May to July 2025, with the Dynamical Systems Lab at NYU. Claude, an AI model, wrote this README from my notes and notebooks. In December 2026 it also rechecked my result, and the 75 and the chart at the top come from that. Claude also worked out the numbers on distance, states and neighborhoods, and corrected some of the text in the notebook and the scripts.

## References

- Bailey, M., Cao, R., Kuchler, T., Stroebel, J., & Wong, A. (2018). Social Connectedness: Measurement, Determinants, and Effects. *Journal of Economic Perspectives*, 32(3), 259-280. [doi.org/10.1257/jep.32.3.259](https://doi.org/10.1257/jep.32.3.259)
- Schläpfer, M., Bettencourt, L. M. A., Grauwin, S., Raschke, M., Claxton, R., Smoreda, Z., West, G. B., & Ratti, C. (2014). The scaling of human interactions with city size. *Journal of the Royal Society Interface*, 11(98), 20130789. [doi.org/10.1098/rsif.2013.0789](https://doi.org/10.1098/rsif.2013.0789)

al fin :]
