import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import pearsonr


# Load data
pop_data = pd.read_csv('Population_Growth_Data.csv')

# Remove metadata/footer rows (your data had 9 non-data rows at bottom)
pop_data = pop_data.iloc[:-9]

# clean data for ...
pop_data = pop_data.replace('...', np.nan)

# Convert all year columns to numeric
col_list = pop_data.columns[4:]
for col in col_list:
    pop_data[col] = pd.to_numeric(pop_data[col], errors='coerce')

# Check duplicates in identifier columns
print("Unique (Country, Series) pairs:",
      pop_data[['Country Name', 'Series Name']].drop_duplicates().shape)

# Pivot the dataset to wide format
tidy_data = pop_data.pivot(
    index=['Country Name', 'Country Code'],
    columns='Series Name',
    values=col_list
)

# Flatten column index (since pivot creates MultiIndex columns)
tidy_data.columns = [f"{c[1]}_{c[0]}" for c in tidy_data.columns]

# Reset index so country info returns as normal columns
tidy_data = tidy_data.reset_index()

# Year to extract
year = '2019 [YR2019]'

# Build the final dataset:
# Extract GDP per capita and GDP growth for that year
gdp_per_cap_col = f'GDP per capita (constant 2015 US$)_{year}'
gdp_growth_col = f'GDP growth (annual %)_{year}'

# Check if columns exist
print(gdp_per_cap_col in tidy_data.columns, gdp_growth_col in tidy_data.columns)

df = tidy_data[
    [
        'Country Name',
        gdp_per_cap_col,
        gdp_growth_col
    ]
].dropna()

# Rename columns for convenience
df.columns = ['Country', 'GDP_per_capita', 'GDP_growth']

print("\nFinal cleaned dataset:")
print(df.head())

# Correlation: Population Growth vs GDP Growth

pop_growth_col = f"Population growth (annual %)_{year}"
gdp_growth_col = f"GDP growth (annual %)_{year}"

if pop_growth_col in tidy_data.columns and gdp_growth_col in tidy_data.columns:
    df_corr = tidy_data[["Country Name", pop_growth_col, gdp_growth_col]].dropna()
    df_corr.columns = ["Country", "Population_Growth", "GDP_Growth"]

    correlation = df_corr["Population_Growth"].corr(df_corr["GDP_Growth"])
    print(f"\nCorrelation between population growth and GDP growth ({year}): {correlation:.4f}")
else:
    print("\nERROR: One or both required growth columns are missing.")


# find the medians for gdp per capita gdp growth and
gdp_pc_median = df['GDP_per_capita'].median()
gdp_growth_median = df['GDP_growth'].median()
pop_growth_median = df_corr['Population_Growth'].median()

print(f"\nMedian GDP per capita: {gdp_pc_median:.2f}")
print(f"Median GDP growth: {gdp_growth_median:.2f}")
print(f'Median Population growth: {pop_growth_median:.2f}')





## correlation analysis section
pop_growth_col = f'Population growth (annual %)_{year}'

# Check if the column exists exactly
if pop_growth_col not in tidy_data.columns:
    raise ValueError(f"Population growth column not found: {pop_growth_col}")

# Extract population growth and join into df
df['Population_growth'] = tidy_data[pop_growth_col]

# Remove missing values
df = df.dropna(subset=['Population_growth'])

# Correlation Analysis

corr_pop_gdp_pc = df['Population_growth'].corr(df['GDP_per_capita'])
corr_pop_gdp_growth = df['Population_growth'].corr(df['GDP_growth'])

print(f"\nCorrelation: Population Growth vs GDP per Capita = {corr_pop_gdp_pc:.4f}")
print(f"Correlation: Population Growth vs GDP Growth     = {corr_pop_gdp_growth:.4f}")


# Scatter Plot (Population Growth vs GDP Growth)

plt.figure(figsize=(8,6))
plt.scatter(df['Population_growth'], df['GDP_growth'], alpha=0.7)
plt.xlabel(f"Population Growth (%) — {year}")
plt.ylabel("GDP Growth (%)")
plt.title(f"Population Growth vs GDP Growth ({year})")

# Regression line
m, b = np.polyfit(df['Population_growth'], df['GDP_growth'], 1)
plt.plot(df['Population_growth'], m*df['Population_growth'] + b, linewidth=2)

plt.grid(True)
plt.show()


# Linear Regression (statsmodels)

X = sm.add_constant(df['Population_growth'])
y = df['GDP_growth']

model = sm.OLS(y, X).fit()

print("\nRegression Summary:")
print(model.summary())


# Pearson Correlation Significance Test

r, p = pearsonr(df['Population_growth'], df['GDP_growth'])

print(f"\nPearson r = {r:.4f},   p-value = {p:.4e}")

# ============================================================
# Build a multi-year time-series dataset for selected countries
# ============================================================

# Choose up to 10 countries to avoid cluttered plot
countries_to_plot = [
    "United States",
    "Argentina",
    "India",
    "Belgium",
    "Iraq",
    "Kazakhstan",
    "Estonia",
    "Viet Nam",
    "South Africa",
    "Korea, Rep."
]

# Identify all year columns for GDP growth (or choose population growth)
gdp_growth_cols = [col for col in tidy_data.columns
                   if col.startswith("GDP growth (annual %)")]

# Extract year strings like: "1991 [YR1991]"
years = [col.split("_")[1] for col in gdp_growth_cols]

# Build a dataframe for plotting
long_df = pd.DataFrame({
    "Country": np.repeat(countries_to_plot, len(years)),
    "Year": years * len(countries_to_plot),
    "GDP_growth": 0.0
})

# Fill values
for country in countries_to_plot:
    for col in gdp_growth_cols:
        year = col.split("_")[1]
        value = tidy_data.loc[
            tidy_data["Country Name"] == country, col
        ].values

        long_df.loc[
            (long_df["Country"] == country) & (long_df["Year"] == year),
            "GDP_growth"
        ] = value if len(value) > 0 else np.nan

# Convert year to numeric (removing "[YR1991]")
long_df["Year"] = long_df["Year"].str.extract(r"(\d{4})").astype(int)

# Drop missing values
long_df = long_df.dropna()


# Plot Multiple Countries Over Time

plt.figure(figsize=(12, 7))

for country in countries_to_plot:
    subset = long_df[long_df["Country"] == country]
    plt.plot(subset["Year"], subset["GDP_growth"], marker='o', label=country)

plt.title("GDP Growth (Annual %) Over Time")
plt.xlabel("Year")
plt.ylabel("GDP Growth (%)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# Build a multi-year time-series dataset for POPULATION growth
# Identify all population growth columns
pop_growth_cols = [
    col for col in tidy_data.columns
    if col.startswith("Population growth (annual %)")
]

# Extract year strings from column names (e.g., "1991 [YR1991]")
years = [col.split("_")[1] for col in pop_growth_cols]

# Build empty long-format time-series dataframe
pop_df = pd.DataFrame({
    "Country": np.repeat(countries_to_plot, len(years)),
    "Year": years * len(countries_to_plot),
    "Population_growth": 0.0
})

# Fill in the values for each country-year pair
for country in countries_to_plot:
    for col in pop_growth_cols:
        year = col.split("_")[1]
        value = tidy_data.loc[
            tidy_data["Country Name"] == country, col
        ].values

        pop_df.loc[
            (pop_df["Country"] == country) & (pop_df["Year"] == year),
            "Population_growth"
        ] = value if len(value) > 0 else np.nan

# Convert Year → numeric (remove "[YR1991]")
pop_df["Year"] = pop_df["Year"].str.extract(r"(\d{4})").astype(int)

# Remove rows where data is missing
pop_df = pop_df.dropna()


# Plot Population Growth Over Time for Several Countries
plt.figure(figsize=(12, 7))

for country in countries_to_plot:
    subset = pop_df[pop_df["Country"] == country]
    plt.plot(subset["Year"], subset["Population_growth"], marker='o', label=country)

plt.title("Population Growth (Annual %) Over Time")
plt.xlabel("Year")
plt.ylabel("Population Growth (%)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


# Build long-format dataset for GDP growth and Population growth
year_cols = pop_data.columns[4:]

# Select only the two series we care about
series_of_interest = [
    "GDP growth (annual %)",
    "Population growth (annual %)"
]
# Filter dataset to just those two series
subset = pop_data[pop_data["Series Name"].isin(series_of_interest)]
# Melt from wide to long format
df_long = subset.melt(
    id_vars=["Country Name", "Country Code", "Series Name"],
    value_vars=year_cols,
    var_name="Year",
    value_name="Value"
)

# Convert Year column to numeric (extract 4-digit year)
df_long["Year"] = df_long["Year"].str.extract(r"(\d{4})").astype(int)

# Drop missing values
df_long = df_long.dropna(subset=["Value"])

# Rename for convenience
df_long = df_long.rename(columns={"Country Name": "Country"})


#making dual-axis plot comparing population growth with GDP growth

countries_to_plot = [
    "United States","Argentina","India","Iraq",
    "Kazakhstan","South Africa",
]

# Filter the dataset
df_plot = df_long[
    (df_long["Country"].isin(countries_to_plot)) &
    (df_long["Series Name"].isin([
        "Population growth (annual %)",
        "GDP growth (annual %)"
    ]))
]

# Pivot so each indicator becomes its own column
df_wide = df_plot.pivot_table(
    index=["Country", "Year"],
    columns="Series Name",
    values="Value"
).reset_index()

# 2. Plot
plt.figure(figsize=(12, 6))

ax1 = plt.gca()

# Primary axis (Population Growth)
for country in countries_to_plot:
    subset = df_wide[df_wide["Country"] == country]
    ax1.plot(
        subset["Year"],
        subset["Population growth (annual %)"],
        label=f"{country} – Pop Growth",
        linestyle="solid"
    )

# Secondary axis (GDP Growth)
ax2 = ax1.twinx()

for country in countries_to_plot:
    subset = df_wide[df_wide["Country"] == country]
    ax2.plot(
        subset["Year"],
        subset["GDP growth (annual %)"],
        label=f"{country} – GDP Growth",
        linestyle="dashed"
    )

# Labels
ax1.set_xlabel("Year")
ax1.set_ylabel("Population growth (annual %)")
ax2.set_ylabel("GDP growth (annual %)")

# Merge legends
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
plt.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=7, ncol=2)

plt.title("Population Growth vs GDP Growth Over Time")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


print("\n====== MULTIPLE REGRESSION MODEL ======\n")

#Pull additional required variable: total population

pop_level_col = f"Population, total_{year}"

if pop_level_col not in tidy_data.columns:
    raise ValueError(f"Missing expected population column: {pop_level_col}")

# Merge population size into df
df["Population"] = tidy_data[pop_level_col]

# Drop missing values in any regression variable
reg_df = df.dropna(subset=["GDP_per_capita", "GDP_growth", "Population_growth", "Population"])

#Define X and Y

Y = reg_df["GDP_per_capita"]
X = reg_df[["Population_growth", "Population"]]

# Add constant term for intercept
X = sm.add_constant(X)

#Fit regression model
multi_model = sm.OLS(Y, X).fit()

print(multi_model.summary())


