# Data Analysis & Behavior Report

This report documents the schema, overall statistics, behavior, and modeling recommendations for the electricity consumption dataset in **`data.xlsx`**. 

---

## 📋 Data Structure & Schema Mapping

The raw Excel file (`data.xlsx`) is structured in a **wide format** where each unique user occupies a single row. The columns have a multi-level index structure consisting of static customer metadata and historical sales billing periods (from period `9001` to `9905`).

Below is the mapping from the original Persian columns to the normalized English equivalents used in preprocessing:

### 1. Static Customer Information
These variables represent the static characteristics of each customer and are used as category embeddings or projected context.

| Persian Column Name | English Column Name | Description |
| :--- | :--- | :--- |
| `اطلاعات مشترک_رمز` | `Info_Customer_Code` | Unique identifier for each customer. |
| `اطلاعات مشترک_نوع مشترک` | `Info_Customer_Type` | Customer category (e.g., Normal/Demandy). |
| `اطلاعات مشترک_سرتعرفه` | `Info_Tariff_Group` | High-level tariff category (Residential, Commercial, etc.). |
| `اطلاعات مشترک_کد تعرفه` | `Info_Tariff_Code` | Specific billing tariff sub-code. |
| `اطلاعات مشترک_ولتاژ` | `Info_Voltage` | Connection voltage level (Primary/Secondary). |
| `اطلاعات مشترک_فاز` | `Info_Phase` | Connection electrical phase (e.g., 1-phase, 3-phase). |
| `اطلاعات مشترک_آمپر` | `Info_Amperage` | Connection amperage rating. |
| `اطلاعات مشترک_شهری/روستایی` | `Info_Urban_Rural` | Urban or Rural geographic classification. |
| `اطلاعات مشترک_محدوده` | `Info_Area_Zone` | Inside or Outside municipal boundaries. |

### 2. Billing Period Transactions (Sales Periods)
For each billing period (denoted as `[Period]` like `9001`, `9103`, etc.), the following transaction fields are provided:

| Persian Column Name | English Column Name | Description |
| :--- | :--- | :--- |
| `فروش [دوره]_تاریخ فروش` | `Sales_[Period]_Sale_Date` | Date the bill was issued. |
| `فروش [دوره]_تاریخ قرائت پیشین` | `Sales_[Period]_Prev_Reading_Date` | The start date of the billing cycle. |
| `فروش [دوره]_تاریخ قرائت فعلی` | `Sales_[Period]_Curr_Reading_Date` | The end date of the billing cycle. |
| `فروش [دوره]_تعداد روز` | `Sales_[Period]_Day_Count` | Duration of the billing cycle (represented as $dt$). |
| `فروش [دوره]_مصرف` | `Sales_[Period]_Consumption` | Consumption value (kWh) recorded for this period. |
| `فروش [دوره]_مبلغ` | `Sales_[Period]_Amount` | Bill price amount. |

---

## 📄 Raw Row Sample (Wide Format)

The following table represents a sample of a single customer row from the raw dataset, showing both static demographics and a subset of billing period columns:

| Column Group | Sub-Column / Field | Sample Value | Data Type | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Customer Metadata** | `Info_Customer_Code` | `653047` | `int64` | Customer Unique Code |
| | `Info_Customer_Type` | `عادي` | `str` | Normal user |
| | `Info_Tariff_Group` | `خانگی` | `str` | Residential Tariff |
| | `Info_Tariff_Code` | `1100` | `int64` | Specific code for domestic use |
| | `Info_Voltage` | `ثانویه` | `str` | Secondary connection voltage |
| | `Info_Phase` | `1` | `int64` | Single-Phase connection |
| | `Info_Amperage` | `25` | `int64` | 25 Amp breaker size |
| | `Info_Urban_Rural` | `شهري` | `str` | Urban geography |
| | `Info_Area_Zone` | `خارج محدوده` | `str` | Outside municipal zone |
| **Sales Period 9001** | `Sales_9001_Sale_Date` | `1390/04/02` | `str` | Date bill printed |
| | `Sales_9001_Prev_Reading_Date` | `1389/11/25` | `str` | Start cycle date |
| | `Sales_9001_Curr_Reading_Date` | `1390/02/12` | `str` | End cycle date |
| | `Sales_9001_Day_Count` | `77` | `int64` | Cycle duration ($dt = 77$ days) |
| | `Sales_9001_Consumption` | `57` | `int64` | Measured usage ($57$ kWh) |
| | `Sales_9001_Amount` | `43200` | `int64` | Bill price (Rials) |
| **Sales Period 9002** | `Sales_9002_Sale_Date` | `1390/06/15` | `str` | Next period bill print date |
| | `Sales_9002_Consumption` | `26` | `int64` | Next measured usage ($26$ kWh) |
| | `Sales_9002_Day_Count` | `65` | `int64` | Cycle duration ($dt = 65$ days) |

---

## 📊 Detailed Statistical Insights

By melting the wide billing periods into a sequential time-series, the following statistical properties were discovered:

### 1. General Metrics
- **Total Unique Customers**: **192,449**
- **Data Time Range**: Jalali years **1385-01-03** to **1399-11-09** (spanning ~15 years)
- **Billing Cycles per User**: Average of **46.39** readings per customer (maximum possible of 59).
- **Billing Cycle Duration ($dt$) Distribution**:
  - **25th Percentile**: `52` days
  - **Median (50th Percentile)**: `62` days
  - **75th Percentile**: `81` days
  - **95th Percentile**: `97` days
  - *Insight*: The readings are highly irregular, and the interval between readings ($dt$) is almost never fixed.

### 2. Consumption & Rates
- **Mean Consumption**: **419.80 kWh** per billing cycle (Standard Deviation: 943.25 kWh).
- **Mean Consumption Rate**: **6.71 kWh/day** (Standard Deviation: 13.35 kWh/day).
- **Zero Inflation**:
  - **11.39%** of raw consumption readings are exactly **0.0 kWh**.
  - **11.70%** of consumption rates are exactly **0.0 kWh/day**.
  - No negative consumption or NaNs exist in the cleaned subsets.

---

## 📈 Visualizing Data Behavior

Below are the key visualizations summarizing the behavior of the data. Run `python Docs/generate_charts.py` to generate these files locally:

### 1. Customer Tariff Group Distribution
The dataset is heavily skewed towards residential users, which dictates the aggregate behavioral characteristics:
- **Residential (`خانگی`)**: **85.57%**
- **Commercial/Other (`سایر مصارف`)**: **8.30%**
- **Public Services (`عمومی`)**: **4.66%**
- **Agricultural (`کشاورزی`)**: **1.01%**
- **Industrial (`صنعتی`)**: **0.46%**

![Customer Tariff Group Distribution](assets/tariff_distribution.png)

---

### 2. Zero-Inflation Pattern
A substantial segment of the readings (11.70%) is exactly zero. This occurs due to seasonal houses, vacant flats, or inactive connections. The Zero-Inflated Negative Binomial (ZINB) distribution is mathematically chosen to project the probability of zero-usage (`pi`) independently from active usage (`mu`).

![Zero-Inflation Proportion](assets/zero_inflation.png)

---

### 3. Seasonality Profile
We observe a clear yearly peak in usage during summer. Monthly daily average consumption rates climb during Jalali Month 5 (Mordad) and 6 (Shahrivar) due to air conditioning load:
- **Winter/Spring (Months 10–12, 1–3)**: Average consumption rate remains low between **~5.1 and 5.9 kWh/day**.
- **Summer Peaks (Months 5 & 6)**: Average rate spikes up to **~9.2 and 9.8 kWh/day** (almost double the baseline).

![Monthly Seasonality](assets/seasonality.png)

---

### 4. Geography Distribution (Urban vs Rural)
Geography is a strong indicator of consumption scale and appliance patterns. 
- **Urban (`شهري`)**: **~60.30%**
- **Rural (`روستايي`)**: **~39.70%**
Rural customers tend to exhibit lower average baseline usage but show unique peaks during agricultural pumping cycles (mostly in spring and summer).

![Geography Distribution](assets/urban_rural_distribution.png)

---

### 5. Connection Amperage Capacity Distribution
The electrical capacity of a connection acts as a hard limit on consumption rate. The connection capacity is distributed across standard amperage sizes:
- **25 A**: Representing the standard residential load configuration (**majority of accounts**).
- **15 A**: Older residential links.
- **32 A** & **50 A**: Higher power connections (larger households or commercial workshops).

![Amperage Capacity](assets/amperage_distribution.png)

---

### 6. Historical Consumption Rate Growth (Jalali 1388–1399)
Plotting the average consumption rate over the years reveals long-term growth and structural changes:
- We observe a steady climb in consumption rates over the years, mirroring the rise in appliance ownership (e.g. cooling equipment, modern household devices).

![Yearly Growth Trend](assets/yearly_trend.png)

---

## 🧠 Training Strategy: Zero Inflation & Data Integrity

A major challenge in training on this dataset is representing **Zero Readings** correctly without biasing the model or removing valuable historical data.

### 1. The Pitfalls of Traditional Regression (MSE/MAE)
If we train a model using standard Mean Squared Error (MSE) or Mean Absolute Error (MAE) loss on zero-inflated data, the model will output a smoothed average. For example, if a customer has zero consumption in the winter and high consumption in the summer, an MSE model might predict a constant mediocre consumption rate for all periods. This is physically meaningless and represents neither zero-usage nor the actual active peaks.

### 2. Probabilistic Modeling using ZINB
To preserve the physical meaning of zeroes, we model consumption as a **mixture distribution**:
$$\text{Target } y \sim \pi \cdot \delta_0 + (1 - \pi) \cdot \text{NegativeBinomial}(\mu, \theta)$$

Where:
- $\pi \in [0, 1]$ is the **zero-inflation probability** (probability of exactly 0 usage).
- $\mu$ is the **mean rate** of consumption when the user is active.
- $\theta$ is the **dispersion parameter** representing variance around the active mean.

During training, we optimize the **ZINB Negative Log Likelihood (NLL)** loss:
$$-\log P(y \mid \mu, \theta, \pi)$$

This forces the network to learn two separate branches:
- A classification branch predicting whether the user will consume any power at all ($\pi$).
- A regression branch predicting the expected quantity of usage if active ($\mu$).
This preserves zeroes as a distinct behavioral state rather than averaging them out.

### 3. Masked Loss: Preserving Sequences Without Row Deletion
Many billing periods have missing entries (NaNs) or invalid cycle lengths ($dt \le 0$). Removing these rows completely breaks the temporal sequences needed to train recurrent models (like GRUs) or attention models (Transformers).
Instead of row deletion, we implement **Masked Loss**:
1. We fill missing consumption and day count values with `0`.
2. We create a binary **`mask`** variable:
   - `mask = 1` for real, observed readings.
   - `mask = 0` for missing or imputed readings.
3. During loss calculation in PyTorch, we compute the loss element-wise, multiply it by the mask, and calculate the mean only over valid tokens:
   $$\mathcal{L}_{\text{batch}} = \frac{\sum (Loss_i \times mask_i)}{\sum mask_i}$$
This allows the network to process continuous sequential histories for each customer without gradients being biased by placeholder zeroes.

### 4. Sequence Padding and Attention Masking
For users with short histories, we pad their sequences to a maximum length (e.g., `max_input_length = 60`) using left-padding. We feed a corresponding `attention_mask` to the Transformer encoder. This ensures that:
- We don't discard customers with few readings.
- The model ignores the padded tokens during attention calculations.

---

## 🛠️ Advanced Feature Engineering Ideas

To maximize predictive accuracy, the following feature engineering techniques should be implemented:

### 1. Continuous Time Embeddings ($Time2Vec$)
Because billing intervals ($dt$) are irregular (ranging from 30 to 120 days), standard step-based positional encoding will fail. We embed the continuous variable $dt$ using a **Time2Vec** module:
$$\text{T2V}(dt)[i] = \begin{cases} 
\omega_i \cdot dt + \varphi_i & \text{if } i = 0 \\
\sin(\omega_i \cdot dt + \varphi_i) & \text{if } 1 \le i \le d-1 
\end{cases}$$
This allows the GRU or Transformer to learn both linear trends and periodic frequencies of the cycle durations.

### 2. Auto-Regressive Lags
Provide the model with lags of the consumption rate ($c_{t-1}, c_{t-2}$) so it can capture immediate persistence behavior.
- Combined with a persistence baseline, this helps the neural network focus on learning deviations (like seasonal spikes) rather than basic baseline levels.

### 3. Cyclical Seasonality Features
Jalali months ($1 \le m \le 12$) represent seasonal changes, but a simple integer column is problematic because Month 12 (Esfand) is temporally adjacent to Month 1 (Farvardin), yet $12$ and $1$ are numerically far.
We project months into a 2D circle using sine and cosine transformations:
- $\text{month\_sin} = \sin\left(\frac{2\pi \cdot \text{month}}{12}\right)$
- $\text{month\_cos} = \cos\left(\frac{2\pi \cdot \text{month}}{12}\right)$
This ensures that winter-to-spring transitions are smooth and cyclical in the network's latent space.

### 4. Static Context Projections
Categorical features like `Info_Tariff_Group` and geographic indicators `Info_Urban_Rural` dictate the scale of consumption (e.g. rural houses use much less than urban commercial businesses).
- We project high-cardinality sparse static features through a small neural network projection layer:
  $$\vec{h}_{\text{static}} = \text{ReLU}(W \cdot \vec{e}_{\text{static}} + \vec{b})$$
- We then concatenate $\vec{h}_{\text{static}}$ with the temporal hidden states before the output ZINB heads. This shifts the prediction distribution scale based on static customer properties.

### 5. Meter Tampering and Deficiency History
A full statistical sweep across all **192,473** unique customer records shows that historical tests and billing deficiencies are widespread:
- **100.00%** of customers have at least 1 meter test visit on record (totaling 192,473 rows).
- **18.14%** of customers have at least 1 active billing deficiency correction on record (totaling 34,908 rows).
- **13.99%** of customers have a confirmed history of meter tampering or malfunctioning (totaling 26,926 rows).

By engineering static features from these records (such as deficiency counts, visit counts, and binary tampering indicators), the model can learn specific customer profiles—for example, accounts that have bypassed meters or had errors in the past, allowing the model to project zero-usage probability ($\pi$) or active mean rate ($\mu$) more accurately.
