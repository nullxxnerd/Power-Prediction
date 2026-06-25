import openpyxl
import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# Resolve paths dynamically relative to the script location
script_dir = os.path.dirname(os.path.abspath(__file__))
xlsx_path = os.path.abspath(os.path.join(script_dir, "../../data.xlsx"))
output_dir = os.path.join(script_dir, "assets")
os.makedirs(output_dir, exist_ok=True)

# Translation dictionary mapping Persian columns to English
translation_dict = {
    'اطلاعات مشترک_رمز': 'Info_Customer_Code',
    'اطلاعات مشترک_اشتراک': 'Info_Subscription_ID',
    'اطلاعات مشترک_شناسایی': 'Info_Identification_ID',
    'اطلاعات مشترک_امور': 'Info_Admin_District',
    'اطلاعات مشترک_بخش': 'Info_Admin_Sector',
    'اطلاعات مشترک_نام روستا': 'Info_Village_Name',
    'اطلاعات مشترک_شناسه قبض': 'Info_Bill_ID',
    'اطلاعات مشترک_نام': 'Info_First_Name',
    'اطلاعات مشترک_نام خانوادگی': 'Info_Last_Name',
    'اطلاعات مشترک_نوع مشترک': 'Info_Customer_Type',
    'اطلاعات مشترک_گردش کار': 'Info_Workflow_State',
    'اطلاعات مشترک_وضعیت مشترک': 'Info_Customer_Status',
    'اطلاعات مشترک_سرتعرفه': 'Info_Tariff_Group',
    'اطلاعات مشترک_کد تعرفه': 'Info_Tariff_Code',
    'اطلاعات مشترک_عنوان تعرفه': 'Info_Tariff_Title',
    'اطلاعات مشترک_نوع تعرفه': 'Info_Tariff_Type',
    'اطلاعات مشترک_ولتاژ': 'Info_Voltage',
    'اطلاعات مشترک_فاز': 'Info_Phase',
    'اطلاعات مشترک_آمپر': 'Info_Amperage',
    'اطلاعات مشترک_قدرت قراردادی': 'Info_Contracted_Power_kW',
    'اطلاعات مشترک_قدرت مجاز': 'Info_Allowed_Power_kW',
    'اطلاعات مشترک_کد موسسه': 'Info_Institution_Code',
    'اطلاعات مشترک_تاریخ ایجاد اشتراک': 'Info_Subscription_Date',
    'اطلاعات مشترک_سازنده کنتور': 'Info_Meter_Manufacturer',
    'اطلاعات مشترک_شهری/روستایی': 'Info_Urban_Rural',
    'اطلاعات مشترک_محدوده': 'Info_Area_Zone'
}

def main():
    print(f"Checking for data.xlsx at: {xlsx_path}")
    if not os.path.exists(xlsx_path):
        print(f"Error: data.xlsx not found at {xlsx_path}")
        print("Please check the location of your data.xlsx file.")
        return

    print("Opening Excel workbook in streaming read-only mode...")
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    sheet = wb.active

    # Read first two header rows
    print("Reading column headers...")
    header1 = None
    header2 = None
    for idx, row in enumerate(sheet.iter_rows(max_row=2, values_only=True)):
        if idx == 0:
            header1 = row
        elif idx == 1:
            header2 = row

    # Build flat column names with forward-filled top headers
    cols = []
    current_h1 = ""
    for h1, h2 in zip(header1, header2):
        h1_str = str(h1 or "").strip()
        h2_str = str(h2 or "").strip()
        
        if h1_str and "Unnamed" not in h1_str:
            current_h1 = h1_str
            
        if current_h1:
            cols.append(f"{current_h1}_{h2_str}")
        else:
            cols.append(h2_str)

    # Locate static customer metadata columns
    tariff_idx = None
    urban_rural_idx = None
    amperage_idx = None
    phase_idx = None
    
    for i, col in enumerate(cols):
        if col == "اطلاعات مشترک_سرتعرفه":
            tariff_idx = i
        elif col == "اطلاعات مشترک_شهری/روستایی":
            urban_rural_idx = i
        elif col == "اطلاعات مشترک_آمپر":
            amperage_idx = i
        elif col == "اطلاعات مشترک_فاز":
            phase_idx = i

    # Locate billing periods
    sales_cols = {}
    for i, col in enumerate(cols):
        match = re.match(r"فروش\s*(\d{4})_(.*)", col)
        if match:
            period = match.group(1)
            subcol = match.group(2)
            if period not in sales_cols:
                sales_cols[period] = {}
            if subcol == "مصرف":
                sales_cols[period]['consumption'] = i
            elif subcol == "تعداد روز":
                sales_cols[period]['dt'] = i
            elif subcol == "تاریخ قرائت فعلی":
                sales_cols[period]['date'] = i

    print(f"Mapped {len(sales_cols)} periods.")
    print(f"Metadata Indices -> Tariff: {tariff_idx}, Urban/Rural: {urban_rural_idx}, Amperage: {amperage_idx}, Phase: {phase_idx}")

    # Stream the dataset rows (50,000 limit)
    print("Streaming dataset (reading demographics and sampling timeseries rates from 50,000 rows)...")
    tariffs = []
    urban_rurals = []
    amperages = []
    phases = []
    long_rows = []
    
    max_row_limit = 50000
    estimated_rows = max_row_limit
    
    with tqdm(total=estimated_rows, desc="Streaming rows", unit="rows") as pbar:
        for idx, row in enumerate(sheet.iter_rows(min_row=3, max_row=max_row_limit+2, values_only=True)):
            pbar.update(1)
            
            # Extract demographics
            if tariff_idx is not None and tariff_idx < len(row):
                tariffs.append(row[tariff_idx])
            if urban_rural_idx is not None and urban_rural_idx < len(row):
                urban_rurals.append(row[urban_rural_idx])
            if amperage_idx is not None and amperage_idx < len(row):
                amperages.append(row[amperage_idx])
            if phase_idx is not None and phase_idx < len(row):
                phases.append(row[phase_idx])
            
            # Extract timeseries data (Sample 20% of the 50k rows to be fast and memory efficient)
            if idx % 5 == 0:
                for period, indices in sales_cols.items():
                    c_idx = indices.get('consumption')
                    dt_idx = indices.get('dt')
                    date_idx = indices.get('date')
                    
                    cons_val = row[c_idx] if (c_idx is not None and c_idx < len(row)) else None
                    dt_val = row[dt_idx] if (dt_idx is not None and dt_idx < len(row)) else None
                    date_val = row[date_idx] if (date_idx is not None and date_idx < len(row)) else None
                    
                    if cons_val is not None:
                        long_rows.append({
                            'consumption': cons_val,
                            'dt': dt_val,
                            'date_raw': str(date_val) if date_val is not None else None
                        })

    wb.close()
    print("\nData loading completed. Starting visualization generation...")

    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

    # Chart 1: Customer Tariff Group Distribution
    if tariffs:
        print("\n--- Generating Chart 1: Customer Tariff Group Distribution ---")
        tariff_series = pd.Series(tariffs)
        tariff_counts = tariff_series.value_counts(dropna=False)
        tariff_pcts = tariff_series.value_counts(normalize=True, dropna=False) * 100
        
        persian_to_english = {
            'خانگی': 'Residential',
            'سایر مصارف': 'Commercial/Other',
            'عمومی': 'Public Services',
            'کشاورزی': 'Agricultural',
            'صنعتی': 'Industrial',
            None: 'Unknown'
        }
        english_labels = [persian_to_english.get(k if pd.notna(k) else None, str(k)) for k in tariff_counts.index]
        
        plt.figure(figsize=(9, 5))
        bars = plt.bar(english_labels, tariff_counts.values, color=['#6366f1', '#a855f7', '#ec4899', '#f59e0b', '#14b8a6'], 
                edgecolor='black', linewidth=0.8)
        
        for bar, pct in zip(bars, tariff_pcts.values):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + max(10, height * 0.02),
                     f"{height:,}\n({pct:.2f}%)", ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        plt.title("Distribution of Unique Customers by Tariff Group (50k sample)", fontsize=13, fontweight='bold', pad=15)
        plt.ylabel("Number of Customers", fontsize=11)
        plt.grid(axis='y', linestyle='--', alpha=0.6)
        plt.ylim(0, max(tariff_counts.values) * 1.15)
        plt.tight_layout()
        chart_path = os.path.join(output_dir, "tariff_distribution.png")
        plt.savefig(chart_path, dpi=150)
        plt.close()
        print(f"Saved tariff distribution chart to: {chart_path}")

    # Chart 4: Urban vs Rural Distribution (New!)
    if urban_rurals:
        print("\n--- Generating Chart 4: Urban vs Rural Distribution ---")
        ur_series = pd.Series(urban_rurals)
        ur_counts = ur_series.value_counts(dropna=False)
        ur_pcts = ur_series.value_counts(normalize=True, dropna=False) * 100
        
        ur_map = {
            'شهري': 'Urban',
            'روستايي': 'Rural',
            None: 'Unknown'
        }
        labels = [ur_map.get(k if pd.notna(k) else None, str(k)) for k in ur_counts.index]
        
        plt.figure(figsize=(7, 5))
        bars = plt.bar(labels, ur_counts.values, color=['#3b82f6', '#10b981'], edgecolor='black', linewidth=0.8, width=0.4)
        
        for bar, pct in zip(bars, ur_pcts.values):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + max(10, height * 0.02),
                     f"{height:,}\n({pct:.2f}%)", ha='center', va='bottom', fontsize=10, fontweight='bold')
                     
        plt.title("Geography Distribution: Urban vs Rural (50k sample)", fontsize=13, fontweight='bold', pad=15)
        plt.ylabel("Number of Customers", fontsize=11)
        plt.grid(axis='y', linestyle='--', alpha=0.6)
        plt.ylim(0, max(ur_counts.values) * 1.15)
        plt.tight_layout()
        chart_path4 = os.path.join(output_dir, "urban_rural_distribution.png")
        plt.savefig(chart_path4, dpi=150)
        plt.close()
        print(f"Saved urban vs rural distribution chart to: {chart_path4}")

    # Chart 5: Amperage Capacity Distribution (New!)
    if amperages:
        print("\n--- Generating Chart 5: Amperage capacity ---")
        amp_series = pd.Series(amperages)
        amp_counts = amp_series.value_counts().head(5) # Top 5 amperages
        amp_pcts = amp_series.value_counts(normalize=True).head(5) * 100
        
        labels = [f"{int(k)} A" if pd.notna(k) else "Unknown" for k in amp_counts.index]
        
        plt.figure(figsize=(8, 5))
        bars = plt.bar(labels, amp_counts.values, color='#f59e0b', edgecolor='black', linewidth=0.8, width=0.5)
        
        for bar, pct in zip(bars, amp_pcts.values):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + max(10, height * 0.02),
                     f"{height:,}\n({pct:.2f}%)", ha='center', va='bottom', fontsize=9, fontweight='bold')
                     
        plt.title("Distribution of Connection Amperage Capacity (Top 5 Classes)", fontsize=13, fontweight='bold', pad=15)
        plt.ylabel("Number of Customers", fontsize=11)
        plt.grid(axis='y', linestyle='--', alpha=0.6)
        plt.ylim(0, max(amp_counts.values) * 1.15)
        plt.tight_layout()
        chart_path5 = os.path.join(output_dir, "amperage_distribution.png")
        plt.savefig(chart_path5, dpi=150)
        plt.close()
        print(f"Saved amperage distribution chart to: {chart_path5}")

    # Process timeseries elements
    if long_rows:
        df_long = pd.DataFrame(long_rows)
        df_long['consumption'] = pd.to_numeric(df_long['consumption'], errors='coerce')
        df_long['dt'] = pd.to_numeric(df_long['dt'], errors='coerce').replace(0, np.nan)
        df_long['consumption_rate'] = df_long['consumption'] / df_long['dt']

        # Chart 2: Zero-Inflation Chart
        print("\n--- Generating Chart 2: Zero Inflation Ratio ---")
        plt.figure(figsize=(8, 5))
        zero_rate = (df_long['consumption'] == 0).mean() * 100
        non_zero_rate = 100 - zero_rate

        bars = plt.bar(['Non-Zero Readings', 'Zero Readings (0.0)'], [non_zero_rate, zero_rate], 
                color=['#10b981', '#f43f5e'], width=0.5, edgecolor='black', linewidth=0.8)

        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 1,
                     f"{height:.2f}%", ha='center', va='bottom', fontsize=11, fontweight='bold')

        plt.title("Proportion of Zero Readings in Dataset (50k sample)", fontsize=13, fontweight='bold', pad=15)
        plt.ylabel("Percentage of Total Readings (%)", fontsize=11)
        plt.ylim(0, 110)
        plt.grid(axis='y', linestyle='--', alpha=0.6)
        plt.tight_layout()
        chart_path2 = os.path.join(output_dir, "zero_inflation.png")
        plt.savefig(chart_path2, dpi=150)
        plt.close()
        print(f"Saved zero inflation chart to: {chart_path2}")

        # Jalali month extraction
        def extract_jalali_month(date_str):
            if pd.isna(date_str) or date_str == 'None' or date_str == 'NaT' or not date_str:
                return np.nan
            match = re.search(r"(\d{4})[-/](\d{2})[-/](\d{2})", date_str)
            if match:
                return int(match.group(2))
            return np.nan

        # Jalali year extraction
        def extract_jalali_year(date_str):
            if pd.isna(date_str) or date_str == 'None' or date_str == 'NaT' or not date_str:
                return np.nan
            match = re.search(r"(\d{4})[-/](\d{2})[-/](\d{2})", date_str)
            if match:
                return int(match.group(1))
            return np.nan

        df_long['month'] = df_long['date_raw'].apply(extract_jalali_month)
        df_long['year'] = df_long['date_raw'].apply(extract_jalali_year)

        # Chart 3: Seasonality Chart (Jalali Months)
        df_month = df_long.dropna(subset=['month', 'consumption_rate']).copy()
        if not df_month.empty:
            print("\n--- Generating Chart 3: Seasonality Trend ---")
            plt.figure(figsize=(10, 5))
            monthly_avg = df_month.groupby('month')['consumption_rate'].mean()
            monthly_avg = monthly_avg.reindex(np.arange(1, 13)).ffill().bfill()
            
            months = ['Farvardin', 'Ordibehesht', 'Khordad', 'Tir', 'Mordad', 'Shahrivar', 
                      'Mehr', 'Aban', 'Azar', 'Dey', 'Bahman', 'Esfand']
            x = np.arange(1, 13)
            
            plt.plot(x, monthly_avg.values, marker='o', color='#3b82f6', linewidth=2.5, markersize=8, label='Mean Consumption Rate')
            plt.fill_between(x, monthly_avg.values, color='#3b82f6', alpha=0.15)
            plt.title("Seasonal Electricity Consumption Trend (50k sample)", fontsize=13, fontweight='bold', pad=15)
            plt.xlabel("Jalali Month", fontsize=11)
            plt.ylabel("Mean Consumption Rate (kWh/day)", fontsize=11)
            plt.xticks(x, months, rotation=30)
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.tight_layout()
            chart_path3 = os.path.join(output_dir, "seasonality.png")
            plt.savefig(chart_path3, dpi=150)
            plt.close()
            print(f"Saved seasonality trend chart to: {chart_path3}")

        # Chart 6: Yearly Historical Trend (New!)
        df_year = df_long.dropna(subset=['year', 'consumption_rate']).copy()
        # Filter reasonable Jalali years (e.g. 1388 to 1399) to avoid data noise/sparse early years
        df_year = df_year[(df_year['year'] >= 1388) & (df_year['year'] <= 1399)]
        if not df_year.empty:
            print("\n--- Generating Chart 6: Yearly Historical Growth Trend ---")
            yearly_avg = df_year.groupby('year')['consumption_rate'].mean()
            
            plt.figure(figsize=(10, 5))
            plt.plot(yearly_avg.index, yearly_avg.values, marker='s', color='#8b5cf6', linewidth=2.5, markersize=7, label='Yearly Mean Rate')
            plt.fill_between(yearly_avg.index, yearly_avg.values, color='#8b5cf6', alpha=0.1)
            plt.title("Historical Yearly Consumption Growth (Jalali 1388–1399)", fontsize=13, fontweight='bold', pad=15)
            plt.xlabel("Jalali Year", fontsize=11)
            plt.ylabel("Mean Consumption Rate (kWh/day)", fontsize=11)
            plt.xticks(yearly_avg.index)
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.tight_layout()
            chart_path6 = os.path.join(output_dir, "yearly_trend.png")
            plt.savefig(chart_path6, dpi=150)
            plt.close()
            print(f"Saved yearly trend chart to: {chart_path6}")

        print("\n==================================================")
        print("All 6 charts have been generated successfully!")
        print(f"Check your assets folder at: {output_dir}")
        print("==================================================")

if __name__ == "__main__":
    main()
