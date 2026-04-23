import pandas as pd
import numpy as np
import os
import re

file_path = "M:\\EEG files\\2021\\Jesse's Seizure Master Sheet all Pat Sep Cohorts.xlsx"
edf_root_dirs = [
    r"M:\EEG files\2021\Pat Sep",
    r"M:\EEG files\2022\Sophie's Project (PatSep Cohort 5)"
]

def get_edf_files(root_dirs):
    edf_files = []
    for root_dir in root_dirs:
        # Check if dir exists first
        if os.path.exists(root_dir):
            for dirpath, _, filenames in os.walk(root_dir):
                for f in filenames:
                    if f.lower().endswith('.edf'):
                        edf_files.append(os.path.join(dirpath, f))
    return edf_files

edf_files = get_edf_files(edf_root_dirs)

def get_cohort_keyword(sheet_name):
    s = str(sheet_name).lower()
    if 'cohort 2' in s: return 'cohort 2'
    if 'cohort 3' in s: return 'cohort 3'
    if 'cohort 4' in s: return 'cohort 4'
    if 'cohort 5' in s: return 'cohort 5'
    if 'se model' in s: return 'se model'
    return s

def find_file(strain, animal_id, col_name, edf_files, sheet_name):
    week_match = re.search(r'W(?:ee)?k?\s*(\d+)', col_name, re.IGNORECASE)
    day_match = re.search(r'D(?:ay)?\s*(\d+)', col_name, re.IGNORECASE)
    
    if not week_match:
        return "Cannot parse week/day"
        
    week_num = week_match.group(1)
    day_num = day_match.group(1) if day_match else None
    
    animal_id_str = str(animal_id).strip().lower()
    cohort_kw = get_cohort_keyword(sheet_name)
    strain_str = str(strain).strip().lower() if pd.notna(strain) else ""
    
    possible_matches = []
    
    for f in edf_files:
        path_lower = f.lower()
        if cohort_kw not in path_lower:
            continue
            
        # Strain check
        if strain_str and strain_str not in path_lower:
            continue
            
        filename_lower = os.path.basename(f).lower()
        
        week_str1 = f"week {week_num}\\"
        week_str2 = f"wk {week_num}\\"
        week_str3 = f"week{week_num}\\"
        has_week = (week_str1 in path_lower) or (week_str2 in path_lower) or (week_str3 in path_lower)
        
        if day_num:
            day_str1 = f"day {day_num}"
            day_str2 = f"d{day_num}"
            day_str3 = f"day{day_num}"
            has_day = (day_str1 in path_lower) or (day_str2 in path_lower) or (day_str3 in path_lower)
        else:
            has_day = True
            
        has_id = animal_id_str in filename_lower
        
        if has_week and has_day and has_id:
            possible_matches.append(f)
            
    if len(possible_matches) == 1:
        return possible_matches[0]
    elif len(possible_matches) > 1:
        for m in possible_matches:
            if f"_{animal_id_str}_" in os.path.basename(m).lower():
                return m
        return possible_matches[0]
    else:
        # Fallback searching
        for f in edf_files:
            path_lower = f.lower()
            if cohort_kw not in path_lower:
                continue
            if strain_str and strain_str not in path_lower:
                continue
                
            filename_lower = os.path.basename(f).lower()
            if animal_id_str in filename_lower:
                week_f_match1 = f"w{week_num}" in filename_lower
                week_f_match2 = f"wk{week_num}" in filename_lower
                
                day_f_match = False
                if day_num:
                    day_f_match1 = f"d{day_num}" in filename_lower
                    day_f_match2 = f"day{day_num}" in filename_lower
                    day_f_match = day_f_match1 or day_f_match2
                else:
                    day_f_match = True
                    
                if (week_f_match1 or week_f_match2) and day_f_match:
                    return f
                    
        return "File not found"

xls = pd.ExcelFile(file_path)
results = []

for sheet in xls.sheet_names:
    if sheet == 'Master':
        continue
    df = pd.read_excel(xls, sheet_name=sheet)
    
    id_cols = ['Strain', 'ID', 'Sex']
    existing_id_cols = [c for c in id_cols if c in df.columns]
    
    # Strictly limit to columns that indicate a specific week and day
    time_cols = [c for c in df.columns if re.search(r'W(?:ee)?k?\s*\d+', str(c), re.IGNORECASE) and re.search(r'D(?:ay)?\s*\d+', str(c), re.IGNORECASE)]
    
    if not time_cols or 'ID' not in df.columns:
        continue
        
    df[existing_id_cols] = df[existing_id_cols].ffill()
    grouped = df.groupby('ID')
    
    for animal_id, group_df in grouped:
        strain = group_df['Strain'].iloc[0] if 'Strain' in existing_id_cols else np.nan
        
        for col in time_cols:
            seizures = []
            only_iis = True # Flag to check if there are no real seizure times
            
            for val in group_df[col]:
                if pd.notna(val) and val != '' and str(val).strip().lower() != 'nan':
                    v_str = str(val).strip()
                    seizures.append(v_str)
                    if v_str.upper() != 'IIS':
                        only_iis = False
                        
            if len(seizures) > 0 and not only_iis:
                filepath = find_file(strain, animal_id, col, edf_files, sheet)
                
                # Double check to prevent bad columns
                if filepath == "Cannot parse week/day":
                    continue
                    
                seizure_str = ", ".join(seizures)
                
                id_val = f"{animal_id} {col}"
                if pd.notna(strain):
                    id_val = f"{strain} {animal_id} {col}"
                        
                results.append({
                    "Recording Identifier": f"{id_val} ({sheet})",
                    "Seizure Times": seizure_str,
                    "File Path": filepath
                })

out_df = pd.DataFrame(results)
out_path = "m:\\Alex\\Python\\Seizure detection V2\\Cleaned_Seizures_V2.xlsx"
out_df.to_excel(out_path, index=False)
print("Saved to", out_path)
print("Entries with missing files:", len(out_df[out_df['File Path'] == 'File not found']))
print("Total entries:", len(out_df))
