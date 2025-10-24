import pandas as pd
import numpy as np
from tkinter import Tk
from tkinter.filedialog import askopenfilename,asksaveasfile
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from scipy.stats import linregress
from scipy.signal import savgol_filter

metadata_lines = 10
moving_av_width = 8
offset_strain_c = 0.002

plastic_lower_strain = 0.01
plastic_upper_strain = 0.05

def plot_stress_strain(df, strain_col_str, stress_col_str, material_name="Undefined Material", legend=False):
    if strain_col_str not in df.columns or stress_col_str not in df.columns:
        print(f"Error: One or both columns not found: {strain_col_str}, {stress_col_str}")
        return

    plt.figure(figsize=(8, 6))
    plt.plot(df[strain_col_str], df[stress_col_str], label='Stress-Strain Curve', color='blue')
    plt.xlabel(strain_col_str )
    plt.ylabel(stress_col_str)
    plt.title(f"Stress-Strain Curve for {material_name}")
    plt.grid(True)
    if legend:
        plt.legend()
        
    plt.tight_layout()
    plt.show()

def plot_true_stress_strain(df, true_strain_col_str, true_stress_col_str, strain_col_str, stress_col_str, material_name="Undefined Material", legend=True):
    if strain_col_str not in df.columns or stress_col_str not in df.columns or true_strain_col_str not in df.columns or true_stress_col_str not in df.columns:
        print(f"Error: One or more columns not found: {strain_col_str}, {stress_col_str}, {true_strain_col_str}, {true_stress_col_str}")
        return

    plt.figure(figsize=(8, 6))
    plt.plot(df[strain_col_str], df[stress_col_str], label='Nominal Stress-Strain', color='blue', linestyle="dashed")
    plt.plot(df[true_strain_col_str], df[true_stress_col_str], label='True Stress-Strain', color='green')
    plt.xlabel(strain_col_str)
    plt.ylabel(stress_col_str)
    plt.title(f"True and Nominal Stress-Strain Curve for {material_name}")
    plt.grid(True)
    if legend:
        plt.legend()
        
    plt.tight_layout()
    plt.show()

def find_s_yield (df, strain_col_str, stress_col_str, youngs, offset_strain_p = offset_strain_c):
    if strain_col_str not in df.columns or stress_col_str not in df.columns:
        print(f"Error: One or both columns not found: {strain_col_str}, {stress_col_str}")
        return
    strain = df[strain_col_str]
    stress = df[stress_col_str]

    strain_max = max(strain)

    def f_offset (x):
        return (x - offset_strain_p) * youngs *1000 # GPa to MPa

    f_stress_strain = interp1d(strain, stress, kind="linear", fill_value="extrapolate")

    def diff (x):
        return f_stress_strain(x) - f_offset(x)

    try:
        yield_strain = brentq(diff, offset_strain_p, strain_max)
        yield_stress = f_stress_strain(yield_strain)
        return yield_strain, yield_stress
    except ValueError:
        print("No intersection found")
        return None,None


def plot_two_percent (df, strain_col_str, stress_col_str, youngs, material_name="Undefined Material", legend=True, offset_strain_p = offset_strain_c):
    if strain_col_str not in df.columns or stress_col_str not in df.columns:
        print(f"Error: One or both columns not found: {strain_col_str}, {stress_col_str}")
        return
    strain = df[strain_col_str]
    stress = df[stress_col_str]

    offset_stress = strain * youngs *1000
    offset_strain = strain + offset_strain_p
    stop_index = 200

    plt.figure(figsize=(8, 6))
    plt.plot(strain, stress, label='Stress-Strain Curve', color='blue')
    plt.plot(offset_strain[:stop_index], offset_stress[:stop_index], label=str(offset_strain_p*100) + '% Offset Line', color='orange', linestyle='dashed')
    plt.xlabel(strain_col_str)
    plt.ylabel(stress_col_str)
    plt.title(f"Stress-Strain Curve for {material_name} w/ {offset_strain_p*100}% Offset Line")
    plt.grid(True)
    if legend:
        plt.legend()
        
    plt.tight_layout()
    plt.show()

def read_Instron_metadata(filepath, metadata_lines=9):
    metadata = {}

    with open(filepath, 'r', encoding='utf-8') as f:
        for _ in range(metadata_lines):
            line = f.readline()
            parts = line.strip().split(',')
            if len(parts) >= 2:
                key = parts[0].strip()
                value = parts[1].strip().replace('"', '') 
                metadata[key] = value

    return metadata


def ImportCSVtoTensile (filepath):
    try:
        df = pd.read_csv(filepath, skiprows=metadata_lines, header = [0, 1]) 
        # header allows for two lines of "header" to accomodate head and units
        df.columns = [f"{col[0]}{col[1]}" for col in df.columns]

        print(f"Import file '{filepath}' successfully.")

        return df

    except FileNotFoundError:
        print("File not found. Check file name.")
    except pd.errors.EmptyDataError:
        print("Error: File is empty or incorrectly formatted.")
    except Exception as e:
        print(f"Unexpected error: {e}")

def regress_Hollomon (df, yield_strain, t_strain_col, t_stress_col):
    #plastic_region = df[(df[t_stress_col] > yield_true_stress) & (df[t_stress_col] < ultimate_true_stress)]

    plastic_region = df[df[t_strain_col].between(plastic_lower_strain, plastic_upper_strain)].copy()

    plastic_region[t_strain_col] = plastic_region[t_strain_col]

    print(plastic_region[t_stress_col])

    log_strain = np.log(plastic_region[t_strain_col])
    log_stress = np.log(plastic_region[t_stress_col])

    # Run a linear regression of the logs
    n, K, r_value, _, _ = linregress(log_strain, log_stress)

    print (f"{n} {K} r={r_value}")

    return n, np.exp(K)

def regress_Ludwik (df, yield_true_stress, ultimate_true_stress, t_strain_col, t_stress_col):
    # Basically do the same thing as Holloman but subtract yield stress
    plastic_region = df[df[t_strain_col].between(plastic_lower_strain, plastic_upper_strain)]

    print(plastic_region[t_stress_col])

    log_strain = np.log(plastic_region[t_strain_col])
    log_stress = np.log(plastic_region[t_stress_col] - yield_true_stress)
    print(log_stress)

    mask = np.isfinite(log_strain) & np.isfinite(log_stress)
    log_strain = log_strain[mask]
    log_stress = log_stress[mask]

    # Run a linear regression of the logs
    n, K, r_value, _, _ = linregress(log_strain, log_stress)

    print (f"L {n} {K} r={r_value}")

    return n, np.exp(K)

def plot_Hollo_Ludwik (true_stress_col_str, true_strain_col_str, hollo_eqn, hollo_textual, ludwik_eqn, ludwik_textual, yield_strain, legend=True):
    plt.figure(figsize=(8, 6))

    true_strain = df[true_strain_col_str]
    plastic_strain = np.linspace(plastic_lower_strain, plastic_upper_strain, 69)

    plt.plot(true_strain, df[true_stress_col_str], label='True Stress-Strain', color='green')
    plt.plot(plastic_strain, hollo_eqn(plastic_strain - yield_strain), label='Hollomon Equation ' + hollo_textual, color='red', linestyle="dashed")
    plt.plot(plastic_strain, ludwik_eqn(plastic_strain), label='Ludwik Equation ' + ludwik_textual, color='blue', linestyle="dashed")
    
    plt.xlabel(true_strain_col_str)
    plt.ylabel(true_stress_col_str)
    plt.title(f"True Stress-Strain Curve with Hollomon, Ludwik Approximations for {material_name}")
    plt.grid(True)
    if legend:
        plt.legend()
        
    plt.tight_layout()
    plt.show()

def generate_Moduli (df, yield_stress, yield_strain, true_strain_col_str, true_stress_col_str, window=21, polyorder=2):
    # Compute Plastic Strain
    df[PLASTIC_STRAIN_COL] = df[true_strain_col_str] - yield_strain

    # Filter only plastic region
    df_tang = df[df[PLASTIC_STRAIN_COL] >= 0].copy()

    # Optional: trim to UTS
    uts_index = df_tang[true_stress_col_str].idxmax()
    df_tang = df_tang.loc[:uts_index].copy()

    # Smooth and compute derivative using Savitzky-Golay filter
    stress_smoothed = savgol_filter(df_tang[true_stress_col_str], window_length=window, polyorder=polyorder)
    strain_smoothed = savgol_filter(df_tang[PLASTIC_STRAIN_COL], window_length=window, polyorder=polyorder)

    # Derivative (numerical)
    d_stress = np.gradient(stress_smoothed)
    d_strain = np.gradient(strain_smoothed)

    tangent_modulus = d_stress / d_strain / 1000  # Convert MPa to GPa

    df_tang["Tangent Modulus (GPa)"] = tangent_modulus

    # Optionally downsample to 99 points
    if len(df_tang) > 99:
        df_tang = df_tang.iloc[::len(df_tang)//99]

    return df_tang

def plot_tangent_moduli(df, df_tang, yield_stress, ultimate_stress, material_name="Undefined Material", legend=True):
    plt.figure(figsize=(10, 6))

    

    # Filter out NaNs and non-finite values
    mask = np.isfinite(df_tang[PLASTIC_STRAIN_COL]) & np.isfinite(df_tang["Tangent Modulus (GPa)"])
    df_tang = df_tang[mask].reset_index(drop=True)
    
    plt.plot(df[PLASTIC_STRAIN_COL], df[TRUE_STRESS_COL_NAME], label="True Stress", color="blue")
    plt.xlabel("Plastic Strain (mm/mm)")
    plt.ylabel("True Stress (MPa)", color="blue")
    plt.tick_params(axis='y', labelcolor="blue")

    x = df_tang[PLASTIC_STRAIN_COL].values
    moduli = df_tang["Tangent Modulus (GPa)"].values*1000
    y = np.empty_like(x)
    y[0] = yield_stress

    for i in range(0, len(y)-1):
        y[i+1] = y[i] + moduli[i]*(x[i+1] - x[i])


    plt.plot(x, y, label="Tangent Modulus Approximation", color="red", linestyle="dashed")

    plt.title(f"True Stress and Tangent Modulus vs Plastic Strain - {material_name}")
    if legend:
        plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_tangent_moduli2(df, tang_mod, yield_strain, yield_stress, ultimate_strain, ultimate_stress):
    tang_mod = tang_mod.sort_values(by=PLASTIC_STRAIN_COL)
    x_tang = tang_mod[PLASTIC_STRAIN_COL][:-1]
    y_tang = tang_mod[TRUE_STRESS_COL_NAME][:-1]

    print(ultimate_strain)
    x_bkin = np.array([0, ultimate_strain])
    y_bkin = np.array([yield_stress, ultimate_stress])

    plastic = df.copy()
    plastic[TRUE_STRAIN_COL_NAME] = plastic[TRUE_STRAIN_COL_NAME] - yield_strain
    plastic = plastic[(plastic[TRUE_STRAIN_COL_NAME] > 0) & (plastic[TRUE_STRAIN_COL_NAME] <= ultimate_strain)][:-4]

    plt.plot(plastic[TRUE_STRAIN_COL_NAME], plastic[TRUE_STRESS_COL_NAME], label="Experimental")
    plt.plot(x_bkin, y_bkin, label="BKIN Fit", color="black", linestyle="dashed")
    plt.plot(x_tang, y_tang, label="MKIN Fit, n=74", color="red", linestyle="dashed")
    plt.ylim(0, 350)
    plt.grid()
    plt.xlabel("Plastic Strain (mm/mm)")
    plt.ylabel("True Stress (MPa)")
    plt.legend()
    plt.title("BKIN, MKIN Plastic Region True Stress-Strain Approximations")
    plt.show()

def generate_Moduli2(df, yield_stress, yield_strain, ultimate_stress, ultimate_strain, intermediate_bound = 0.02):
    df[PLASTIC_STRAIN_COL] = df[TRUE_STRAIN_COL_NAME] - yield_strain

    inflection_range = df[(df[STRESS_COL_NAME] >= yield_stress) & (df[STRAIN_COL_NAME] < intermediate_bound)]
    plastic_range = df[(df[STRAIN_COL_NAME] > intermediate_bound) & (df[STRESS_COL_NAME] <= ultimate_stress)].iloc[:-2]
    
    if len(inflection_range) > 50:
        indicies = np.linspace(0, len(inflection_range) - 1, 50, dtype=int)
        sampled_df_inflection = inflection_range.iloc[indicies]
    else:
        sampled_df_inflection = inflection_range
    
    if len(plastic_range) > 25:
        indicies = np.linspace(0, len(plastic_range) - 1, 25, dtype=int)
        sampled_df_plastic = plastic_range.iloc[indicies]
    else:
        sampled_df_plastic = plastic_range

    combined_df = pd.concat([sampled_df_inflection, sampled_df_plastic]).sort_index()
    return combined_df[[PLASTIC_STRAIN_COL, TRUE_STRESS_COL_NAME]]

print("Tensile Tester")

Tk().withdraw()

# Open file dialog
filepath = askopenfilename(
    title="Select Instron CSV File",
    filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
)

metadata = {}
area = -1
initial_len = -1
material_name =''
operator=''

STRESS_COL_NAME = "Stress (MPa)"
TRUE_STRESS_COL_NAME = "True Stress (MPa)"
STRAIN_COL_NAME = "Strain (mm/mm)"
TRUE_STRAIN_COL_NAME = "True Strain (mm/mm)"

PLASTIC_STRAIN_COL = "Plastic Strain"

if filepath:
    print(f"Selected file: {filepath}")
    metadata = read_Instron_metadata(filepath, metadata_lines = metadata_lines)

    if metadata["Specimen properties : Area"]:
        area = float(metadata["Specimen properties : Area"])
    else:
        area = float(input("Enter the gauge area A (in mm^2): "))
    if metadata["Specimen properties : Length"]:
        initial_len = float(metadata["Specimen properties : Length"])
    else:
        initial_len = float(input("Enter the gauge length L (in mm): "))
    if metadata["Specimen text inputs : Material"]:
        material_name = metadata["Specimen text inputs : Material"]
    if metadata["Specimen text inputs : Operator"]:
        operator = metadata["Specimen text inputs : Operator"]

    df = ImportCSVtoTensile(filepath)

    extension_col_name = "Extension (mm)"

    print (df.columns)

    if "Tensile strain (Auto-X 750)(mm/mm)" in df.columns:
        print("Using the Auto-X750 because column detected.")
        extension_col_name = "N/A"
        STRAIN_COL_NAME = "Tensile strain (Auto-X 750)(mm/mm)"
    elif "Strain(mm/mm)" in df.columns:
        print("Detected weird column. Using it.")
        extension_col_name = "N/A"
        STRAIN_COL_NAME = "Strain(mm/mm)"
    else:
        df[STRAIN_COL_NAME] = df[extension_col_name]/initial_len

    if "Load(N)" in df.columns:
        print("using Load(N) column")
        load_col_name = "Load(N)"
    elif "Force(N)" in df.columns:
        print ("Using Force N columns")
        load_col_name = "Force(N)"
    else:
        print("error finding column for force")
        print(df.columns)

    df[STRESS_COL_NAME] = df[load_col_name]/area
    
    df["Point Moduli (GPa)"] = df[STRESS_COL_NAME].diff() / df[STRAIN_COL_NAME].diff()/1000
    df["Slope Young's (GPa)"] = df['Point Moduli (GPa)'].rolling(window=moving_av_width, center=True).mean()

    E = df["Slope Young's (GPa)"].max()
    Su = df[STRESS_COL_NAME].max()
    yield_1 = find_s_yield(df, STRAIN_COL_NAME, STRESS_COL_NAME, E)

    Sy = yield_1[1]
    strain_at_yield = yield_1[0]

    plot_stress_strain(df, STRAIN_COL_NAME, STRESS_COL_NAME, material_name)
    plot_two_percent(df, STRAIN_COL_NAME, STRESS_COL_NAME, E, material_name)

    dx = df[STRAIN_COL_NAME].diff()
    df["Trapezoidal Rule (MJ/m^3)"] = (df[STRESS_COL_NAME] + df[STRESS_COL_NAME].shift())/2 * dx
    toughness = df["Trapezoidal Rule (MJ/m^3)"].sum()
    df[TRUE_STRAIN_COL_NAME] = np.log(1 + df[STRAIN_COL_NAME])
    df[TRUE_STRESS_COL_NAME] = df[STRESS_COL_NAME] * (1 + df[STRAIN_COL_NAME])

    plot_true_stress_strain(df, TRUE_STRAIN_COL_NAME, TRUE_STRESS_COL_NAME,
    STRAIN_COL_NAME, STRESS_COL_NAME, material_name=material_name)

    try:
        u_r = np.pow(Sy, 2)/2/E
    except Exception as e:
        print('couldnt calculate a u_r for some reason '+ e)
        u_r = 0

    print(df.columns)

    # Percent elongation at "break" (actually ultimate)
    percent_elo = df.loc[df[STRESS_COL_NAME].idxmax(), STRAIN_COL_NAME]

    # Calculate Hollomon Equation

    yield_strain = Sy/E/1000

    true_yield_stress = Sy * (1 + strain_at_yield)
    true_ultimate_stress = np.max(df[TRUE_STRESS_COL_NAME])

    n_h, K_h = regress_Hollomon(df, yield_strain, TRUE_STRAIN_COL_NAME, TRUE_STRESS_COL_NAME)

    def hollomon(e):
        return K_h * np.pow(e, n_h) 
    
    n_l, K_l = regress_Ludwik(df, true_yield_stress, true_ultimate_stress, TRUE_STRAIN_COL_NAME, TRUE_STRESS_COL_NAME)

    def ludwik(e):
        return K_l * np.pow(e, n_l) + true_yield_stress

    plot_Hollo_Ludwik(TRUE_STRESS_COL_NAME, TRUE_STRAIN_COL_NAME, 
        hollomon, rf"$\sigma = {K_h:.1f} \cdot \varepsilon^{{{n_h:.2f}}}$", 
        ludwik, rf"$\sigma = {K_l:.1f} \cdot \varepsilon^{{{n_l:.2f}}} + \sigma_y$", yield_strain)

    ultimate_strain = df.loc[df[STRESS_COL_NAME] == Su, STRAIN_COL_NAME].values
    true_ultimate_strain = df.loc[df[TRUE_STRESS_COL_NAME] == df[TRUE_STRESS_COL_NAME].max(), TRUE_STRAIN_COL_NAME].values[0]
    moduli_section = generate_Moduli2(df, Sy, strain_at_yield, Su, ultimate_strain)

    plot_tangent_moduli2(df, moduli_section, np.log(strain_at_yield +1), true_yield_stress, true_ultimate_strain, true_ultimate_stress)
    

    # = generate_Moduli(df, Sy, strain_at_yield, TRUE_STRAIN_COL_NAME, TRUE_STRESS_COL_NAME)

    #plot_tangent_moduli(df, tang, Sy, material_name=material_name)

    save_path = asksaveasfile(defaultextension=".xlsx", filetypes=[("Excel Spreadsheet (.xlsx)", "*.xlsx"), ("All files", "*.*")])
    
    maxExt = 0
    if 'Extension(mm)' in df.columns:
        maxExt = df['Extension(mm)'].max()

    meta_obj = {
        "Material Name": material_name,
        "Operator": operator,
        "Max Extention (mm)": maxExt,
        "Young's Modulus (GPa)" : E,
        "Yield Strength (MPa)" : Sy,
        "Ultimate Strength (MPa)" : Su,
        "Toughness (MJ/m^3)": toughness,
        "Modulus of Resilience (kJ/m^3)": u_r,
        "Percent Elongation at Break (%)": percent_elo * 100,
    }

    metadata_df = pd.DataFrame([meta_obj])

    if save_path:
        with pd.ExcelWriter(save_path.name, engine='openpyxl') as xl:
            metadata_df.to_excel(xl, sheet_name=material_name + "_Metadata", index=False)
            df.to_excel(xl, sheet_name=material_name + "_raw", index=False)
            moduli_section.to_excel(xl, sheet_name="Tangent Moduli", index=False)
    
    
else:
    print("No file selected.")

