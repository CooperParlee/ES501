import pandas as pd
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog
from scipy.optimize import curve_fit
import numpy as np

def select_file():
    """Open a file dialog to select an Excel file"""
    root = Tk()
    root.withdraw()  # Hide the main window
    root.attributes('-topmost', True)  # Bring dialog to front
    
    file_path = filedialog.askopenfilename(
        title="Select Excel File",
        filetypes=[("Excel files", "*.xlsx *.xls"), ("All files", "*.*")]
    )
    root.destroy()
    return file_path

def read_stress_strain_data(file_path):
    """Read all sheets ending with '_raw' and extract stress-strain data"""
    # Load the Excel file
    xl_file = pd.ExcelFile(file_path)
    
    # Column names to look for
    strain_col = "Tensile strain (Auto-X 750)(mm/mm)"
    stress_col = "Stress (MPa)"
    
    data_dict = {}
    
    # Filter sheets that end with '_raw'
    raw_sheets = [sheet for sheet in xl_file.sheet_names if sheet.endswith('_raw')]
    
    print(f"Found {len(raw_sheets)} sheets with '_raw' suffix:")
    
    for sheet_name in raw_sheets:
        print(f"  - {sheet_name}")
        
        # Read the sheet
        df = pd.read_excel(file_path, sheet_name=sheet_name)
        
        # Check if required columns exist
        if strain_col in df.columns and stress_col in df.columns:
            # Extract the sample name (remove '_raw' suffix)
            sample_name = sheet_name.replace('_raw', '')
            
            # Store strain and stress data
            data_dict[sample_name] = {
                'strain': df[strain_col].dropna(),
                'stress': df[stress_col].dropna()
            }
        else:
            print(f"    Warning: Required columns not found in {sheet_name}")
    
    return data_dict

def plot_stress_strain(data_dict):
    """Create a stress-strain diagram for all samples"""
    plt.figure(figsize=(12, 8))
    
    # Define accessible marker styles
    markers = ['o', 's', '^', 'D']  # circle, square, triangle, diamond
    
    # Plot each sample with different markers
    for idx, (sample_name, data) in enumerate(data_dict.items()):
        marker_style = markers[idx % len(markers)]  # Cycle through markers
        plt.plot(data['strain'], data['stress'], 
                label=sample_name, linewidth=2, marker=marker_style, 
                markersize=6, markevery=max(1, len(data['strain'])//10))
    
    # Formatting
    plt.xlabel('Tensile Strain (mm/mm)', fontsize=12)
    plt.ylabel('Stress (MPa)', fontsize=12)
    plt.title('Stress-Strain Diagram: Unworked and Work-Hardened Specimens', 
             fontsize=14)
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Show the plot
    plt.show()

def plot_all_fits(all_results):
    """
    Plot fit comparisons for all samples in separate subplots.
    
    Parameters:
    -----------
    all_results : dict
        Dictionary of results from calculate_all_samples()
    """
    # Filter out failed samples
    valid_samples = {name: res for name, res in all_results.items() 
                     if res and res['hollomon']['K']}
    
    n_samples = len(valid_samples)
    if n_samples == 0:
        print("No valid results to plot")
        return
    
    # Calculate grid dimensions
    n_cols = min(2, n_samples)
    n_rows = (n_samples + n_cols - 1) // n_cols
    
    # Create figure with subplots
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 6*n_rows))
    
    # Handle single subplot case
    if n_samples == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    # Plot each sample
    for idx, (sample_name, results) in enumerate(valid_samples.items()):
        ax = axes[idx]
        
        # Extract data
        strain_data = results['plastic_data']['strain']
        stress_data = results['plastic_data']['stress']
        
        # Generate smooth curves
        strain_smooth = np.linspace(strain_data.min(), strain_data.max(), 200)
        
        # Hollomon fit
        K_h = results['hollomon']['K']
        n_h = results['hollomon']['n']
        stress_hollomon = K_h * strain_smooth**n_h
        
        # Ludwik fit
        sigma_0 = results['ludwik']['sigma_0']
        K_l = results['ludwik']['K']
        n_l = results['ludwik']['n']
        stress_ludwik = sigma_0 + K_l * strain_smooth**n_l
        
        # Plot on subplot
        ax.scatter(strain_data, stress_data, s=30, alpha=0.6,
                   label='Experimental Data', color='black', zorder=3)
        ax.plot(strain_smooth, stress_hollomon, 'b-', linewidth=2.5,
                label=f'Hollomon (R²={results["hollomon"]["R_squared"]:.4f})')
        ax.plot(strain_smooth, stress_ludwik, 'r--', linewidth=2.5,
                label=f'Ludwik (R²={results["ludwik"]["R_squared"]:.4f})')
        
        # Format subplot
        ax.set_xlabel('True Strain (mm/mm)', fontsize=10, fontweight='bold')
        ax.set_ylabel('True Stress (MPa)', fontsize=10, fontweight='bold')
        ax.set_title(f'{sample_name}', fontsize=11, fontweight='bold')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_samples, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.show()
def export_results_to_dataframe(all_results):
    """
    Export all results to a pandas DataFrame for easy viewing/export.
    
    Parameters:
    -----------
    all_results : dict
        Dictionary of results from calculate_all_samples()
    
    Returns:
    --------
    pandas.DataFrame : DataFrame with all parameters for all samples
    """
    data = []
    
    for sample_name, results in all_results.items():
        if results:
            row = {
                'Sample': sample_name,
                'Hollomon_K': results['hollomon']['K'],
                'Hollomon_n': results['hollomon']['n'],
                'Hollomon_R²': results['hollomon']['R_squared'],
                'Ludwik_σ₀': results['ludwik']['sigma_0'],
                'Ludwik_K': results['ludwik']['K'],
                'Ludwik_n': results['ludwik']['n'],
                'Ludwik_R²': results['ludwik']['R_squared'],
                'Data_Points': results['data_points_used']
            }
        else:
            row = {
                'Sample': sample_name,
                'Hollomon_K': None,
                'Hollomon_n': None,
                'Hollomon_R²': None,
                'Ludwik_σ₀': None,
                'Ludwik_K': None,
                'Ludwik_n': None,
                'Ludwik_R²': None,
                'Data_Points': None
            }
        data.append(row)
    
    return pd.DataFrame(data)


def plot_fit_comparison(results, sample_name):
    """
    Plot the plastic region data with Hollomon and Ludwik fit lines.
    
    Parameters:
    -----------
    results : dict
        Results dictionary from calculate_ludwik_hollomon_parameters()
    sample_name : str
        Name of the sample
    """
    if not results or not results['hollomon']['K']:
        print(f"Cannot plot {sample_name}: No valid results")
        return
    
    # Extract plastic region data
    strain_data = results['plastic_data']['strain']
    stress_data = results['plastic_data']['stress']
    
    # Generate smooth curves for fitted equations
    strain_smooth = np.linspace(strain_data.min(), strain_data.max(), 200)
    
    # Hollomon fit
    K_h = results['hollomon']['K']
    n_h = results['hollomon']['n']
    stress_hollomon = K_h * strain_smooth**n_h
    
    # Ludwik fit
    sigma_0 = results['ludwik']['sigma_0']
    K_l = results['ludwik']['K']
    n_l = results['ludwik']['n']
    stress_ludwik = sigma_0 + K_l * strain_smooth**n_l
    
    # Create plot
    plt.figure(figsize=(10, 7))
    
    # Plot experimental data
    plt.scatter(strain_data, stress_data, s=30, alpha=0.6, 
                label='Experimental Data (Plastic Region)', color='black', zorder=3)
    
    # Plot Hollomon fit
    plt.plot(strain_smooth, stress_hollomon, 'b-', linewidth=2.5,
             label=f'Hollomon: σ = {K_h:.1f}ε^{n_h:.4f} (R²={results["hollomon"]["R_squared"]:.4f})')
    
    # Plot Ludwik fit
    plt.plot(strain_smooth, stress_ludwik, 'r--', linewidth=2.5,
             label=f'Ludwik: σ = {sigma_0:.1f} + {K_l:.1f}ε^{n_l:.4f} (R²={results["ludwik"]["R_squared"]:.4f})')
    
    # Formatting
    plt.xlabel('True Strain (mm/mm)', fontsize=12, fontweight='bold')
    plt.ylabel('True Stress (MPa)', fontsize=12, fontweight='bold')
    plt.title(f'Ludwik and Hollomon Fit: {sample_name}', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

def calculate_ludwik_hollomon_parameters(df, yield_stress=None, strain_threshold=0.002):
    """
    Calculate Ludwik and Hollomon equation parameters from stress-strain data.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame containing true stress and strain data
    yield_stress : float, optional
        Yield stress value. If None, will be estimated from data
    strain_threshold : float, optional
        Minimum strain value to use for fitting (default 0.002 to focus on plastic region)
    
    Returns:
    --------
    dict : Dictionary containing:
        - 'hollomon': {'K': float, 'n': float, 'R_squared': float}
        - 'ludwik': {'sigma_0': float, 'K': float, 'n': float, 'R_squared': float}
    """
    
    # Extract column names
    stress_col = "True Stress (MPa)"
    strain_col = "True Strain (mm/mm)"
    
    # Get data and remove NaN values
    stress = df[stress_col].dropna().values
    strain = df[strain_col].dropna().values
    
    # Ensure arrays are same length
    min_len = min(len(stress), len(strain))
    stress = stress[:min_len]
    strain = strain[:min_len]
    
    # Filter for plastic region (strain > threshold)
    mask = strain > strain_threshold
    strain_plastic = strain[mask]
    stress_plastic = stress[mask]
    
    if len(strain_plastic) < 3:
        raise ValueError(f"Insufficient data points in plastic region (strain > {strain_threshold})")
    
    # Estimate yield stress if not provided
    if yield_stress is None:
        yield_stress = stress_plastic[0]
    
    # --- HOLLOMON EQUATION: σ = K * ε^n ---
    def hollomon(strain, K, n):
        return K * strain**n
    
    # Fit Hollomon equation
    try:
        hollomon_params, _ = curve_fit(hollomon, strain_plastic, stress_plastic, 
                                       p0=[500, 0.2], maxfev=10000)
        K_hollomon, n_hollomon = hollomon_params
        
        # Calculate R-squared for Hollomon
        stress_pred_hollomon = hollomon(strain_plastic, K_hollomon, n_hollomon)
        ss_res_hollomon = np.sum((stress_plastic - stress_pred_hollomon)**2)
        ss_tot = np.sum((stress_plastic - np.mean(stress_plastic))**2)
        r_squared_hollomon = 1 - (ss_res_hollomon / ss_tot)
        
    except Exception as e:
        print(f"Warning: Hollomon fit failed - {e}")
        K_hollomon, n_hollomon, r_squared_hollomon = None, None, None
    
    # --- LUDWIK EQUATION: σ = σ_0 + K * ε^n ---
    def ludwik(strain, K, n):
        return yield_stress + K * strain**n
    
    # Fit Ludwik equation
    try:
        ludwik_params, _ = curve_fit(ludwik, strain_plastic, stress_plastic,
                                     p0=[300, 0.2], maxfev=10000)
        K_ludwik, n_ludwik = ludwik_params
        
        # Calculate R-squared for Ludwik
        stress_pred_ludwik = ludwik(strain_plastic, K_ludwik, n_ludwik)
        ss_res_ludwik = np.sum((stress_plastic - stress_pred_ludwik)**2)
        r_squared_ludwik = 1 - (ss_res_ludwik / ss_tot)
        
    except Exception as e:
        print(f"Warning: Ludwik fit failed - {e}")
        K_ludwik, n_ludwik, r_squared_ludwik = None, None, None
    
    # Return results
    results = {
        'hollomon': {
            'K': K_hollomon,
            'n': n_hollomon,
            'R_squared': r_squared_hollomon,
            'equation': f'σ = {K_hollomon:.2f} * ε^{n_hollomon:.4f}' if K_hollomon else None
        },
        'ludwik': {
            'sigma_0': yield_stress,
            'K': K_ludwik,
            'n': n_ludwik,
            'R_squared': r_squared_ludwik,
            'equation': f'σ = {yield_stress:.2f} + {K_ludwik:.2f} * ε^{n_ludwik:.4f}' if K_ludwik else None
        },
        'data_points_used': len(strain_plastic),
        'plastic_data': {
            'strain': strain_plastic,
            'stress': stress_plastic
        }
    }
    
    return results


def calculate_all_samples(file_path, strain_threshold=0.002):
    """
    Calculate Ludwik and Hollomon parameters for all '_raw' tabs in an Excel file.
    
    Parameters:
    -----------
    file_path : str
        Path to the Excel file
    strain_threshold : float, optional
        Minimum strain value to use for fitting (default 0.002)
    
    Returns:
    --------
    dict : Dictionary with sample names as keys and results dictionaries as values
    """
    # Load the Excel file
    xl_file = pd.ExcelFile(file_path)
    
    # Filter sheets that end with '_raw'
    raw_sheets = [sheet for sheet in xl_file.sheet_names if sheet.endswith('_raw')]
    
    print(f"\nFound {len(raw_sheets)} sheets with '_raw' suffix")
    print(f"Calculating Ludwik and Hollomon parameters...\n")
    
    all_results = {}
    
    for sheet_name in raw_sheets:
        # Extract sample name (remove '_raw' suffix)
        sample_name = sheet_name.replace('_raw', '')
        
        print(f"Processing: {sample_name}...")
        
        try:
            # Read the sheet
            df = pd.read_excel(file_path, sheet_name=sheet_name)
            
            # Calculate parameters
            results = calculate_ludwik_hollomon_parameters(df, strain_threshold=strain_threshold)
            
            # Store results
            all_results[sample_name] = results
            
            print(f"  ✓ Success")
            
        except Exception as e:
            print(f"  ✗ Error: {e}")
            all_results[sample_name] = None
    
    return all_results


def print_results(results, sample_name="Sample"):
    """
    Print the calculated parameters in a formatted way.
    
    Parameters:
    -----------
    results : dict
        Results dictionary from calculate_ludwik_hollomon_parameters()
    sample_name : str
        Name of the sample (optional)
    """
    print(f"\n{'='*60}")
    print(f"Results for {sample_name}")
    print(f"{'='*60}")
    print(f"Data points used: {results['data_points_used']}")
    
    print(f"\n--- HOLLOMON EQUATION: σ = K * ε^n ---")
    if results['hollomon']['K']:
        print(f"K (Strength Coefficient): {results['hollomon']['K']:.2f} MPa")
        print(f"n (Strain Hardening Exponent): {results['hollomon']['n']:.4f}")
        print(f"R² (Goodness of Fit): {results['hollomon']['R_squared']:.4f}")
        print(f"Equation: {results['hollomon']['equation']}")
    else:
        print("Fitting failed")
    
    print(f"\n--- LUDWIK EQUATION: σ = σ₀ + K * ε^n ---")
    if results['ludwik']['K']:
        print(f"σ₀ (Yield Stress): {results['ludwik']['sigma_0']:.2f} MPa")
        print(f"K (Strength Coefficient): {results['ludwik']['K']:.2f} MPa")
        print(f"n (Strain Hardening Exponent): {results['ludwik']['n']:.4f}")
        print(f"R² (Goodness of Fit): {results['ludwik']['R_squared']:.4f}")
        print(f"Equation: {results['ludwik']['equation']}")
    else:
        print("Fitting failed")
    print(f"{'='*60}\n")


def print_all_results(all_results):
    """
    Print results for all samples in a formatted way.
    
    Parameters:
    -----------
    all_results : dict
        Dictionary of results from calculate_all_samples()
    """
    for sample_name, results in all_results.items():
        if results:
            print_results(results, sample_name)
        else:
            print(f"\n{'='*60}")
            print(f"Results for {sample_name}")
            print(f"{'='*60}")
            print("No results available (processing failed)")
            print(f"{'='*60}\n")


def export_results_to_dataframe(all_results):
    """
    Export all results to a pandas DataFrame for easy viewing/export.
    
    Parameters:
    -----------
    all_results : dict
        Dictionary of results from calculate_all_samples()
    
    Returns:
    --------
    pandas.DataFrame : DataFrame with all parameters for all samples
    """
    data = []
    
    for sample_name, results in all_results.items():
        if results:
            row = {
                'Sample': sample_name,
                'Hollomon_K': results['hollomon']['K'],
                'Hollomon_n': results['hollomon']['n'],
                'Hollomon_R²': results['hollomon']['R_squared'],
                'Ludwik_σ₀': results['ludwik']['sigma_0'],
                'Ludwik_K': results['ludwik']['K'],
                'Ludwik_n': results['ludwik']['n'],
                'Ludwik_R²': results['ludwik']['R_squared'],
                'Data_Points': results['data_points_used']
            }
        else:
            row = {
                'Sample': sample_name,
                'Hollomon_K': None,
                'Hollomon_n': None,
                'Hollomon_R²': None,
                'Ludwik_σ₀': None,
                'Ludwik_K': None,
                'Ludwik_n': None,
                'Ludwik_R²': None,
                'Data_Points': None
            }
        data.append(row)
    
    return pd.DataFrame(data)

def main():
    """Main function to run the program"""
    print("Stress-Strain Diagram Generator")
    print("=" * 50)
    print("Please select your Excel file...")
    
    # Select file
    file_path = select_file()
    
    if not file_path:
        print("No file selected. Exiting...")
        return
    
    print(f"\nSelected file: {file_path}")
    print("\nReading data...")
    
    # Read data
    data_dict = read_stress_strain_data(file_path)
    
    results = calculate_all_samples(file_path)
    plot_all_fits(results)

    if not data_dict:
        print("\nNo valid data found. Please check your Excel file format.")
        return
    
    print(f"\nSuccessfully loaded {len(data_dict)} sample(s)")
    print("\nGenerating plot...")
    
    # Create plot
    plot_stress_strain(data_dict)
    
    print("\nDone!")

if __name__ == "__main__":
    main()