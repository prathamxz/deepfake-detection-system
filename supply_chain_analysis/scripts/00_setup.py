"""
Supply Chain Analysis - Phase 0: Setup
"""
import subprocess, sys, os

def install_packages():
    packages = ['pandas','numpy','matplotlib','seaborn','scikit-learn','xgboost','plotly','openpyxl','jupyter']
    print("Installing packages...")
    for pkg in packages:
        subprocess.check_call([sys.executable,'-m','pip','install',pkg,'-q','--break-system-packages'])
        print(f"  v {pkg}")
    print("\nAll packages installed successfully!")

def create_folders():
    for folder in ['data','plots','notebooks','scripts','models','outputs']:
        os.makedirs(folder, exist_ok=True)
        print(f"  v Created: {folder}/")
    print("\nFolder structure ready!")

def generate_sample_data():
    import pandas as pd
    import numpy as np
    np.random.seed(42)
    n = 1000
    df = pd.DataFrame({
        'Product type':             np.random.choice(['skincare','haircare','cosmetics'], n),
        'SKU':                      np.random.choice([f'SKU{i:04d}' for i in range(1,51)], n),
        'Price':                    np.round(np.random.uniform(5,300,n),2),
        'Availability':             np.random.randint(0,100,n),
        'Number of products sold':  np.random.randint(10,500,n),
        'Revenue generated':        np.round(np.random.uniform(1000,50000,n),2),
        'Customer demographics':    np.random.choice(['Male','Female','Non-binary','Unknown'], n),
        'Stock levels':             np.random.randint(0,200,n),
        'Lead times':               np.random.uniform(1,30,n),
        'Order quantities':         np.random.randint(5,300,n),
        'Shipping times':           np.random.randint(1,15,n),
        'Shipping carriers':        np.random.choice(['Carrier A','Carrier B','Carrier C'], n),
        'Shipping costs':           np.round(np.random.uniform(10,500,n),2),
        'Supplier name':            np.random.choice(['Supplier A','Supplier B','Supplier C','Supplier D','Supplier E'], n),
        'Location':                 np.random.choice(['Kolkata','Mumbai','Delhi','Chennai','Bangalore'], n),
        'Lead time':                np.random.randint(1,20,n),
        'Production volumes':       np.random.randint(100,5000,n),
        'Manufacturing lead time':  np.random.randint(1,30,n),
        'Manufacturing costs':      np.round(np.random.uniform(100,10000,n),2),
        'Inspection results':       np.random.choice(['Pass','Fail','Pending'], n, p=[0.7,0.2,0.1]),
        'Defect rates':             np.round(np.random.uniform(0,0.15,n),4),
        'Transportation modes':     np.random.choice(['Road','Air','Rail','Sea'], n),
        'Routes':                   np.random.choice(['Route A','Route B','Route C','Route D'], n),
        'Costs':                    np.round(np.random.uniform(500,20000,n),2),
    })
    # Inject realism - all as float to avoid int dtype issues
    mask_a  = df['Supplier name'] == 'Supplier A'
    mask_air = df['Transportation modes'] == 'Air'
    mask_rb = df['Routes'] == 'Route B'
    df.loc[mask_a,  'Defect rates']   = (df.loc[mask_a,  'Defect rates'] * 2.5).clip(0, 0.99)
    df.loc[mask_air,'Shipping costs'] = df.loc[mask_air,'Shipping costs'] * 3
    df.loc[mask_rb, 'Lead times']     = df.loc[mask_rb, 'Lead times'] * 1.8
    # Add missing values
    for col in ['Stock levels','Defect rates','Shipping costs']:
        idx = np.random.choice(df.index, size=15, replace=False)
        df.loc[idx, col] = np.nan
    df.to_csv('data/supply_chain_data.csv', index=False)
    print(f"  v Sample dataset created: data/supply_chain_data.csv ({n} rows)")

if __name__ == '__main__':
    print("=" * 60)
    print("  SUPPLY CHAIN ANALYSIS - PROJECT SETUP")
    print("=" * 60)
    install_packages()
    print()
    create_folders()
    print()
    print("Generating sample dataset...")
    generate_sample_data()
    print("\nSetup complete! Run scripts in order:")
    for s in ['01_eda','02_feature_engineering','03_research_questions',
              '04_bottleneck_analysis','05_ml_models','06_insights']:
        print(f"  python scripts/{s}.py")
