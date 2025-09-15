#!/usr/bin/env python3
"""
Script to read and display contents of a Parquet file and save to txt
"""

import pandas as pd
import sys
import os
from datetime import datetime

class TeeOutput:
    """Class to duplicate output to both console and file"""
    def __init__(self, filename):
        self.file = open(filename, 'w', encoding='utf-8')
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        self.file.close()

def read_parquet_file(file_path, output_file):
    """
    Read and display contents of a Parquet file, saving output to file
    """
    try:
        # Check if file exists
        if not os.path.exists(file_path):
            print(f"Error: File '{file_path}' does not exist.")
            return

        print(f"Reading Parquet file: {file_path}")
        print(f"Output will be saved to: {output_file}")
        print("=" * 60)

        # Read the parquet file
        df = pd.read_parquet(file_path)

        print(f"DataFrame shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print(f"Data types:\n{df.dtypes}")
        print("\n" + "=" * 60)

        # Display first few rows
        print("First 5 rows:")
        print(df.head().to_string())
        print("\n" + "=" * 60)

        # Display basic statistics
        print("Basic statistics:")
        print(df.describe().to_string())
        print("\n" + "=" * 60)

        # Show column information in detail
        print("Detailed column information:")
        for col in df.columns:
            print(f"\nColumn: {col}")
            print(f"  Type: {df[col].dtype}")
            print(f"  Non-null count: {df[col].count()}/{len(df)}")

            # Handle different data types
            if df[col].dtype in ['int64', 'float64']:
                print(f"  Min: {df[col].min()}")
                print(f"  Max: {df[col].max()}")
                print(f"  Mean: {df[col].mean():.4f}")
            elif df[col].dtype == 'object':
                try:
                    # Try to get unique values for regular objects
                    unique_vals = df[col].unique()
                    print(f"  Unique values: {len(unique_vals)}")
                    if len(unique_vals) <= 10:
                        print(f"  Values: {unique_vals}")
                except TypeError:
                    # Handle unhashable types like numpy arrays
                    print("  Contains unhashable types (e.g., numpy arrays)")
                    print(f"  Shape of first element: {type(df[col].iloc[0])}")
                    if hasattr(df[col].iloc[0], 'shape'):
                        print(f"  Array shape: {df[col].iloc[0].shape}")
                    elif hasattr(df[col].iloc[0], '__len__'):
                        print(f"  Length of first element: {len(df[col].iloc[0])}")

            elif df[col].dtype == 'bool':
                print(f"  True count: {df[col].sum()}")
                print(f"  False count: {len(df) - df[col].sum()}")

            # Show sample values safely
            try:
                sample_vals = df[col].head(3).tolist()
                print(f"  Sample values: {sample_vals}")
            except:
                print(f"  Sample values: [Cannot convert to list - {type(df[col].iloc[0])}]")

        # If there are not too many rows, show all
        if len(df) <= 50:
            print("\n" + "=" * 60)
            print("All data:")
            print(df.to_string())
        else:
            print(f"\nDataset has {len(df)} rows. Showing first and last 10 rows:")
            print("\nFirst 10 rows:")
            print(df.head(10).to_string())
            print("\nLast 10 rows:")
            print(df.tail(10).to_string())

        return df

    except Exception as e:
        print(f"Error reading file: {e}")
        import traceback
        print("Full traceback:")
        traceback.print_exc()
        return None

def main():
    # Default file path
    default_file = "/home/lab/wy/Isaac-GR00T/demo_data/robot_sim.PickNPlace/data/chunk-000/episode_000000.parquet"

    # Use command line argument if provided, otherwise use default
    file_path = sys.argv[1] if len(sys.argv) > 1 else default_file

    # Generate output filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    output_file = f"{base_name}_contents_{timestamp}.txt"

    print(f"Starting parquet file analysis...")
    print(f"Input file: {file_path}")
    print(f"Output file: {output_file}")
    print("-" * 60)

    # Setup tee output to both console and file
    original_stdout = sys.stdout
    tee = TeeOutput(output_file)

    try:
        # Redirect stdout
        sys.stdout = tee

        # Read and analyze the file
        df = read_parquet_file(file_path, output_file)

        if df is not None:
            print("\n" + "=" * 60)
            print("SUMMARY:")
            print(f"✓ Parquet file read successfully!")
            print(f"✓ Total rows: {len(df)}")
            print(f"✓ Total columns: {len(df.columns)}")
            print(f"✓ Output saved to: {output_file}")
            print(f"✓ File size: {os.path.getsize(file_path)} bytes")

    finally:
        # Restore original stdout and close file
        sys.stdout = original_stdout
        tee.close()

    print(f"\n✓ Analysis complete! Output saved to: {output_file}")

if __name__ == "__main__":
    main()