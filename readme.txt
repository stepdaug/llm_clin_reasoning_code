System Requirements
Operating System - Tested on Windows 11, compatible with all operating systems running python

Software Dependencies - The following specific versions were used for development and testing:
Python Version: 3.13.5
pandas==2.3.2
seaborn==0.13.2
matplotlib==3.10.5
numpy==2.2.6
scipy==1.16.1

No non-standard hardware is required. All analyses can be run on a standard laptop with 8GB+ RAM.

Installation Guide
Instructions
    Install Python: Download and install from python.org.
    Clone/Download: Unzip this package into a local directory.
    Install Dependencies: Open a terminal/command prompt in the folder and run:
    code Bash
    pip install pandas seaborn matplotlib numpy scipy
Typical Install Time
    Estimated time: 2–5 minutes (depending on internet speed)

Instructions to run
Ensure the following files are in the same folder as the script:
    analysis_script.py
    df_1000_data.csv
    df_full_10k_data.csv

Run the script via terminal:
code Bash
python analysis_script.py

Expected Output
    Plots: The script will generate and save several high-resolution figures (Figure 3, Figure 4, Figure 5, etc)
    Console: A detailed statistical summary (Chi-square and Kruskal-Wallis results) will be printed to the terminal.

Expected Run Time <1 minute on a standard desktop computer

Instructions for Use
How to run on your own data
    Format your input data to match the column headers in df_1000_data.csv.
    Update the OUTPUT_DIR path at the top of the script to your preferred save location.
    Run the script as described in the Demo section.