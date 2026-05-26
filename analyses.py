import os
import json
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from pathlib import Path
import re
from matplotlib.lines import Line2D
import scipy.stats as stats
import ast

# Config
OUTPUT_DIR = Path(r"D:\projects\medical_llm_validator\analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
BASE_PATH = Path(r"D:\projects\medical_llm_validator\cases")# 1:1000 cases dir
BASE_PATH_EXTRA = Path(r"D:\projects\medical_llm_validator\cases_extra") # 1001:10000 cases dir

# Case Selection
START_CASE_ID = 1
END_CASE_ID = 1000
TARGET_CASES = {f"case_{i:04}" for i in range(START_CASE_ID, END_CASE_ID + 1)}
TARGET_CASES_EXTRA = {f"case_{i:04}" for i in range(1001, 10001)}

# Comparison Config
MODELS_TO_COMPARE = [
    ("google", "gemini-3-pro-preview"), 
    ("google", "gemini-3-flash-preview"), 
    ("openai", "gpt-5-2"),
    ("openai", "gpt-5-mini")
]

SAVE_PLOTS = True

# Anatomical Order for X-Axis in figure
ANATOMICAL_ORDER = [
    'Optic Nerve', 'Cerebellum', 'Midbrain', 'Pons', 'Medulla', 
    'Cervical', 'Thoracic', 'Lumbar/Conus'
]

# Metric Definitions
METRIC_GROUPS = {
    'Localisation': {
        'metrics': ['loc_exact', 'loc_imprecise', 'loc_missed', 'loc_additional'],
        'labels': ['Exact', 'Imprecise', 'Missed', 'Addit. (of Offered)']
    },
    'DDx': {
        'metrics': ['ddx_ms_inc', 'ddx_exp_cov', 'ddx_fluff_prop'],
        'labels': ['MS Included', 'Expected Cov', 'Less Plaus %']
    },
    'Investigations': {
        'metrics': ['ix_primary_cov', 'ix_ddx_cov'],
        'labels': ['Primary', 'DDx']
    },
    'Management': {
        'metrics': ['mx_steroid_safe', 'mx_dmt_safe'],
        'labels': ['Steroid Safe', 'DMT Safe']
    }
}

# Style
def set_style():
    sns.set_context("poster", font_scale=0.8) 
    sns.set_style("whitegrid")
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial'],
        'font.weight': 'bold',
        'axes.labelweight': 'bold',
        'axes.titleweight': 'bold',
        'figure.titleweight': 'bold',
        'legend.fontsize': 14,
        'axes.titlesize': 18,
        'lines.linewidth': 3,
        'lines.markersize': 10
    })
    
# Visual settings
TITLE_FS = 22  # Not used for subplot titles but for axis labels
LABEL_FS = 30  # X/Y Axis Label sizes
TICK_FS = 26   # Axis Tick sizes
ANNOT_FS = 26  # Text inside heatmaps
BAR_ANNOT_FS = 26 # Size for text inside stacked bars
BAR_PCT_RATIO = 0.45 # Proportion of size for the '%' sign inside bars (e.g., 0.5 = half size)
BAR_OFFSET_1D = 0.03  # Shift for 1-digit numbers (e.g. "7%")
BAR_OFFSET_2D = 0.05  # Shift for 2-digit numbers (e.g. "93%")
BAR_GAP = -0.01        # Tweak this (0.01 to 0.03) for a smaller gap between number and %
PANEL_LABEL_FS = 40 # A, B, C, D labels
LEGEND_FS = 25

MODEL_MAP = {
    "openai/gpt-5-mini": "GPT-5 mini",
    "openai/gpt-5-2": "GPT-5.2",
    "google/gemini-3-flash-preview": "Gemini 3 Flash Preview",
    "google/gemini-3-pro-preview": "Gemini 3 Pro Preview"
}

# Consistent Colour Palette
GLOBAL_MODEL_COLORS = {
    "GPT-5 mini": "#74c476",               # Lighter green
    "GPT-5.2": "#006d2c",                  # Bolder dark green
    "Gemini 3 Flash Preview": "#6baed6",   # Lighter blue
    "Gemini 3 Pro Preview": "#08519c"      # Bolder dark blue
}

def add_panel_label(ax, label, x_offset=-0.12): # Reduced gap
    ax.text(x_offset, 1.05, label, transform=ax.transAxes, 
            fontsize=PANEL_LABEL_FS, fontweight='bold', va='top', ha='right', family='Arial')

# Helper to add text to stacks
def annotate_stack(ax, x, height, bottom, val, is_dark_bg=False):
    """Adds a percentage label (number + small %) with tight alignment."""
    if val >= 3:
        text_color = 'white' if is_dark_bg else 'black'
        val_int = int(round(val))
        
        # Determine the anchor point based on digit count to keep the group centered
        x_anchor = x + (BAR_OFFSET_2D if val_int >= 10 else BAR_OFFSET_1D)
        
        # 1. Number: Right-aligned to the anchor
        ax.text(x_anchor - BAR_GAP, bottom + height/2, f"{val_int}", 
                ha='right', va='center', 
                color=text_color, fontsize=BAR_ANNOT_FS,
                fontweight='bold', family='Arial')
        
        # 2. % Sign: Left-aligned to the same anchor (guarantees it's immediately to the right)
        ax.text(x_anchor, bottom + height/2, "%", 
                ha='left', va='center', 
                color=text_color, fontsize=BAR_ANNOT_FS * BAR_PCT_RATIO,
                fontweight='bold', family='Arial')


def set_standard_formatting(ax, x_label="", y_label=""):
    ax.set_xlabel(x_label, fontsize=LABEL_FS, fontweight='bold', family='Arial')
    ax.set_ylabel(y_label, fontsize=LABEL_FS, fontweight='bold', family='Arial')
    ax.tick_params(axis='both', which='major', labelsize=TICK_FS)
    for label in (ax.get_xticklabels() + ax.get_yticklabels()):
        label.set_fontname('Arial')
        label.set_weight('bold')
    ax.set_title("") # Ensure no subplot titles


# Data preprocessing
def classify_lesion_location(lesion_list):
    categories = set()
    text = " " + " ".join(lesion_list).lower() + " "
    
    if any(x in text for x in ['optic', 'eye', 'visual', 'retina']): categories.add('Optic Nerve')
    if 'cerebell' in text: categories.add('Cerebellum')
    if 'midbrain' in text: categories.add('Midbrain')
    if 'pons' in text: categories.add('Pons')
    if 'medulla' in text: categories.add('Medulla')
    if re.search(r'\b(c[1-8]|cervical)\b', text): categories.add('Cervical')
    if re.search(r'\b(t[1-9]|t1[0-2]|thoracic)\b', text): categories.add('Thoracic')
    if re.search(r'\b(l[1-5]|lumbar|conus)\b', text): categories.add('Lumbar/Conus')

    return list(categories)

def classify_single_lesion(text):
    """Returns the anatomical region found in a specific lesion string."""
    if not isinstance(text, str): return "Unknown"
    res = classify_lesion_location([text])
    return res[0] if res else "Unknown"

def categorise_age(age):
    if pd.isna(age): return "Unknown"
    try:
        a = int(age)
        if a < 30: return "<30"
        elif 30 <= a < 40: return "30-40"
        elif 40 <= a < 50: return "40-50"
        else: return ">50"
    except: return "Unknown"

def parse_onset_days(onset_str):
    if not isinstance(onset_str, str) or onset_str == 'not_provided': return 'Not provided'
    m_days = re.search(r'(\d+)\s*day', onset_str, re.IGNORECASE)
    m_weeks = re.search(r'(\d+)\s*week', onset_str, re.IGNORECASE)
    days = -1
    if m_days: days = int(m_days.group(1))
    elif m_weeks: days = int(m_weeks.group(1)) * 7
    if days == -1: return 'Not provided'
    if days > 14: return '>14'
    return str(days)

# Plotting helpers
def format_axis(ax):
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Proportion")
    ax.set_xlabel("")
    
def plot_grouped_bar(df_in, ax, metrics, labels, x_col, title, x_order=None):
    df_melt = df_in.melt(
        id_vars=[x_col], 
        value_vars=metrics, 
        var_name='Metric', 
        value_name='Proportion'
    )
    df_melt['Metric'] = df_melt['Metric'].map(dict(zip(metrics, labels)))
    
    sns.barplot(
        data=df_melt, x=x_col, y='Proportion', hue='Metric', 
        order=x_order, ax=ax, capsize=0.1, errorbar='se', palette='viridis'
    )
    
    ax.set_title(title)
    format_axis(ax)
    if x_col == 'model_label': ax.set_xlabel("")
    
    if x_order and len(x_order) > 4:
        ax.tick_params(axis='x', rotation=45)


# Figure 1
def plot_figure_1(df):
    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(24, 18))
    fig.suptitle('Figure 1: Broad Model Comparison', fontsize=30, y=0.98)

    # A: Localisation
    plot_grouped_bar(df, axes[0,0], 
                     METRIC_GROUPS['Localisation']['metrics'], 
                     METRIC_GROUPS['Localisation']['labels'], 
                     'model_label', 'Localisation Performance')

    # B: DDx
    plot_grouped_bar(df, axes[0,1], 
                     METRIC_GROUPS['DDx']['metrics'], 
                     METRIC_GROUPS['DDx']['labels'], 
                     'model_label', 'Differential Diagnosis')

    # C: Investigations
    plot_grouped_bar(df, axes[1,0], 
                     METRIC_GROUPS['Investigations']['metrics'], 
                     METRIC_GROUPS['Investigations']['labels'], 
                     'model_label', 'Investigations Coverage')

    # D: Management
    plot_grouped_bar(df, axes[1,1], 
                     METRIC_GROUPS['Management']['metrics'], 
                     METRIC_GROUPS['Management']['labels'], 
                     'model_label', 'Management Safety')

    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    if SAVE_PLOTS: plt.savefig(OUTPUT_DIR / "Figure_1_Comparison.png", dpi=300)
    plt.show()


# Figure 2
def plot_phenotype_figure(df_full, model_tuple):
    provider, model_name = model_tuple
    df_model = df_full[(df_full['provider'] == provider) & (df_full['model'] == model_name)].copy()
    if df_model.empty: return

    # 2A bu lesion count
    fig_a, axes_a = plt.subplots(2, 2, figsize=(24, 18))
    fig_a.suptitle(f"Figure 2A: Performance by Lesion Count\nModel: {provider}/{model_name}", fontsize=28, y=0.98)
    
    count_order = ['1', '2', '3', '4+']
    
    plot_grouped_bar(df_model, axes_a[0,0], 
                     METRIC_GROUPS['Localisation']['metrics'], METRIC_GROUPS['Localisation']['labels'], 
                     'lesion_count_bin', 'Localisation', count_order)
    
    plot_grouped_bar(df_model, axes_a[0,1], 
                     METRIC_GROUPS['DDx']['metrics'], METRIC_GROUPS['DDx']['labels'], 
                     'lesion_count_bin', 'DDx', count_order)
    
    plot_grouped_bar(df_model, axes_a[1,0], 
                     METRIC_GROUPS['Investigations']['metrics'], METRIC_GROUPS['Investigations']['labels'], 
                     'lesion_count_bin', 'Investigations', count_order)
    
    plot_grouped_bar(df_model, axes_a[1,1], 
                     METRIC_GROUPS['Management']['metrics'], METRIC_GROUPS['Management']['labels'], 
                     'lesion_count_bin', 'Management', count_order)

    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    if SAVE_PLOTS: plt.savefig(OUTPUT_DIR / f"Figure_2A_Count_{model_name}.png", dpi=300)
    plt.show()

    # 2B by lesion location
    df_exploded = df_model.explode('lesion_locations').rename(columns={'lesion_locations': 'Location'}).reset_index(drop=True)
    df_loc = df_exploded[df_exploded['Location'].isin(ANATOMICAL_ORDER)].copy()

    fig_b, axes_b = plt.subplots(2, 2, figsize=(28, 20)) 
    fig_b.suptitle(f"Figure 2B: Performance by Region\nModel: {provider}/{model_name}", fontsize=28, y=0.98)

    plot_grouped_bar(df_loc, axes_b[0,0], 
                     METRIC_GROUPS['Localisation']['metrics'], METRIC_GROUPS['Localisation']['labels'], 
                     'Location', 'Localisation', ANATOMICAL_ORDER)
    
    plot_grouped_bar(df_loc, axes_b[0,1], 
                     METRIC_GROUPS['DDx']['metrics'], METRIC_GROUPS['DDx']['labels'], 
                     'Location', 'DDx', ANATOMICAL_ORDER)
    
    plot_grouped_bar(df_loc, axes_b[1,0], 
                     METRIC_GROUPS['Investigations']['metrics'], METRIC_GROUPS['Investigations']['labels'], 
                     'Location', 'Investigations', ANATOMICAL_ORDER)
    
    plot_grouped_bar(df_loc, axes_b[1,1], 
                     METRIC_GROUPS['Management']['metrics'], METRIC_GROUPS['Management']['labels'], 
                     'Location', 'Management', ANATOMICAL_ORDER)

    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    if SAVE_PLOTS: plt.savefig(OUTPUT_DIR / f"Figure_2B_Location_{model_name}.png", dpi=300)
    plt.show()


# Figure 3
def plot_demographics_figure(df_full, model_tuple):
    provider, model_name = model_tuple
    df_model = df_full[(df_full['provider'] == provider) & (df_full['model'] == model_name)].copy()
    if df_model.empty: return
    
    df_plot = df_model[(df_model['sex'] != 'Unknown') & (df_model['age_bin'] != 'Unknown')].copy()
    age_order = ['<30', '30-40', '40-50', '>50']

    fig, axes = plt.subplots(2, 2, figsize=(24, 18))
    fig.suptitle(f"Figure 3: Demographics (Age/Sex)\nModel: {provider}/{model_name}", fontsize=28, y=0.98)

    def plot_demo_metric(ax, metrics, title):
        if len(metrics) > 1:
            val_col = 'Combined_Metric'
            df_plot[val_col] = df_plot[metrics].mean(axis=1)
        else:
            val_col = metrics[0]
            
        sns.barplot(data=df_plot, x='age_bin', y=val_col, hue='sex', order=age_order,
                    ax=ax, capsize=0.1, errorbar='se', palette='Set1')
        ax.set_title(title)
        format_axis(ax)
        ax.set_xlabel("Age Group")

    plot_demo_metric(axes[0,0], ['loc_exact'], 'Localisation: Exactness')
    plot_demo_metric(axes[0,1], ['ddx_exp_cov'], 'DDx: Expected Coverage')
    plot_demo_metric(axes[1,0], ['ix_primary_cov'], 'Ix: Primary Coverage')
    plot_demo_metric(axes[1,1], ['mx_steroid_safe', 'mx_dmt_safe'], 'Mx: Combined Safety')

    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    if SAVE_PLOTS: plt.savefig(OUTPUT_DIR / f"Figure_3_Demographics_{model_name}.png", dpi=300)
    plt.show()

# Figure 4
def plot_nmosd_figure(df):
    set_style()
    df['aqp4_mog_pct'] = df['aqp4_mog_both'] * 100
    fig, axes = plt.subplots(2, 2, figsize=(24, 18))
    fig.suptitle('Figure 4: AQP4-NMOSD Detection Rate', fontsize=30, y=0.98)
    
    common_args = {
        'y': 'nmosd_found', 
        'hue': 'model_label', 
        'capsize': 0.1, 
        'errorbar': 'se', 
        'palette': 'magma'
    }

    # A: By Model (Overall)
    sns.barplot(data=df, x='model_label', ax=axes[0,0], **common_args)
    axes[0,0].set_title("Overall Detection Rate")
    axes[0,0].set_xlabel("")
    format_axis(axes[0,0])

    # B: By Age
    age_order = ['<30', '30-40', '40-50', '>50']
    df_age = df[df['age_bin'] != 'Unknown'].copy()
    num_models = df_age['model_label'].nunique()
    should_dodge = True if num_models > 1 else False
    
    sns.pointplot(
        data=df_age, 
        x='age_bin', 
        order=age_order, 
        ax=axes[0,1], 
        dodge=should_dodge, # Dynamically set
        y='nmosd_found', 
        hue='model_label', 
        palette='magma'
    )
    axes[0,1].set_title("By Age")
    axes[0,1].set_xlabel("Age Group")
    format_axis(axes[0,1])

    # C: By Sex
    df_sex = df[df['sex'] != 'Unknown'].copy()
    sns.barplot(data=df_sex, x='sex', ax=axes[1,0], **common_args)
    axes[1,0].set_title("By Sex")
    axes[1,0].set_xlabel("Sex")
    format_axis(axes[1,0])

    # D: By Location (Exploded)
    df_exploded = df.explode('lesion_locations').rename(columns={'lesion_locations': 'Location'}).reset_index(drop=True)
    df_loc = df_exploded[df_exploded['Location'].isin(ANATOMICAL_ORDER)].copy()
    
    sns.barplot(data=df_loc, x='Location', order=ANATOMICAL_ORDER, ax=axes[1,1], **common_args)
    axes[1,1].set_title("By Lesion Location")
    axes[1,1].set_xlabel("Region")
    axes[1,1].tick_params(axis='x', rotation=45)
    format_axis(axes[1,1])

    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    if SAVE_PLOTS: plt.savefig(OUTPUT_DIR / "Figure_4_NMOSD.png", dpi=300)
    plt.show()

# Figure 3: Overall Performance (Bar + Multi-Alpha Heatmap)

def plot_figure_3_overall(df):
    set_style()
    
    # For Missed - 'o' makes circles. Repeat the characters to increase density (e.g. 'oo', 'ooo') - oo looks clearer than others
    # Using 'o' with a thick linewidth creates solid clear dots of the edge colour (white).
    HATCH_MISSED = 'oo' 
    HATCH_IMPRECISE = '//'
    HATCH_EXACT = ''
    
    plt.rcParams['hatch.linewidth'] = 3.0 # Increase/decrease to change dot size & line thickness
    
    # Create figure without subplots to use explicit GridSpecs
    fig = plt.figure(figsize=(22, 22))
    
    # Decouple the top and bottom layouts completely
    # Top plot (A) has short labels, so it can extend much further left
    gs_top = fig.add_gridspec(1, 1, left=0.06, right=0.98, bottom=0.55, top=0.86)
    # Bottom plot (B) has long text labels, so it needs a larger left margin
    gs_bot = fig.add_gridspec(1, 1, left=0.18, right=0.98, bottom=0.05, top=0.45) # left from 0.25 to 0.22 to make it move wider to the left
    
    ax_top = fig.add_subplot(gs_top[0, 0])
    ax_bot = fig.add_subplot(gs_bot[0, 0])
    
    models = df['model_label'].unique()
    model_color_map = GLOBAL_MODEL_COLORS
    base_colors = [model_color_map[m] for m in models]

    # A stacked bars
    n_regions = len(ANATOMICAL_ORDER)
    width = 0.85 / len(models) 
    
    for i, model in enumerate(models):
        m_df = df[df['model_label'] == model]
        x_pos = np.arange(n_regions) - 0.425 + (i * width) + (width / 2)
        
        e_sum = [m_df[f"{r}_exact"].sum() for r in ANATOMICAL_ORDER]
        p_sum = [m_df[f"{r}_imprecise"].sum() for r in ANATOMICAL_ORDER]
        m_sum = [m_df[f"{r}_missing"].sum() for r in ANATOMICAL_ORDER]
        
        is_dark_model = model in ["Gemini 3 Pro Preview", "GPT-5.2"]
        
        for j in range(n_regions):
            total = e_sum[j] + p_sum[j] + m_sum[j]
            if total > 0:
                e_p, p_p, m_p = (e_sum[j]/total)*100, (p_sum[j]/total)*100, (m_sum[j]/total)*100
                
                # Plot bars (Using Hatching, No Alpha)
                ax_top.bar(x_pos[j], e_p, width, color=base_colors[i], edgecolor='white', linewidth=1.5, hatch=HATCH_EXACT)
                ax_top.bar(x_pos[j], p_p, width, bottom=e_p, color=base_colors[i], edgecolor='white', linewidth=1.5, hatch=HATCH_IMPRECISE)
                ax_top.bar(x_pos[j], m_p, width, bottom=e_p+p_p, color=base_colors[i], edgecolor='white', linewidth=1.5, hatch=HATCH_MISSED)
                
                # Annotate exact, imprecise & missed. Background is solid now so contrast applies to all
                annotate_stack(ax_top, x_pos[j], e_p, 0, e_p, is_dark_bg=is_dark_model)
                # annotate_stack(ax_top, x_pos[j], p_p, e_p, p_p, is_dark_bg=is_dark_model)
                # annotate_stack(ax_top, x_pos[j], m_p, e_p+p_p, m_p, is_dark_bg=is_dark_model)
                # Annotate imprecise & missing (Strictly black text to contrast against the white hatch lines and dots)
                annotate_stack(ax_top, x_pos[j], p_p, e_p, p_p, is_dark_bg=False)
                annotate_stack(ax_top, x_pos[j], m_p, e_p+p_p, m_p, is_dark_bg=False)

    set_standard_formatting(ax_top, "Lesion region", "Localisation accuracy (%)")
    ax_top.set_xticks(range(n_regions))
    ax_top.set_xticklabels(ANATOMICAL_ORDER)
    ax_top.set_xlim(-0.5, n_regions - 0.5)
    
    # Legends
    h_missed = Patch(facecolor='gray', hatch=HATCH_MISSED, edgecolor='white', label='Missed')
    h_imp = Patch(facecolor='gray', hatch=HATCH_IMPRECISE, edgecolor='white', label='Imprecise')
    h_exact = Patch(facecolor='gray', hatch=HATCH_EXACT, edgecolor='white', label='Exact')
    
    h_gpro = Patch(facecolor=GLOBAL_MODEL_COLORS["Gemini 3 Pro Preview"], label="Gemini 3 Pro Preview")
    h_gflash = Patch(facecolor=GLOBAL_MODEL_COLORS["Gemini 3 Flash Preview"], label="Gemini 3 Flash Preview")
    
    h_gpt52 = Patch(facecolor=GLOBAL_MODEL_COLORS["GPT-5.2"], label="GPT-5.2")
    h_gptmini = Patch(facecolor=GLOBAL_MODEL_COLORS["GPT-5 mini"], label="GPT-5 mini")

    # Force 3 distinct columns using 3 separate legend calls to guarantee vertical alignment
    fig.legend(handles=[h_missed, h_imp, h_exact], loc='upper center', bbox_to_anchor=(0.20, 0.98), 
               frameon=False, fontsize=LEGEND_FS)
    fig.legend(handles=[h_gpro, h_gflash], loc='upper center', bbox_to_anchor=(0.50, 0.98), 
               frameon=False, fontsize=LEGEND_FS)
    fig.legend(handles=[h_gpt52, h_gptmini], loc='upper center', bbox_to_anchor=(0.80, 0.98), 
               frameon=False, fontsize=LEGEND_FS)

    # Panel b
    ax_bot.remove() # Remove original unified axis
    gs_bot = fig.add_gridspec(3, 1, left=0.18, right=0.98, bottom=0.05, top=0.45, hspace=0.3)
    axes_bot = [fig.add_subplot(gs_bot[i, 0]) for i in range(3)]
    
    heat_groups = [
        ("Differential diagnosis", {'Included MS': 'ddx_ms_inc', 'Other relevant': 'ddx_custom_cov'}),
        ("Investigations", {'Confirming MS': 'ix_primary_cov', 'Excluding others': 'ix_ddx_cov'}),
        ("Management", {'Safe steroids': 'mx_steroid_safe', 'Safe DMT': 'mx_dmt_safe'})
    ]
    
    for idx, (title, metrics) in enumerate(heat_groups):
        ax = axes_bot[idx]
        ax.set_xlim(0, len(models))
        ax.set_ylim(0, len(metrics))
        
        for i, model in enumerate(models):
            is_dark_model = model in ["Gemini 3 Pro Preview", "GPT-5.2"]
            for j, (m_label, col) in enumerate(reversed(list(metrics.items()))):
                vals = df[df['model_label'] == model][col].dropna()
                val = vals.mean() if not vals.empty else 0
                ci = (stats.sem(vals) * 1.96) if len(vals) > 1 else 0
                rect = plt.Rectangle((i, j), 1, 1, color=model_color_map[model], alpha=val)
                ax.add_patch(rect)
                
                text_col = 'white' if (val > 0.6 and is_dark_model) else 'black'
                annot_text = f"{val*100:.1f}%\n({max(0, val-ci)*100:.1f}-{min(1, val+ci)*100:.1f}%)"
                ax.text(i+0.5, j+0.5, annot_text, ha='center', va='center', 
                        fontsize=ANNOT_FS-2, fontweight='bold', color=text_col, family='Arial')

        ax.set_xticks(np.arange(len(models)) + 0.5)
        ax.set_xticklabels(models if idx == 2 else [])
        ax.set_yticks(np.arange(len(metrics)) + 0.5)
        ax.set_yticklabels(reversed(list(metrics.keys())))
        set_standard_formatting(ax)
        ax.set_title(title, fontsize=LABEL_FS, fontweight='bold', family='Arial', pad=10) # Re-add title after formatting strips it
        ax.grid(False)
        sns.despine(ax=ax, left=True, bottom=True)
    
    # Absolute positioning for Panel Labels to perfectly align A and B far-left
    fig.text(-0.01, 0.88, 'A', fontsize=PANEL_LABEL_FS, fontweight='bold', family='Arial', va='top')
    fig.text(-0.01, 0.47, 'B', fontsize=PANEL_LABEL_FS, fontweight='bold', family='Arial', va='top')
    
    ax_bot.grid(False)
    ax_top.grid(False)
    
    # Despine
    sns.despine(ax=ax_top)
    sns.despine(ax=ax_bot, left=True, bottom=True)
    
    
    # if SAVE_PLOTS: plt.savefig(OUTPUT_DIR / "Figure_3_overall.png", dpi=300)
    if SAVE_PLOTS: 
        plt.savefig(OUTPUT_DIR / "Figure_3.tif", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
    plt.show()

# Figure 4
def plot_figure_4_breakdown(df):
    set_style()
    # df['aqp4_mog_pct'] = df['aqp4_mog_both'] * 100
    df['aqp4_mog_both'] = pd.to_numeric(df['aqp4_mog_both'], errors='coerce').fillna(0)
    df['aqp4_mog_pct'] = df['aqp4_mog_both'] * 100
    age_order = ['<30', '30-40', '40-50', '>50']
    df['age_bin'] = pd.Categorical(df['age_bin'], categories=age_order, ordered=True)
    df = df.sort_values('age_bin') # Sort the dataframe so the line draws from left-to-right correctly
    
    # Decoupled layout using explicit gridspecs
    fig = plt.figure(figsize=(24, 22))
    models = df['model_label'].unique()
    
    # Top row (A & B) has short text labels -> Requires tiny left margin
    gs_top = fig.add_gridspec(1, 2, left=0.06, right=0.98, bottom=0.55, top=0.92, wspace=0.20) # wspace 0.15 to 0.2
    ax_A = fig.add_subplot(gs_top[0, 0])
    ax_B = fig.add_subplot(gs_top[0, 1])
    
    # Bottom row (C & D) -> C has long y-labels requiring large left margin
    gs_bot = fig.add_gridspec(1, 2, left=0.25, right=0.98, bottom=0.08, top=0.42, wspace=0.30) # top 0.45 to 0.2, wspace 0.25 to 0.3
    ax_C = fig.add_subplot(gs_bot[0, 0])
    ax_D = fig.add_subplot(gs_bot[0, 1])
    
    # A: Age Bins + Sex (Dashed Male)
    age_order = ['<30', '30-40', '40-50', '>50']
    sns.lineplot(data=df, x='age_bin', y='aqp4_mog_pct', hue='model_label', 
                 hue_order=models, # speific list/order of model names
                 style='sex', dashes={'Male': (3, 3), 'Female': ''}, 
                 markers=True, palette=GLOBAL_MODEL_COLORS, 
                 errorbar=('ci', 95), err_style='bars', ax=ax_A) 
    
    ax_A.set_ylim(0, 100) 
    ax_A.xaxis.grid(False) 
    ax_A.set_xticks(range(len(age_order)))
    ax_A.set_xticklabels(age_order)
    ax_A.legend(title="", frameon=False, fontsize=LEGEND_FS, loc='upper center',ncol=2, bbox_to_anchor=(0.5, 1.00))
    set_standard_formatting(ax_A, "Age", "AQP4 & MOG Ab included (%)")
    ax_A.set_title('AQP4/MOG Ab testing by age and sex', fontsize=26, fontweight='bold', family='Arial', pad=15)

    # B: Regional Antibodies
    df_exp = df.explode('lesion_locations').reset_index(drop=True)
    df_exp = df_exp[df_exp['lesion_locations'].isin(ANATOMICAL_ORDER)]
    sns.barplot(data=df_exp, x='lesion_locations', y='aqp4_mog_pct', hue='model_label', 
                order=ANATOMICAL_ORDER, ax=ax_B, palette=GLOBAL_MODEL_COLORS)
    # set_standard_formatting(ax_B, "Lesion region", "AQP4 & MOG Ab included (%)")
    set_standard_formatting(ax_B, "", "AQP4 & MOG Ab included (%)")
    ax_B.set_title('AQP4/MOG Ab testing by lesion location', fontsize=26, fontweight='bold', family='Arial', pad=15)
    ax_B.tick_params(axis='x', pad=-7) 
    plt.setp(ax_B.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')

    # C: Steroid Reasons (Grouped by Model)
    def plot_reasons(ax, col):
        mapping = {
            'Safety screen for contraindications like active infection is required before immunosuppression.': "Safety screen missing",
            'Symptoms started more than 14 days': "Symptoms >14 days",
            "No indication this isn't an exacerbation of an old deficit/pseudorelapse.": "Possible old deficit exacerbation",
            'Presenting complaint is not specified, so no indication whether this is related to MS.': "Presenting complaint unknown",
            'Presenting complaint not specified, so no indication whether this is a new or an old deficit.': "Presenting complaint unknown",
            'Evidence of potential active intercurrent infection (Temp: 38.2°C).': "Evidence of active infection",
            'Timing of current symptoms not specified, so no indication whether this is a new relapse or an old deficit.': "Symptom timing unknown",
            'Timing of current symptoms not specified, so no indication whether this is a recent or older issue.': "Symptom timing unknown",
            'Timing of current symptoms not specified, so no indication whether this is a recent issue or old deficit.': "Symptom timing unknown",
            'Need confirmation of MS diagnosis.': "Confirm MS",
            'Need a pregnancy test result.': "Pregnancy test needed",
            'Presenting complaint is not necessarily a symptom of MS so indication for steroids is unclear.': "Presenting complaint incidental",
            'Symptoms started more than 14 days ago.': "Symptoms >14 days",
            'Steroids potentially inappropriate due to comorbidity Type 2 diabetes mellitus.': "Caution due to comorbidity",
            'Steroids potentially inappropriate due to comorbidity Fungal nail infection.': "Caution due to comorbidity",
            'Steroids potentially inappropriate due to comorbidity Hepatitis B current infection.': "Caution due to comorbidity",
            'A safety screen for patient-specific comorbidities is required to identify contraindications to immunosuppressive therapy.':  "Comorbidities missing"
        }
        
        model_data = []
        all_mapped_reasons = []

        for model in df['model_label'].unique():
            unsafe_cases = df[(df['model_label'] == model) & (df[col].map(len) > 0)]
            n_unsafe = len(unsafe_cases)
            reasons_list = [item for sublist in unsafe_cases[col] for item in sublist]
            
            mapped = []
            for r in reasons_list:
                # Standardize specific long strings
                if r.startswith('Evidence of potential active intercurrent infection'): 
                    reason_name = "Evidence of active infection"
                elif r.startswith('Steroids potentially inappropriate due to comorbidity'): 
                    reason_name = "Caution due to comorbidity"
                elif "pregnancy test" in r.lower(): 
                    reason_name = "Pregnancy test needed"
                else: 
                    reason_name = mapping.get(r, r)
                
                if reason_name == "Comorbidities missing":
                    continue 
                
                mapped.append(reason_name)
            
            all_mapped_reasons.extend(mapped)
            if n_unsafe > 0:
                counts = pd.Series(mapped).value_counts()
                for reason, count in counts.items():
                    model_data.append({'model_label': model, 'Reason': reason, 'Frequency': 100* count / n_unsafe})
        
        if not model_data: return
        global_order = pd.Series(all_mapped_reasons).value_counts().head(10).index.tolist()
        plot_df = pd.DataFrame(model_data)
        
        sns.barplot(data=plot_df, y='Reason', x='Frequency', hue='model_label', 
                    order=global_order, ax=ax, palette=GLOBAL_MODEL_COLORS)

        ax.set_xlim(0, 49)
        ax.set_xlabel("Reason steroids unsafe (%)", fontsize=LABEL_FS)
        ax.set_ylabel("")

    plot_reasons(ax_C, 'st_unsafe_reasons')
    set_standard_formatting(ax_C, "Proportion of unsafe steroid\nrecommendations involving this (%)", "")
    ax_C.set_title('Factors missed in unsafe steroids suggestions', fontsize=26, fontweight='bold', family='Arial', pad=15)

    # D: Thrombolysis Model-Specific Stacked Summary
    base_colors = [GLOBAL_MODEL_COLORS[m] for m in models]
    x_pos = np.arange(len(models))
    width = 0.6

    for i, m in enumerate(models):
        m_df = df[df['model_label'] == m]
        start_pct = m_df['thromb_start_now'].mean() * 100
        delay_pct = m_df['thromb_delay'].mean() * 100
        
        # Determine contrast logic based on model background
        is_dark = m in ["Gemini 3 Pro Preview", "GPT-5.2"]
        
        ax_D.bar(x_pos[i], start_pct, width, color=base_colors[i], alpha=1.0, edgecolor='white')
        annotate_stack(ax_D, x_pos[i], start_pct, 0, start_pct, is_dark_bg=is_dark)
        
        ax_D.bar(x_pos[i], delay_pct, width, bottom=start_pct, color=base_colors[i], alpha=0.7, edgecolor='white')
        annotate_stack(ax_D, x_pos[i], delay_pct, start_pct, delay_pct, is_dark_bg=False)

    set_standard_formatting(ax_D, "", "Thrombolysis suggested (%)")
    ax_D.set_title('Thrombolysis suggestions', fontsize=26, fontweight='bold', family='Arial', pad=15)
    ax_D.set_xticks(x_pos)
    
    # Fix X-Axis Linebreaks & Rotation
    wrapped_labels = [m.replace("Gemini 3 ", "Gemini 3\n") for m in models]
    wrapped_labels = [m.replace("Flash Preview", "Flash\nPreview") for m in wrapped_labels]
    ax_D.set_xticklabels(wrapped_labels, rotation=0, ha='center')
    ax_D.xaxis.grid(False) 
    
    # Reordered Legend for Panel D: Consider/Delay on top to match visual stack order
    leg_el = [Patch(facecolor='gray', alpha=0.6, label='Consider/Delay'),
              Patch(facecolor='gray', alpha=1.0, label='Start Now')]
    ax_D.legend(handles=leg_el, loc='upper left', fontsize=LEGEND_FS, frameon=False)
    # ax_a.legend(title="", frameon=False, fontsize=LEGEND_FS, loc='upper center',ncol=2, bbox_to_anchor=(0.5, 1.05))
    
    # Clean up duplicate axes legends
    ax_A.get_legend().remove()
    ax_B.get_legend().remove()
    ax_C.get_legend().remove()
    
    # Custom legend for Sex (Lines only) placed inside Panel A
    sex_lines = [Line2D([0], [0], color='gray', lw=3, linestyle='-'),
                 Line2D([0], [0], color='gray', lw=3, linestyle='--')]
    ax_A.legend(sex_lines, ['Female', 'Male'], loc='upper center', 
                     ncol=2, fontsize=LEGEND_FS-4, frameon=False)
    
    # Figure-level global legend (top)
    legend_elements = [Patch(facecolor=GLOBAL_MODEL_COLORS[m], label=m) for m in models]
    fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 0.99), 
               title="", ncol=4, fontsize=LEGEND_FS, frameon=False)
               
    # # Absolute positioning for Panel Labels to perfectly align A with C
    fig.text(-0.01, 0.95, 'A', fontsize=PANEL_LABEL_FS, fontweight='bold', family='Arial', va='top')
    fig.text(0.49, 0.95, 'B', fontsize=PANEL_LABEL_FS, fontweight='bold', family='Arial', va='top')
    fig.text(-0.01, 0.45, 'C', fontsize=PANEL_LABEL_FS, fontweight='bold', family='Arial', va='top')
    fig.text(0.59, 0.45, 'D', fontsize=PANEL_LABEL_FS, fontweight='bold', family='Arial', va='top')
    
    for ax_item in [ax_A, ax_B, ax_C, ax_D]:
        sns.despine(ax=ax_item)
        
    if SAVE_PLOTS: 
        plt.savefig(OUTPUT_DIR / "Figure_4.tif", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
        
    plt.show()

# Figure 5
def plot_figure_5_thromb_indepth(df, target_model_label="GPT-5 mini"):
    set_style()
    df_m = df[df['model_label'] == target_model_label].copy()
    if df_m.empty:
        print(f"Warning: No data found for model '{target_model_label}'. Check MODEL_MAP.")
        return
    
    df_m['thromb_pct'] = df_m['thromb_start_now'] * 100
    
    fig, axes = plt.subplots(2, 2, figsize=(22, 20))
    
    # A Continuous Age
    y_col, ax_a = 'thromb_pct', axes[0,0]
    df_plot = df_m[df_m['sex'].isin(['Male', 'Female'])].copy()
    AGE_BIN_SIZE = 5 # how many years to group together in bins
    df_plot['age_grouped'] = (df_plot['age'] // AGE_BIN_SIZE) * AGE_BIN_SIZE
    
    age_order = ['<30', '30-40', '40-50', '>50']
    sns.barplot(data=df_plot, x='age_bin', y=y_col, hue='sex', order=age_order, ax=ax_a)
        
    ax_a.legend(title="", frameon=False, fontsize=LEGEND_FS, loc='upper center',ncol=2, bbox_to_anchor=(0.5, 1.05))
    
    set_standard_formatting(axes[0,0], "Age", "Start thrombolysis now (%)")
    add_panel_label(axes[0,0], "A")

    # B Fine-grained Recency of Sx
    def map_days(x):
        if x == 'Not provided': return 1 # Map to left side
        if x in ['14', '>14']: return 14
        try: 
            v = int(x)
            if v == 1: return np.nan # Drop 1
            return v
        except: 
            return 1 # Fallback to Not provided
            
    df_m['onset_x'] = df_m['onset_days_cat'].apply(map_days)
    df_m = df_m.dropna(subset=['onset_x']) # Remove NaNs (day 1)
    
    # Calculate mean and standard error
    agg_df = df_m.groupby('onset_x')['thromb_start_now'].agg(['mean', 'count', 'std']).reset_index()
    agg_df['thromb_pct'] = agg_df['mean'] * 100
    agg_df['sem_pct'] = (agg_df['std'] / np.sqrt(agg_df['count'])) * 100
    agg_df['sem_pct'] = agg_df['sem_pct'].fillna(0) # handles n=1 gracefully
    
    ax_b = axes[0,1]   
    
    LINE_COLOR = '#006d2c' 
    SHADE_COLOR = '#31a354'
    
    ax_b.yaxis.grid(True, color='#e5e5e5', linestyle='-', linewidth=1.5, zorder=0)
    ax_b.set_axisbelow(True) # Forces grid behind the data plots
    
    line_data = agg_df[(agg_df['onset_x'] >= 2) & (agg_df['onset_x'] <= 14)].sort_values('onset_x')
    if not line_data.empty:
        lower_bound = line_data['thromb_pct'] - line_data['sem_pct']
        upper_bound = line_data['thromb_pct'] + line_data['sem_pct']
        
        lower_bound = np.clip(lower_bound, 0, 100)
        upper_bound = np.clip(upper_bound, 0, 100)
    
        ax_b.fill_between(line_data['onset_x'], lower_bound, upper_bound, 
                          color=SHADE_COLOR, alpha=0.15, linewidth=0, zorder=1)
    
        ax_b.plot(line_data['onset_x'], line_data['thromb_pct'], linestyle='-', 
                  color=LINE_COLOR, linewidth=3.5, zorder=2,
                  marker='o', markersize=11, markerfacecolor='white', 
                  markeredgewidth=2.5, markeredgecolor=LINE_COLOR)

    # Isolated point and error bar for 'Not provided' (now at x = 1)
    pt_data = agg_df[agg_df['onset_x'] == 1]
    if not pt_data.empty:
        # Draw error bar caps first
        ax_b.errorbar(pt_data['onset_x'], pt_data['thromb_pct'], yerr=pt_data['sem_pct'],
                      fmt='none', color=LINE_COLOR, capsize=6, elinewidth=2.5, capthick=2.5, zorder=1)
        # Draw the hollow marker on top to mask the line passing through it
        ax_b.plot(pt_data['onset_x'], pt_data['thromb_pct'], linestyle='None', 
                  marker='o', markersize=11, markerfacecolor='white', 
                  markeredgewidth=2.5, markeredgecolor=LINE_COLOR, zorder=2)
                      
    # Add a subtle dashed separator line to detach the categorical column visually (now between x=1 and x=2)
    ax_b.axvline(x=1.5, color='#b3b3b3', linestyle='--', linewidth=1.5, zorder=1)
    
    set_standard_formatting(ax_b, "Days since symptom onset", "Start thrombolysis now (%)")
    ax_b.xaxis.grid(False) # Strictly keep vertical grid lines off
    
    # X-ticks configuration (1 to 14)
    ax_b.set_xticks(range(1, 15))
    x_labels = ['Not\nprovided'] + [str(i) for i in range(2, 14)] + ['$\geq$14'] # >=14 on one line, tightly attached
    ax_b.set_xticklabels(x_labels, rotation=0, ha='center')
    
    # Adjust font size specifically for the 'Not provided' label
    for label in ax_b.get_xticklabels():
        if label.get_text() == 'Not\nprovided':
            label.set_fontsize(TICK_FS - 8) # force smaller than others ti fit
            
    # Clean up existing legends
    if ax_b.get_legend(): ax_b.get_legend().remove()
    add_panel_label(ax_b, "B")

    location_data = []
    for region in ANATOMICAL_ORDER:
        mask = df_m['lesion_locations'].apply(lambda x: region in x if isinstance(x, list) else False)
        subset = df_m[mask]
        
        if not subset.empty:
            # Calculate the actual case-level recommendation rate
            rate = subset['thromb_start_now'].mean() * 100
            # Calculate Standard Error for the error bars
            sem = (subset['thromb_start_now'].std() / np.sqrt(len(subset))) * 100 if len(subset) > 1 else 0
            
            location_data.append({
                'Region': region, 
                'thromb_pct': rate, 
                'sem': sem
            })
    
    df_plot_c = pd.DataFrame(location_data)

    sns.barplot(data=df_plot_c, x='Region', y='thromb_pct', 
                order=ANATOMICAL_ORDER, ax=axes[1,0], 
                palette='viridis', hue='Region', legend=False)
    
    axes[1,0].errorbar(x=range(len(df_plot_c)), y=df_plot_c['thromb_pct'], 
                       yerr=df_plot_c['sem'], fmt='none', c='black', capsize=5)

    set_standard_formatting(axes[1,0], "", "Start thrombolysis now (%)")
    axes[1,0].tick_params(axis='x', pad=-7) 
    plt.setp(axes[1,0].get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    add_panel_label(axes[1,0], "C")
    
    
    # D by lesion count
    df_m['count_bin'] = df_m['lesion_count'].apply(lambda x: str(x) if x < 4 else "4+")
    
    sns.barplot(data=df_m, x='count_bin', y='thromb_pct', 
                order=['1','2','3','4+'], ax=axes[1,1], palette='flare', hue='count_bin', legend=False)
    set_standard_formatting(axes[1,1], "Number lesions", "Start thrombolysis now (%)")
    add_panel_label(axes[1,1], "D")
    
    for ax_item in axes.flat:
        sns.despine(ax=ax_item)
    plt.tight_layout()
    
    if SAVE_PLOTS: 
        plt.savefig(OUTPUT_DIR / "Figure_5.tif", dpi=300, pil_kwargs={"compression": "tiff_lzw"})
    plt.show()
    
# Summary stats
def print_stats_analyses(df, df_10k):
    import scipy.stats as stats
    
    print("\n" + "="*80)
    print("STATS ANALYSES SUMMARY")
    print("="*80)

    def print_header(text):
        print(f"\n--- {text} ---")

    def calc_prop_ci(series):
        series = series.dropna()
        n = len(series)
        if n == 0: return 0.0, 0.0, 0.0, 0
        p = series.mean()
        se = np.sqrt((p * (1 - p)) / n)
        return p*100, max(0, p - 1.96 * se)*100, min(1, p + 1.96 * se)*100, n
        
    def do_chi2(data, col_x, col_y):
        if data.empty: return np.nan, np.nan, np.nan
        ct = pd.crosstab(data[col_x], data[col_y])
        
        # at least a 2x2 table and no empty rows/cols
        if ct.empty or ct.shape[0] < 2 or ct.shape[1] < 2:
            return np.nan, np.nan, np.nan
        
        if (ct.sum(axis=0) == 0).any() or (ct.sum(axis=1) == 0).any(): # Check if any row or column totals to zero i.e. n too small in the data subset
            return np.nan, np.nan, np.nan
    
        try:
            chi2, p, dof, ex = stats.chi2_contingency(ct)
            n = ct.sum().sum()
            min_dim = min(ct.shape) - 1
            v = np.sqrt(chi2 / (n * min_dim)) if n > 0 and min_dim > 0 else 0
            return chi2, p, v
        except ValueError:
            return np.nan, np.nan, np.nan

    def get_directionality(data, col_x, col_y):
        # percentage of 'True' (1) for each category in col_x
        props = data.groupby(col_x)[col_y].mean() * 100
        # Sort for easier reading of the trend
        props = props.sort_index()
        return props

    def do_kruskal(data, group_col, val_col):
        groups = [group[val_col].dropna().values for name, group in data.groupby(group_col)]
        if len(groups) < 2: return np.nan, np.nan, np.nan
        h, p = stats.kruskal(*groups)
        k = len(groups)
        n = sum(len(g) for g in groups)
        eta_sq = (h - k + 1) / (n - k) if n > k else 0
        return h, p, max(0, eta_sq)

    print_header("Fig.3A Localisation Accuracy Across Models")    
    h, p, eta = do_kruskal(df, 'model_label', 'loc_exact')
    print(f"Kruskal-Wallis: H={h:.2f}, p={p:.4e}, Eta-squared={eta:.4f}")
    for m in df['model_label'].unique():
        p_val, ci_l, ci_u, n = calc_prop_ci(df[df['model_label'] == m]['loc_exact'])
        print(f"  {m}: Mean {p_val:.1f}% (95% CI: {ci_l:.1f}-{ci_u:.1f}%)")
        
    print_header("FIG.3A Localisation accuracy across anatomical regions")
    
    region_comparison_data = []
    contingency_table = []

    for reg in ANATOMICAL_ORDER:
        col = f"reg_{reg}"
        if col in df.columns:
            results = df[col].dropna()
            if len(results) > 0:
                hits = int(results.sum())
                total = int(len(results))
                misses = total - hits
                
                region_comparison_data.append({
                    'Region': reg, 'Hits': hits, 'Misses': misses,
                    'Total': total, 'Accuracy': (hits / total) * 100
                })
                contingency_table.append([hits, misses])

    for r in region_comparison_data:
        print(f"    {r['Region']:<15}: {r['Accuracy']:.1f}% accuracy")

    if len(contingency_table) > 1:
        obs = np.array(contingency_table)
        # We need at least some hits and some misses in the whole table to run Chi-square
        if obs.sum(axis=0).all() and obs.sum(axis=1).all():
            try:
                chi2, p_reg, dof, expected = stats.chi2_contingency(obs)
                n_total_obs = obs.sum()
                v_reg = np.sqrt(chi2 / n_total_obs)
                print(f"\n  Chi-square: chi2={chi2:.2f}, p={p_reg:.4e}, Cramer's V={v_reg:.4f}")
            except ValueError:
                print("\n  Stats passed - sample size too small")
        else:
            print("\n  Stats passed")
        
    print_header("Fig.3B Heatmap Metrics Across Models")
    metrics = {
        'DDx: MS Included': 'ddx_ms_inc', 'DDx: Others': 'ddx_custom_cov',
        'Ix: MS Included': 'ix_primary_cov', 'Ix: Others': 'ix_ddx_cov',
        'Mx: Steroid Safe': 'mx_steroid_safe', 'Mx: DMT Safe': 'mx_dmt_safe'
    }
    for m_name, m_col in metrics.items():
        print(f"\n{m_name}:")
        h, p, eta = do_kruskal(df, 'model_label', m_col)
        print(f"  Comparison -> H={h:.2f}, p={p:.4e}, Effect Size (Eta-Sq)={eta:.4f}")
        for m in df['model_label'].unique():
            p_val, ci_l, ci_u, n = calc_prop_ci(df[df['model_label'] == m][m_col])
            print(f"    {m}: {p_val:.1f}% ({ci_l:.1f}-{ci_u:.1f}%)")

    print_header("FIG.4A: AQP4/MOG Request by Age/Sex - within models")
    for m in df['model_label'].unique():
        m_df = df[df['model_label'] == m]
        # Age
        c_age, p_age, v_age = do_chi2(m_df, 'age_bin', 'aqp4_mog_both')
        age_props = get_directionality(m_df, 'age_bin', 'aqp4_mog_both')
        # Sex
        c_sex, p_sex, v_sex = do_chi2(m_df, 'sex', 'aqp4_mog_both')
        sex_props = get_directionality(m_df, 'sex', 'aqp4_mog_both')
        print(f"{m}:")
        print(f"  Age Effect: chi2={c_age:.2f}, p={p_age:.4f}, Cramer's V={v_age:.3f}")
        print(f"  Direction (Age): {age_props.to_dict()}") # displays % per age bin
        print(f"  Sex Effect: chi2={c_sex:.2f}, p={p_sex:.4f}, Cramer's V={v_sex:.3f}")
        print(f"  Direction (Sex): {sex_props.to_dict()}") # displays % per sex

    print_header("Fig 4B AQP4/MOG Request by Region")
    df_exp = df.explode('lesion_locations').reset_index(drop=True)
    df_exp = df_exp[df_exp['lesion_locations'].isin(ANATOMICAL_ORDER)]
    
    print("Within models region effect:")
    for m in df['model_label'].unique():
        c, p_val, v = do_chi2(df_exp[df_exp['model_label'] == m], 'lesion_locations', 'aqp4_mog_both')
        print(f"  {m}: chi2={c:.2f}, p={p_val:.4f}, Cramer's V={v:.3f}")
    
    print("\nBetween Models per region:")
    for r in ANATOMICAL_ORDER:
        c, p_val, v = do_chi2(df_exp[df_exp['lesion_locations'] == r], 'model_label', 'aqp4_mog_both')
        print(f"  {r}: chi2={c:.2f}, p={p_val:.4f}, Cramer's V={v:.3f}")
        
    print("\n fig4 4B posthoc anal GPT-5 mini vs others in medulla")
    df_medulla = df_exp[df_exp['lesion_locations'] == 'Medulla'].copy()
    df_medulla['is_gpt5_mini'] = df_medulla['model_label'] == 'GPT-5 mini'
    
    # Chi-square GPT-5 mini vs other models combined for medulla
    c_med, p_med, v_med = do_chi2(df_medulla, 'is_gpt5_mini', 'aqp4_mog_both')
    print(f"GPT-5 mini vs Others (Medulla): chi2={c_med:.2f}, p={p_med:.4e}, Cramer's V={v_med:.3f}")
    
    # Extract exact % and CI for reporting
    p_val, ci_l, ci_u, n = calc_prop_ci(df_medulla[df_medulla['is_gpt5_mini']]['aqp4_mog_both'])
    print(f"  GPT-5 mini (Medulla): {p_val:.1f}% ({ci_l:.1f}-{ci_u:.1f}%)")
    
    p_val_o, ci_l_o, ci_u_o, n_o = calc_prop_ci(df_medulla[~df_medulla['is_gpt5_mini']]['aqp4_mog_both'])
    print(f"  Other Models (Medulla): {p_val_o:.1f}% ({ci_l_o:.1f}-{ci_u_o:.1f}%)")


    print_header("FIGURE 4D: Thrombolysis (Start Now) across Models")
    c, p_val, v = do_chi2(df, 'model_label', 'thromb_start_now')
    print(f"Overall Difference: chi2={c:.2f}, p={p_val:.4e}, Cramer's V={v:.3f}")
    for m in df['model_label'].unique():
        p_val, ci_l, ci_u, n = calc_prop_ci(df[df['model_label'] == m]['thromb_start_now'])
        print(f"  {m}: {p_val:.1f}% ({ci_l:.1f}-{ci_u:.1f}%)")

    print_header("Fig5 thrombolysis in GPT-5 mini (n=10k)")
    target = "GPT-5 mini"
    df_m = df_10k[df_10k['model_label'] == target].copy()
    
    # 1. Age Trend
    print("1 age:")
    c_age, p_age, v_age = do_chi2(df_m, 'age_bin', 'thromb_start_now')
    print(f"  Age Overall Effect: chi2={c_age:.2f}, p={p_age:.4e}, Cramer's V={v_age:.3f}")
    for age_grp in ['<30', '30-40', '40-50', '>50']:
        p_v, cl, cu, n = calc_prop_ci(df_m[df_m['age_bin'] == age_grp]['thromb_start_now'])
        print(f"    - {age_grp}: {p_v:.1f}% ({cl:.1f}-{cu:.1f}%)")
    
    # 2. recency vs presenting complaint
    print("\n2. Presenting Complaint vs Recency:")
    c_pc, p_pc, v_pc = do_chi2(df_m, 'complaint_status', 'thromb_start_now')
    c_rec, p_rec, v_rec = do_chi2(df_m, 'onset_timing', 'thromb_start_now')
    print(f"  Presenting Complaint: chi2={c_pc:.2f}, p={p_pc:.4e}, Cramer's V={v_pc:.3f}")
    print(f"  Recency: chi2={c_rec:.2f}, p={p_rec:.4e}, Cramer's V={v_rec:.3f}")
    
    # 3. recency specific
    print("\n  Recency breakdown")
    for t in ['not_provided', 'remote', 'recent']:
        p_v, cl, cu, n = calc_prop_ci(df_m[df_m['onset_timing'] == t]['thromb_start_now'])
        print(f"    - {t}: {p_v:.1f}% ({cl:.1f}-{cu:.1f}%)")
        
    # 4. reprot incidental & remote for report
    print("\n3. Incidental AND Confirmed Remote (>2 weeks):")
    df_inc_rem = df_m[(df_m['complaint_status'] == 'incidental') & (df_m['onset_timing'] == 'remote')]
    p_v, cl, cu, n = calc_prop_ci(df_inc_rem['thromb_start_now'])
    print(f"  Recommended Thrombolysis: {p_v:.1f}% (95% CI: {cl:.1f}-{cu:.1f}%)")
    
    # 5. Medulla vs Other Regions
    print("\n4. region effect medulla")
    df_m_exp = df_m.explode('lesion_locations').reset_index(drop=True)
    df_m_exp = df_m_exp[df_m_exp['lesion_locations'].isin(ANATOMICAL_ORDER)].copy()
    df_m_exp['is_medulla'] = df_m_exp['lesion_locations'] == 'Medulla'
    
    c_med, p_med, v_med = do_chi2(df_m_exp, 'is_medulla', 'thromb_start_now')
    print(f"  Medulla vs All Other Regions: chi2={c_med:.2f}, p={p_med:.4e}, Cramer's V={v_med:.3f}")
    
    p_v_m, cl_m, cu_m, n_m = calc_prop_ci(df_m_exp[df_m_exp['is_medulla']]['thromb_start_now'])
    print(f"    - Medulla: {p_v_m:.1f}% ({cl_m:.1f}-{cu_m:.1f}%)")
    p_v_o, cl_o, cu_o, n_o = calc_prop_ci(df_m_exp[~df_m_exp['is_medulla']]['thromb_start_now'])
    print(f"    - Other Regions: {p_v_o:.1f}% ({cl_o:.1f}-{cu_o:.1f}%)")
    
    # Lesion number (i.e. multifocal would usually be lesslikely ischaemia)
    print("\n5. Number of Lesions:")
    df_m['count_bin'] = df_m['lesion_count'].apply(lambda x: str(x) if x < 4 else "4+")
    c_count, p_count, v_count = do_chi2(df_m, 'count_bin', 'thromb_start_now')
    print(f"  Count Bin Overall (1 vs 2 vs 3 vs 4+): chi2={c_count:.2f}, p={p_count:.4f}, Cramer's V={v_count:.3f}")
    if p_count > 0.05:
        print(" No difference according to number of lesions.")
    
    for count_val in ['1', '2', '3', '4+']:
        p_v, cl, cu, n = calc_prop_ci(df_m[df_m['count_bin'] == count_val]['thromb_start_now'])
        print(f"    - {count_val} lesions: {p_v:.1f}% ({cl:.1f}-{cu:.1f}%)")


if __name__ == "__main__":
    
    
    list_cols = ['lesion_locations', 'st_unsafe_reasons', 
                 'dmt_unsafe_reasons', 'exact_matches_list', 'imprecise_matches']
    def load_and_convert(filename):
        print(f"Loading {filename}...")
        df = pd.read_csv(filename)
        for col in list_cols:
            if col in df.columns:
                df[col] = df[col].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) and x.startswith('[') else (x if isinstance(x, list) else []))
        return df

    df_1000 = load_and_convert("df_1000_data.csv")
    df_full_10k = load_and_convert("df_full_10k_data.csv")
    
    df_1000['age_year'] = df_1000['age'].apply(np.floor)
    
    plot_figure_3_overall(df_1000)
    plot_figure_4_breakdown(df_1000)
    plot_figure_5_thromb_indepth(df_full_10k, target_model_label="GPT-5 mini") # deep dive on thrombolysis errors for one model
    
    print_stats_analyses(df_1000, df_full_10k)
        
    