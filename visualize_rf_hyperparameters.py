"""
Visual Diagrams for Random Forest Hyperparameters
Creates clear visual explanations for the confusing concepts
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

# Figure 1: min_samples_split vs min_samples_leaf
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# Left: min_samples_split = 2 (ALLOWED to split)
ax1.text(0.5, 0.95, 'min_samples_split = 2', ha='center', va='top', 
         fontsize=16, fontweight='bold', transform=ax1.transAxes)

# Root node
rect1 = FancyBboxPatch((0.35, 0.75), 0.3, 0.1, boxstyle="round,pad=0.01", 
                        edgecolor='green', facecolor='lightgreen', linewidth=3)
ax1.add_patch(rect1)
ax1.text(0.5, 0.8, 'Node: 10 samples\nAvg rent = EUR 650\nCan split? 10 >= 2\nYES!', 
         ha='center', va='center', fontsize=11, fontweight='bold')

# Split arrow
ax1.annotate('', xy=(0.3, 0.65), xytext=(0.45, 0.75), 
             arrowprops=dict(arrowstyle='->', lw=3, color='green'))
ax1.annotate('', xy=(0.7, 0.65), xytext=(0.55, 0.75),
             arrowprops=dict(arrowstyle='->', lw=3, color='green'))

ax1.text(0.5, 0.7, 'size > 60m²?', ha='center', fontsize=10, style='italic')

# Left child
rect2 = FancyBboxPatch((0.05, 0.5), 0.4, 0.1, boxstyle="round,pad=0.01",
                        edgecolor='blue', facecolor='lightblue', linewidth=2)
ax1.add_patch(rect2)
ax1.text(0.25, 0.55, 'Left: 3 samples\nAvg = EUR 800', ha='center', va='center', fontsize=10)

# Right child
rect3 = FancyBboxPatch((0.55, 0.5), 0.4, 0.1, boxstyle="round,pad=0.01",
                        edgecolor='blue', facecolor='lightblue', linewidth=2)
ax1.add_patch(rect3)
ax1.text(0.75, 0.55, 'Right: 7 samples\nAvg = EUR 550', ha='center', va='center', fontsize=10)

ax1.text(0.5, 0.35, 'SPLIT SUCCESSFUL!\nTree continues growing', 
         ha='center', fontsize=12, color='green', fontweight='bold',
         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))

ax1.set_xlim(0, 1)
ax1.set_ylim(0, 1)
ax1.axis('off')

# Right: min_samples_split = 5 (NOT ALLOWED to split)
ax2.text(0.5, 0.95, 'min_samples_split = 5', ha='center', va='top',
         fontsize=16, fontweight='bold', transform=ax2.transAxes)

# Root node (same)
rect4 = FancyBboxPatch((0.35, 0.75), 0.3, 0.1, boxstyle="round,pad=0.01",
                        edgecolor='red', facecolor='lightcoral', linewidth=3)
ax2.add_patch(rect4)
ax2.text(0.5, 0.8, 'Node: 3 samples\nAvg rent = EUR 750\nCan split? 3 >= 5\nNO!',
         ha='center', va='center', fontsize=11, fontweight='bold')

# X mark
ax2.plot([0.4, 0.6], [0.75, 0.65], 'r-', linewidth=4)
ax2.plot([0.4, 0.6], [0.65, 0.75], 'r-', linewidth=4)

ax2.text(0.5, 0.55, 'CANNOT SPLIT!\nBecomes LEAF node\nPrediction = EUR 750',
         ha='center', fontsize=12, color='red', fontweight='bold',
         bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))

ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)
ax2.axis('off')

plt.suptitle('Understanding min_samples_split', fontsize=18, fontweight='bold', y=0.98)
plt.tight_layout()
plt.savefig('min_samples_split_explained.png', dpi=300, bbox_inches='tight')
print("[OK] Saved: min_samples_split_explained.png")
plt.close()

# Figure 2: min_samples_leaf
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# Left: min_samples_leaf = 1 (ALLOWED)
ax1.text(0.5, 0.95, 'min_samples_leaf = 1', ha='center', va='top',
         fontsize=16, fontweight='bold', transform=ax1.transAxes)

# Tree structure
ax1.text(0.5, 0.85, 'After many splits...', ha='center', fontsize=11, style='italic')

# Leaf nodes
y_positions = [0.65, 0.55, 0.45, 0.35, 0.25]
sample_counts = [300, 50, 1000, 1, 25]
predictions = [900, 600, 550, 1250, 700]

for i, (y, count, pred) in enumerate(zip(y_positions, sample_counts, predictions)):
    color = 'lightgreen' if count >= 1 else 'lightcoral'
    border = 'green' if count >= 1 else 'red'
    
    rect = FancyBboxPatch((0.1, y-0.04), 0.8, 0.08, boxstyle="round,pad=0.005",
                           edgecolor=border, facecolor=color, linewidth=2)
    ax1.add_patch(rect)
    ax1.text(0.5, y, f'Leaf {i+1}: {count} samples -> Predict EUR {pred}',
             ha='center', va='center', fontsize=10, fontweight='bold')

ax1.text(0.5, 0.12, 'ALL LEAVES ALLOWED!\nEven leaf with 1 sample',
         ha='center', fontsize=12, color='green', fontweight='bold',
         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))

ax1.set_xlim(0, 1)
ax1.set_ylim(0, 1)
ax1.axis('off')

# Right: min_samples_leaf = 2 (Some REJECTED)
ax2.text(0.5, 0.95, 'min_samples_leaf = 2', ha='center', va='top',
         fontsize=16, fontweight='bold', transform=ax2.transAxes)

ax2.text(0.5, 0.85, 'After many splits...', ha='center', fontsize=11, style='italic')

for i, (y, count, pred) in enumerate(zip(y_positions, sample_counts, predictions)):
    if count >= 2:
        color = 'lightgreen'
        border = 'green'
        text = f'Leaf {i+1}: {count} samples -> Predict EUR {pred}'
    else:
        color = 'lightcoral'
        border = 'red'
        text = f'Leaf {i+1}: {count} sample -> REJECTED!'
    
    rect = FancyBboxPatch((0.1, y-0.04), 0.8, 0.08, boxstyle="round,pad=0.005",
                           edgecolor=border, facecolor=color, linewidth=2)
    ax2.add_patch(rect)
    ax2.text(0.5, y, text, ha='center', va='center', fontsize=10, fontweight='bold')

ax2.text(0.5, 0.12, 'Leaf with 1 sample REJECTED!\nCannot be created',
         ha='center', fontsize=12, color='red', fontweight='bold',
         bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))

ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)
ax2.axis('off')

plt.suptitle('Understanding min_samples_leaf (NOT "total leaves"!)', fontsize=18, fontweight='bold', y=0.98)
plt.tight_layout()
plt.savefig('min_samples_leaf_explained.png', dpi=300, bbox_inches='tight')
print("[OK] Saved: min_samples_leaf_explained.png")
plt.close()

# Figure 3: max_features
fig, ax = plt.subplots(1, 1, figsize=(14, 10))

ax.text(0.5, 0.95, "max_features: Why Limit Features at Each Split?",
        ha='center', fontsize=18, fontweight='bold', transform=ax.transAxes)

# All features case
ax.text(0.5, 0.85, "Scenario 1: max_features = 'all' (BAD)",
        ha='center', fontsize=14, fontweight='bold', color='red', transform=ax.transAxes)

features_text = "All 34 features: [size, rooms, balcony, year, location, ...]"
ax.text(0.5, 0.78, features_text, ha='center', fontsize=10, transform=ax.transAxes,
        bbox=dict(boxstyle='round', facecolor='lightyellow'))

# Tree 1
ax.text(0.15, 0.68, "Tree 1 first split:", fontsize=11, fontweight='bold', transform=ax.transAxes)
ax.text(0.15, 0.64, "Best feature: size\n(correlation = 0.71)", 
        fontsize=10, transform=ax.transAxes,
        bbox=dict(boxstyle='round', facecolor='lightblue'))

# Tree 2
ax.text(0.45, 0.68, "Tree 2 first split:", fontsize=11, fontweight='bold', transform=ax.transAxes)
ax.text(0.45, 0.64, "Best feature: size\n(correlation = 0.71)",
        fontsize=10, transform=ax.transAxes,
        bbox=dict(boxstyle='round', facecolor='lightblue'))

# Tree 500
ax.text(0.75, 0.68, "Tree 500 first split:", fontsize=11, fontweight='bold', transform=ax.transAxes)
ax.text(0.75, 0.64, "Best feature: size\n(correlation = 0.71)",
        fontsize=10, transform=ax.transAxes,
        bbox=dict(boxstyle='round', facecolor='lightblue'))

ax.text(0.5, 0.55, "Result: All trees are TOO SIMILAR (highly correlated)\nAveraging doesn't help much!",
        ha='center', fontsize=11, color='red', fontweight='bold', transform=ax.transAxes,
        bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))

# Limited features case
ax.text(0.5, 0.45, "Scenario 2: max_features = 0.3 (GOOD)",
        ha='center', fontsize=14, fontweight='bold', color='green', transform=ax.transAxes)

ax.text(0.5, 0.38, "Randomly select 10 features at EACH split", ha='center', fontsize=10,
        transform=ax.transAxes, bbox=dict(boxstyle='round', facecolor='lightyellow'))

# Tree 1
ax.text(0.15, 0.28, "Tree 1 first split:", fontsize=11, fontweight='bold', transform=ax.transAxes)
ax.text(0.15, 0.22, "Random 10: [size, rooms,\nbalcony, city, ...]\nBest: size",
        fontsize=9, transform=ax.transAxes,
        bbox=dict(boxstyle='round', facecolor='lightgreen'))

# Tree 2
ax.text(0.45, 0.28, "Tree 2 first split:", fontsize=11, fontweight='bold', transform=ax.transAxes)
ax.text(0.45, 0.22, "Random 10: [rooms, year,\nfloor, heating, ...]\nBest: rooms",
        fontsize=9, transform=ax.transAxes,
        bbox=dict(boxstyle='round', facecolor='lightgreen'))

# Tree 500
ax.text(0.75, 0.28, "Tree 500 first split:", fontsize=11, fontweight='bold', transform=ax.transAxes)
ax.text(0.75, 0.22, "Random 10: [balcony,\nlocation, size, ...]\nBest: balcony",
        fontsize=9, transform=ax.transAxes,
        bbox=dict(boxstyle='round', facecolor='lightgreen'))

ax.text(0.5, 0.12, "Result: Trees are DIVERSE (use different features)\nAveraging reduces variance and improves predictions!",
        ha='center', fontsize=11, color='green', fontweight='bold', transform=ax.transAxes,
        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

ax.text(0.5, 0.03, "Our best: max_features=0.3 means sqrt(34)×0.3 = 10 features per split",
        ha='center', fontsize=10, style='italic', transform=ax.transAxes)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')

plt.tight_layout()
plt.savefig('max_features_explained.png', dpi=300, bbox_inches='tight')
print("[OK] Saved: max_features_explained.png")
plt.close()

print("\n" + "="*60)
print("VISUALIZATION COMPLETE!")
print("="*60)
print("\nGenerated explanatory diagrams:")
print("  1. min_samples_split_explained.png")
print("  2. min_samples_leaf_explained.png")
print("  3. max_features_explained.png")
print("\nThese diagrams clarify the most confusing Random Forest concepts!")
