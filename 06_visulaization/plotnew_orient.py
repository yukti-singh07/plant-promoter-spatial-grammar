"""
Publication Figure Generation: Strand Orientation
Generates a grouped bar chart for the 24-bp Dof-Dof hinge and 20-bp bZIP-Dof tether.
"""

import matplotlib.pyplot as plt
import numpy as np
import os

def main():
    # Top line: 24-bp Dof-Dof orientation; bottom line: 20-bp bZIP-Dof configuration
    labels = [
        '+/+ (Head-to-Tail)\n[ACGT–AAAG]',
        '+/- (Head-to-Head)\n[ACGT–CTTT]',
        '-/+ (Tail-to-Tail)\n[AAAG–ACGT]',
        '-/- (Tail-to-Head)\n[CTTT–ACGT]'
    ]

    # Exact counts from strand_orientation.py
    dof_dof_24bp = [14263, 9966, 9299, 12756]
    bzip_dof_20bp = [2282, 2115, 2417, 2148]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

    ax.bar(
        x - width / 2, dof_dof_24bp, width,
        label='24-bp Dof–Dof (Orientation-Constrained Hinge)',
        color='#2c7bb6'
    )
    ax.bar(
        x + width / 2, bzip_dof_20bp, width,
        label='20-bp bZIP–Dof (Permissive Tether)',
        color='#d7191c'
    )

    ax.set_ylabel('Total Genome-wide Occurrences', fontsize=12, fontweight='bold')
    ax.set_title(
        'Directional Docking Constraints of Spatially Enriched Spaced Word Pairs',
        fontsize=13, fontweight='bold', pad=12
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.set_ylim(0, 16500)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize=10.5, frameon=True, loc='upper center')

    # Statistical significance markers with clean clearance
    ax.text(0 - width / 2, dof_dof_24bp[0] + 350, '***', ha='center', va='bottom', fontsize=14, fontweight='bold')
    ax.text(3 - width / 2, dof_dof_24bp[3] + 350, '***', ha='center', va='bottom', fontsize=14, fontweight='bold')

    plt.tight_layout()
    output_path = os.path.expanduser("~/promoter_project/Figure_Orientation.pdf")
    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    plt.savefig(output_path.replace(".pdf", ".png"), format='png', dpi=300, bbox_inches='tight')

    print(f"Saved PDF to: {output_path}")
    print(f"Saved PNG to: {output_path.replace('.pdf', '.png')}")

if __name__ == "__main__":
    main()
