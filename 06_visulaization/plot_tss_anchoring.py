"""
Publication Figure Generation: TSS Anchoring
Maps coordinates and generates a bounded density distribution plot (0-1,000 bp).
"""

import os
import re
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def main():
    base_dir = os.path.expanduser("~/promoter_project")
    crops = ["chickpea", "arabidopsis", "pigeon_pea", "cassava", "quinoa", "sorghum"]

    label_20 = "20-bp bZIP–Dof (Permissive Tether)"
    label_24 = "24-bp Dof–Dof (Orientation-Constrained Hinge)"

    targets = {
        label_20: r"(ACGT.{20}AAAG|AAAG.{20}ACGT|ACGT.{20}CTTT|CTTT.{20}ACGT)",
        label_24: r"(AAAG.{24}AAAG|CTTT.{24}CTTT)"
    }

    data = []
    print("Extracting coordinates and generating density plot...")

    for crop in crops:
        fasta_file = os.path.join(base_dir, crop, "true_promoters.fasta")
        if not os.path.exists(fasta_file):
            continue

        with open(fasta_file, 'r') as f:
            content = f.read().split('>')[1:]

        for entry in content:
            lines = entry.strip().split('\n')
            if not lines:
                continue
            seq = "".join(lines[1:]).upper()
            seq_length = len(seq)

            for name, pattern in targets.items():
                for match in re.finditer(pattern, seq):
                    dist_to_tss = seq_length - match.start()
                    if 0 <= dist_to_tss <= 1000:
                        data.append({"Complex": name, "Distance to TSS (bp)": dist_to_tss})

    df = pd.DataFrame(data)

    med_20 = int(round(df.loc[df["Complex"] == label_20, "Distance to TSS (bp)"].median()))
    med_24 = int(round(df.loc[df["Complex"] == label_24, "Distance to TSS (bp)"].median()))

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

    sns.kdeplot(
        data=df[df["Complex"] == label_24],
        x="Distance to TSS (bp)",
        fill=True, color="#2c7bb6", alpha=0.45, linewidth=2,
        clip=(0, 1000), label=f"{label_24} (Median: {med_24} bp)", ax=ax
    )
    sns.kdeplot(
        data=df[df["Complex"] == label_20],
        x="Distance to TSS (bp)",
        fill=True, color="#d7191c", alpha=0.45, linewidth=2,
        clip=(0, 1000), label=f"{label_20} (Median: {med_20} bp)", ax=ax
    )

    ax.axvline(med_20, color='#d7191c', linestyle='--', linewidth=1.8)
    ax.axvline(med_24, color='#2c7bb6', linestyle='--', linewidth=1.8)

    ax.set_xlim(0, 1000)
    ax.set_xlabel('Distance Upstream from Transcription Start Site (bp)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Relative Frequency / Motif Density', fontsize=12, fontweight='bold')
    ax.set_title('Proximal Promoter Anchoring of Stress-Responsive Complexes', fontsize=13.5, fontweight='bold', pad=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(fontsize=10, loc='upper right', frameon=True)

    plt.tight_layout()
    output_path = os.path.expanduser("~/promoter_project/Figure_TSS_Anchoring.pdf")
    plt.savefig(output_path, format='pdf', bbox_inches='tight')
    plt.savefig(output_path.replace(".pdf", ".png"), format='png', dpi=300, bbox_inches='tight')

    print(f"Medians -> 20-bp: {med_20} bp | 24-bp: {med_24} bp")
    print(f"Saved PDF to: {output_path}")
    print(f"Saved PNG to: {output_path.replace('.pdf', '.png')}")

if __name__ == "__main__":
    main()
