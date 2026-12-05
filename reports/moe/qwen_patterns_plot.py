#!/usr/bin/env python3
"""Plot archived numerical statistics; requires matplotlib only for rendering."""
import argparse
import csv
from pathlib import Path


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    root = args.root
    def read(name):
        with (root / (name + '.csv')).open() as stream:
            return list(csv.DictReader(stream))
    def save(name):
        path = root / (name + '.png')
        if path.exists():
            raise FileExistsError(path)
        plt.tight_layout()
        plt.savefig(path, dpi=160)
        plt.close()
    rows = [r for r in read('p1_expert_popularity') if r['phase'] == 'decode']
    matrix = [[float(r['activation_frequency']) for r in rows if int(r['layer']) == layer] for layer in range(94)]
    plt.figure(figsize=(10,5)); plt.imshow(matrix, aspect='auto'); plt.colorbar(label='Activation / token')
    plt.xlabel('Expert ID'); plt.ylabel('Layer'); plt.title('Decode popularity: one request, 128 tokens')
    save('fig_p1_expert_popularity')
    rows = read('p2_cross_token_locality')
    distances = sorted({int(r['distance']) for r in rows})
    plt.figure(figsize=(7,4))
    for metric in ('jaccard', 'overlap_recall'):
        values = [sum(float(r[metric])*int(r['valid_pairs']) for r in rows if int(r['distance']) == d) /
                  sum(int(r['valid_pairs']) for r in rows if int(r['distance']) == d) for d in distances]
        plt.plot(distances, values, 'o-', label=metric)
    plt.xlabel('Decode token distance'); plt.ylabel('Pair-weighted mean'); plt.legend()
    save('fig_p2_token_distance_overlap')
    plt.figure(figsize=(7,5))
    plt.imshow([[float(r['overlap_recall']) for r in rows if int(r['layer']) == l] for l in range(94)], aspect='auto')
    plt.xticks(range(len(distances)), distances); plt.xlabel('Token distance'); plt.ylabel('Layer')
    plt.colorbar(label='Overlap recall'); save('fig_p2_layer_locality_heatmap')
    pairs = [r for r in read('p3_coactivation_pairs') if r['phase'] == 'decode']
    # Representative layer is fixed in advance, not selected for strongest affinity.
    matrix = [[0.0]*128 for _ in range(128)]
    for r in pairs:
        if int(r['layer']) == 0:
            i,j = int(r['expert_i']), int(r['expert_j'])
            matrix[i][j] = matrix[j][i] = float(r['probability'])
    plt.figure(figsize=(7,6)); plt.imshow(matrix); plt.colorbar(label='Pair count / tokens')
    plt.xlabel('Expert ID'); plt.ylabel('Expert ID'); plt.title('Decode coactivation, layer 0 (diagonal excluded)')
    save('fig_p3_coactivation_heatmap')
    top = sorted(pairs, key=lambda r: (-int(r['count']), int(r['layer']), int(r['expert_i']), int(r['expert_j'])))[:15]
    plt.figure(figsize=(10,4)); plt.bar(range(len(top)), [float(r['probability']) for r in top])
    plt.xticks(range(len(top)), [f"L{r['layer']}:{r['expert_i']},{r['expert_j']}" for r in top], rotation=65)
    plt.ylabel('Pair count / tokens'); save('fig_p3_top_pairs')
    windows = [r for r in read('p1_hotspot_windows') if int(r['layer']) == 0]
    starts = sorted({int(r['window_start']) for r in windows})
    plt.figure(figsize=(10,3)); plt.imshow([[int(r['activation_count'])/int(r['valid_tokens']) for r in windows if int(r['window_start'])==s] for s in starts], aspect='auto')
    plt.yticks(range(len(starts)), starts); plt.ylabel('Decode window start'); plt.xlabel('Expert ID')
    plt.title('Layer 0, non-overlapping 32-token windows'); plt.colorbar(label='Activation / token')
    save('fig_p1_hotspot_drift')


if __name__ == '__main__':
    main()
