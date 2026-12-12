"""Reproduce the reported summary tables from aggregate evidence, without inference."""
import json
import pandas as pd
from common import ROOT, protocol, verify
from agrobench_metrics import summarize
from validate_protocol import verify_inventory
from provenance import selection


def main():
    tables = []
    for seed in protocol.TRAIN_SEEDS:
        folder = ROOT / 'publication' / 'evaluation' / str(seed)
        meta = json.loads((folder / 'experiment.public.json').read_text())
        if meta['training_seed'] != seed or meta['status'] != 'completed' or not meta['inventory_verified']:
            raise ValueError('Unexpected run identity or status')
        master = folder / 'master_results.csv'
        verify(master, meta['master_results_sha256'])
        rows = pd.read_csv(master)
        verify_inventory(folder, meta, rows, False, check_files=False)
        for model, record in meta['training_selections'].items():
            run = ROOT / 'publication' / 'training' / f'{model}_seed{seed}'
            for name, key in [('common_validation', 'validation_history'), ('optimizer_updates', 'optimizer_update_history'), ('augmentation_counts', 'augmentation_counts')]:
                verify(run / (name + '.csv'), record[key + '_sha256'])
            epoch, _ = selection(run / 'common_validation.csv', 100)
            if epoch != record['selected_epoch']:
                raise ValueError('Selection disagreement')
        overall, family, _ = summarize(rows)
        for calculated, name in [(overall, 'summary_overall'), (family, 'summary_per_model')]:
            pd.testing.assert_frame_equal(calculated.reset_index(drop=True), pd.read_csv(folder / (name + '.csv')), atol=1e-12, rtol=1e-12)
        tables.append(overall)
        print(seed, 'verified aggregate tables and selection histories')
    print(pd.concat(tables).groupby('Model')[['ARI','mAP_clean','Avg Corrupted mAP']].mean())


if __name__ == '__main__':
    main()
