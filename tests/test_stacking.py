import json
import tempfile
import unittest
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

NOTEBOOK = Path(__file__).resolve().parents[1] / 'notebooks/scenario_stacking.ipynb'
namespace = {}
for cell in json.loads(NOTEBOOK.read_text(encoding='utf-8'))['cells']:
    if 'definitions' in cell['metadata'].get('tags', []):
        exec(compile(''.join(cell['source']), f'{NOTEBOOK.name}:{cell["id"]}', 'exec'), namespace)
CLASSES, FEATURES, load_flows, model_grid, run_stacking, split, undersample = (
    namespace[name] for name in ('CLASSES', 'FEATURES', 'load_flows', 'model_grid', 'run_stacking', 'split', 'undersample')
)


class StackingTest(unittest.TestCase):
    def test_cus_retains_botnet_and_protocol_proportions(self):
        proto = pd.Series(['tcp'] * 8 + ['udp'] * 4 + ['icmp'] * 3 + ['tcp'] * 9)
        y = np.repeat([0, 1, 2], [12, 3, 9])
        train = np.arange(1, len(y))
        selected = undersample(proto, y, train, seed=42)
        np.testing.assert_array_equal(np.bincount(y[selected]), [9, 3, 6])
        self.assertEqual(set(selected[y[selected] == 1]), {12, 13, 14})
        self.assertEqual(proto.iloc[selected[y[selected] == 0]].value_counts().to_dict(), {'tcp': 6, 'udp': 3})
        self.assertEqual(len(set(selected)), len(selected))
        self.assertNotIn(0, selected)
        np.testing.assert_array_equal(selected, undersample(proto, y, train, seed=42))

    def test_features_and_complete_stacking_run(self):
        with tempfile.TemporaryDirectory() as directory, threadpool_limits(limits=1):
            root = Path(directory)
            path = root / 'flows.parquet'
            rng = np.random.default_rng(5)
            y = np.repeat([0, 1, 2], [600, 120, 300])
            df = pd.DataFrame({
                'Label': ['flow=To-' + CLASSES[i].upper() + '-type' for i in y],
                'Dur': y * 20 + rng.random(len(y)),
                'TotPkts': 4,
                'TotBytes': 120 + y * 50,
                'SrcBytes': 40,
                'Proto': np.array(['tcp', 'icmp', 'udp'])[y],
                'Dir': '->', 'State': 'CON',
            })
            df.loc[0, ['TotPkts', 'TotBytes', 'SrcBytes', 'State']] = [0, 0, 0, None]
            df.to_parquet(path, index=False)
            x, labels = load_flows(path)
            self.assertEqual(list(x), FEATURES)
            self.assertEqual(x.loc[1, ['DstBytes', 'BytesPerPkt', 'SrcByteRatio']].tolist(), [80, 30, 1 / 3])
            self.assertEqual(x.loc[0, ['BytesPerPkt', 'SrcByteRatio', 'State']].tolist(), [0, 0, '__missing__'])
            np.testing.assert_array_equal(labels, y)
            train, test = split(np.arange(len(y)), labels, 0.3)
            run_stacking(x, labels, train, test, root / 'result', jobs=1)
            ranking = pd.read_csv(root / 'result/ranking_validation.csv')
            results = pd.read_csv(root / 'result/test_metrics.csv')
            expected = {
                '+'.join(subset) for size in range(1, 8) for subset in combinations(model_grid(1), size)
            }
            self.assertCountEqual(ranking['models'], expected)
            self.assertEqual(results['models'].tolist(), [
                ranking.loc[ranking['size'].eq(1), 'models'].iloc[0],
                ranking.loc[ranking['size'].gt(1), 'models'].iloc[0],
            ])
            for kind in ('single', 'stack'):
                matrix = pd.read_csv(root / f'result/confusion_{kind}.csv', index_col='actual')
                self.assertEqual(matrix.index.tolist(), CLASSES)
                self.assertEqual(matrix.columns.tolist(), CLASSES)
                np.testing.assert_array_equal(matrix.sum(axis=1), [180, 36, 90])
            self.assertGreater(results.loc[results['type'].eq('stack'), 'f1_botnet'].item(), 0.9)


if __name__ == '__main__':
    unittest.main()
