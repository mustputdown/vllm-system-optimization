"""CPU checks for dependency scheduling and selecting only newly produced evidence."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location('reproduce', Path(__file__).resolve().parents[1] / 'tools/reproduce.py')
reproduce = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reproduce)


class ReproductionTests(unittest.TestCase):
    def test_catalog_covers_all_experiments_and_orders_dependencies(self):
        catalog = reproduce.catalog()
        reproduce.validate_catalog(catalog)
        order = reproduce.execution_order(catalog, ['graph', 'pairdot'])
        self.assertEqual(len(order), len(set(order)))
        for name in order:
            for dep in catalog[name].get('depends_on', []):
                self.assertLess(order.index(dep), order.index(name))
        self.assertNotIn('baseline', order)

    def test_cycles_fail_before_execution(self):
        with self.assertRaisesRegex(ValueError, 'Cyclic'):
            reproduce.execution_order({'a': {'depends_on': ['b']}, 'b': {'depends_on': ['a']}}, ['a'])

    def test_old_run_cannot_be_selected_as_current_result(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / 'runs'
            old = folder / '20261201T010101Z'
            old.mkdir(parents=True)
            with self.assertRaisesRegex(RuntimeError, 'exactly one'):
                reproduce.new_run(folder, {old})
            trial = folder / '20261214T010101Z'
            (trial / 'raw').mkdir(parents=True)
            status = trial / 'raw/status.json'
            status.write_text(json.dumps({'status': 'failed'}))
            with self.assertRaisesRegex(RuntimeError, 'incomplete'):
                reproduce.new_run(folder, {old})
            status.write_text(json.dumps({'status': 'completed'}))
            self.assertEqual(reproduce.new_run(folder, {old}), trial)
            (trial / 'raw/failure.json').write_text('{}')
            with self.assertRaisesRegex(RuntimeError, 'failure'):
                reproduce.new_run(folder, {old})


    def test_capture_passes_current_run_to_analysis_and_preserves_old_run(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'tools').mkdir()
            exp = root / 'application/experiments/example'
            old = exp / 'runs/20261201T010101Z'
            (old / 'raw').mkdir(parents=True)
            (old / 'raw/sentinel.json').write_text('{}')
            (root / 'tools/experiments.json').write_text(json.dumps({'example': {'path': 'application/experiments/example'}}))
            session = root / '.cache/reproduction/20261214T010101Z'
            session.mkdir(parents=True)
            trial = exp / 'runs/20261214T020202Z'
            workflow = {'covers': ['example'], 'steps': [
                {'script': 'collect.py', 'args': [], 'capture': {'folder': 'application/experiments/example/runs', 'as': 'run'}},
                {'script': 'analyze.py', 'args': ['{run}']},
            ]}
            commands = []
            def execute(command, **kwargs):
                commands.append(command)
                self.assertEqual(kwargs['env']['GPU_INDEX'], '3')
                self.assertNotIn('EXPERIMENT_PLAN', kwargs['env'])
                if command[1].endswith('collect.py'):
                    (trial / 'raw').mkdir(parents=True)
                    (trial / 'raw/status.json').write_text('{"status":"completed"}')
                else:
                    self.assertEqual(command[-1], str(trial))
                    (trial / 'analysis').mkdir()
                    (trial / 'analysis/summary.json').write_text('{}')
            state = {'steps': []}
            with mock.patch.object(reproduce, 'ROOT', root), mock.patch.object(reproduce.subprocess, 'run', side_effect=execute), mock.patch.dict(reproduce.os.environ, {'EXPERIMENT_PLAN': 'stale-plan'}):
                reproduce.run_workflow('example', workflow, 3, session, state, lambda: None)
            self.assertEqual(len(commands), 2)
            self.assertTrue((old / 'raw/sentinel.json').exists())
            self.assertTrue((trial / 'raw/README.md').exists())
            self.assertTrue((trial / 'analysis/README.md').exists())
            self.assertTrue(all(s['status'] == 'completed' for s in state['steps']))


if __name__ == '__main__':
    unittest.main()
