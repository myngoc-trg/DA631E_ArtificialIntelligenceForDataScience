"""Prevent a notebook's displayed configuration diverging from its artifacts."""
import json
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src import context


class RunConfigurationTests(unittest.TestCase):
    def test_profile_controls_workload_and_name_controls_directory(self):
        # Separate interpreters reproduce fresh notebook kernels for each profile.
        for profile in ('full', 'smoke'):
            with self.subTest(profile=profile):
                code = f'''
import json
from dataclasses import replace
from src import config
config.EXPERIMENT = replace(config.EXPERIMENT, run_name="custom_label", profile={profile!r})
from src import context as c
print(json.dumps({{
    "directory": str(c.RUN), "expected_directory": str(c.PATHS.results / "custom_label"),
    "years": c.YEARS, "seeds": c.SEEDS, "hgb": c.HGB,
    "candidate_count": len(c.CANDIDATES),
    "epochs": [cfg.max_epochs for cfg in c.CANDIDATES.values()],
    "experiment": c.EXPERIMENT.__dict__, "reference_epochs": c.REFERENCE.max_epochs,
}}))
'''
                result = subprocess.run([sys.executable, '-c', code], check=True,
                                        capture_output=True, text=True)
                values = json.loads(result.stdout)
                exp = values['experiment']
                smoke = profile == 'smoke'
                self.assertEqual(values['directory'], values['expected_directory'])
                self.assertEqual(values['years'], [2020] if smoke else exp['validation_years'])
                self.assertEqual(values['seeds'], [exp['tuning_seed']] if smoke else exp['seeds'])
                self.assertEqual(values['hgb'], not smoke and exp['include_hgb'])
                self.assertEqual(values['candidate_count'], 3 if smoke else len(context.tuning_candidates()))
                self.assertEqual(set(values['epochs']),
                                 {exp['smoke_epochs'] if smoke else values['reference_epochs']})

    def test_replacing_config_stops_before_artifact_access(self):
        changed = replace(context.EXPERIMENT, run_name='changed_after_import')
        with patch.object(context.active_config, 'EXPERIMENT', changed):
            for operation in (context.print_run_settings, context.initialize,
                              lambda: context.verify('01'), lambda: context.complete('01', [])):
                with self.subTest(operation=operation):
                    with self.assertRaisesRegex(RuntimeError, 'restart the kernel'):
                        operation()
        context.assert_runtime_config()

    def test_editing_config_on_disk_requires_restart(self):
        source = Path(context.active_config.__file__).read_bytes()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'config.py'
            path.write_bytes(source)
            with patch.object(context.active_config, '__file__', str(path)):
                context.assert_runtime_config()
                path.write_bytes(source + b'\n# changed after import\n')
                with self.assertRaisesRegex(RuntimeError, 'restart the kernel'):
                    context.initialize()


if __name__ == '__main__':
    unittest.main()
