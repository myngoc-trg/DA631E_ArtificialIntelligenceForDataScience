"""Check effective workload settings in fresh notebook kernels."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from src import config


class RunConfigurationTests(unittest.TestCase):
    def test_profile_controls_workload_and_name_controls_directory(self):
        # Separate interpreters reproduce fresh notebook kernels for each profile.
        for profile in ('full', 'smoke'):
            with self.subTest(profile=profile), tempfile.TemporaryDirectory() as folder:
                # Model editing the configuration before starting a fresh kernel.
                source = Path(config.__file__).read_text(encoding='utf-8')
                source = re.sub(r'(?m)^    run_name: str = .*$',
                                '    run_name: str = "custom_label"', source)
                source = re.sub(r'(?m)^    profile: str = .*$',
                                f'    profile: str = {profile!r}', source)
                package = Path(folder) / 'src'
                package.mkdir()
                (package / '__init__.py').write_text('', encoding='utf-8')
                (package / 'config.py').write_text(source, encoding='utf-8')
                code = f'''
import json
from src import config as c
print(json.dumps({{
    "directory": str(c.RUN), "expected_directory": str(c.PATHS.results / "custom_label"),
    "years": c.YEARS, "seeds": c.SEEDS, "hgb": c.HGB,
    "candidate_count": len(c.CANDIDATES),
    "epochs": [cfg.max_epochs for cfg in c.CANDIDATES.values()],
    "experiment": c.EXPERIMENT.__dict__, "reference_epochs": c.REFERENCE.max_epochs,
}}))
'''
                result = subprocess.run([sys.executable, '-c', code], check=True, cwd=folder,
                                        capture_output=True, text=True)
                values = json.loads(result.stdout)
                exp = values['experiment']
                smoke = profile == 'smoke'
                self.assertEqual(values['directory'], values['expected_directory'])
                self.assertEqual(values['years'], [2020] if smoke else exp['validation_years'])
                self.assertEqual(values['seeds'], [exp['tuning_seed']] if smoke else exp['seeds'])
                self.assertEqual(values['hgb'], not smoke and exp['include_hgb'])
                self.assertEqual(values['candidate_count'], 3 if smoke else len(config.tuning_candidates()))
                self.assertEqual(set(values['epochs']),
                                 {exp['smoke_epochs'] if smoke else values['reference_epochs']})

if __name__ == '__main__':
    unittest.main()
