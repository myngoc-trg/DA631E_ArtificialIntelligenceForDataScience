"""Pure CPU tests of configuration and the deterministic selection rule."""
import json
import unittest
from dataclasses import asdict, FrozenInstanceError
import pandas as pd
from src.config import NeuralNetworkConfig, tuning_candidates
from src.selection import summarize_tuning, tuning_plan, selected_config


class SelectionTests(unittest.TestCase):
    def test_config_immutable_and_roundtrip(self):
        cfg=NeuralNetworkConfig(hidden_layers=(64,32),learning_rate=.0005)
        with self.assertRaises(FrozenInstanceError):
            cfg.learning_rate=.01
        self.assertEqual(cfg,NeuralNetworkConfig.from_record(json.loads(json.dumps(asdict(cfg)))))
        with self.assertRaises(ValueError):
            NeuralNetworkConfig(hidden_layers=(0,))

    def test_candidates_one_factor(self):
        cs=tuning_candidates()
        self.assertEqual(len(cs),10)
        reference=asdict(cs['reference'])
        for name,c in cs.items():
            changed=sum(v!=reference[k] for k,v in asdict(c).items())
            self.assertEqual(changed,0 if name=='reference' else 1)
        smoke=tuning_candidates(smoke=True)
        self.assertEqual(len(smoke),3)
        self.assertTrue(all(c.max_epochs==2 for c in smoke.values()))

    def records(self):
        # Candidate B wins equal-fold IC despite doing worse in the longer fold.
        cs={'a':NeuralNetworkConfig(),'b':NeuralNetworkConfig(learning_rate=.0005)}
        records=[]
        for name,values in [('a',[.06,.00]),('b',[.00,.08])]:
            for i,(year,ic) in enumerate(zip((2019,2020),values)):
                records.append({'candidate':name,'fold':year,'seed':42,'MeanDailyIC':ic,
                                'MSE':.01,'RMSE':.1,'MAE':.08,'R2':0.,
                                'ValidICDates':200 if i==0 else 100,
                                'TotalDates':200 if i==0 else 100})
        return cs,pd.DataFrame(records)

    def test_equal_fold_selection_and_exact_config(self):
        cs,d=self.records()
        summary=summarize_tuning(d,cs,(2019,2020),42)
        self.assertEqual(summary.iloc[0].candidate,'b')
        self.assertAlmostEqual(summary.iloc[0].MeanDailyIC,.04)
        plan=tuning_plan(summary,cs,profile='full',years=(2019,2020),seed=42)
        roundtrip=json.loads(json.dumps(plan))
        self.assertEqual(selected_config(roundtrip,cs,'full'),cs['b'])
        roundtrip['neural_config']['learning_rate']=.1
        with self.assertRaises(ValueError):
            selected_config(roundtrip,cs,'full')

    def test_complete_comparable_folds_required(self):
        cs,d=self.records()
        for bad in [d.iloc[:-1],pd.concat([d,d.iloc[[0]]]),d.assign(ValidICDates=1)]:
            with self.assertRaises(ValueError):
                summarize_tuning(bad,cs,(2019,2020),42)

    def test_tie_break(self):
        cs,d=self.records()
        d['MeanDailyIC']=.01
        d.loc[d.candidate.eq('b'),'MSE']=.009
        self.assertEqual(summarize_tuning(d,cs,(2019,2020),42).iloc[0].candidate,'b')
        d['MSE']=.01
        self.assertEqual(summarize_tuning(d,cs,(2019,2020),42).iloc[0].candidate,'a')

if __name__=='__main__':
    unittest.main()
