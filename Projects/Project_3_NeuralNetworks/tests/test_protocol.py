"""Synthetic checks against the actual reusable functions and new adapter."""
import unittest
import numpy as np
import pandas as pd
from src.context import CFG, p1_modeling
from src.config import NeuralNetworkConfig
from src.data import cutoff, split_fold, CORE
from src.gmm import fit_gate, responsibilities
from src.evaluation import score


def observations():
    rng = np.random.default_rng(42)
    dates = pd.DatetimeIndex([*pd.bdate_range('2019-12-23','2019-12-31'),
                              *pd.bdate_range('2020-12-21','2020-12-31')])
    n = 410
    d = pd.DataFrame({'Date': np.repeat(dates, n),
                      'SecuritiesCode': np.tile([str(k) for k in range(n)],len(dates)),
                      'Target': rng.normal(0,.02,len(dates)*n)})
    labels = rng.integers(0,10,len(d))
    for i, col in enumerate(CORE):
        d[col] = labels * (i+1) + rng.normal(0,.15,len(d))
    d['Month'] = d.Date.dt.month.astype(str)
    return d, dates


class ProtocolTests(unittest.TestCase):
    def test_calendar_purge_even_if_a_date_lacks_eligible_rows(self):
        d, dates = observations()
        train_last = cutoff(dates,2019)
        # Removing eligible rows on one of the purged dates must not remove
        # an additional otherwise valid date from training.
        last_2019 = dates[dates.year==2019][-1]
        d = d.loc[d.Date.ne(last_2019)]
        train, valid = split_fold(d, dates, 2020)
        self.assertEqual(train.Date.max(), train_last)
        self.assertEqual(valid.Date.max(),cutoff(dates,2020))
        self.assertLess(train.Date.max(), valid.Date.min())

    def test_target_excluded_from_input(self):
        d,_ = observations()
        with self.assertRaises(AssertionError):
            p1_modeling.make_xy(d,['Target'],[])

    def test_perfect_prediction_and_spread(self):
        d,_ = observations()
        metrics,ic,spread = score(d,d.Target.to_numpy())
        self.assertAlmostEqual(metrics['RMSE'],0)
        self.assertAlmostEqual(metrics['MeanDailyIC'],1)
        self.assertTrue((spread>0).all())
        self.assertAlmostEqual(metrics['MeanNormalizedSpread'],spread.mean()/CFG.portfolio_size)
        metrics,ic,spread = score(d,np.zeros(len(d)))
        self.assertGreater(metrics['MSE'],0)
        self.assertTrue(np.isnan(metrics['MeanDailyIC']))
        self.assertIsNone(ic)

    def test_gmm_probabilities_on_unseen_rows(self):
        d,dates=observations()
        train,valid=split_fold(d,dates,2020)
        gate=fit_gate(train)
        p,ll=responsibilities(gate,valid,batch_size=100)
        self.assertEqual(p.shape,(len(valid),10))
        np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
        self.assertTrue(np.isfinite(ll).all())

    def test_network_shapes_and_gated_weighting(self):
        import torch
        from src.neural import StockMLP, fit_preprocessor, transform, y_scaled, unscale
        d,dates=observations()
        train,valid=split_fold(d,dates,2020)
        pre,x=fit_preprocessor(train,CORE,['Month'])
        xv=transform(pre,valid)
        self.assertEqual(x.shape[1],xv.shape[1])
        np.testing.assert_allclose(unscale(y_scaled(valid,pre),pre),valid.Target,atol=1e-7)
        g=torch.full((5,10),.1)
        z=torch.from_numpy(x[:5])
        for name in ('MLP','Hard-MLP','Soft-MLP','GMM-Gated'):
            model=StockMLP(x.shape[1],10,name,NeuralNetworkConfig(hidden_layers=(11,7))).eval()
            self.assertEqual(tuple(model(z,g).shape),(5,1))
        expected=(model.head(model.trunk(z))*g).sum(1,keepdim=True)
        torch.testing.assert_close(model(z,g),expected)

    def test_dynamic_network_training_and_checkpoint(self):
        import torch
        from src.neural import StockMLP, train_model, checkpoint, predict, loader, get_device
        from dataclasses import replace
        rng=np.random.default_rng(42)
        x=rng.normal(size=(64,5)).astype(np.float32)
        y=(x[:,0]+.1*x[:,1]).astype(np.float32)
        g=np.full((64,3),1/3,dtype=np.float32)
        config=NeuralNetworkConfig(hidden_layers=(12,6),learning_rate=.0005,
                                   dropout=0,batch_size=16,max_epochs=2,patience=1)
        model,h,info=train_model('Soft-MLP',42,x[:48],g[:48],y[:48],config=config,
                                 validation=(x[48:],g[48:],y[48:]))
        self.assertIn(info['best_epoch'],(1,2))
        self.assertTrue(np.isfinite(h.validation_mse_scaled).all())
        self.assertEqual(model.trunk[0].in_features,8)
        self.assertEqual(model.head.in_features,6)
        restored=StockMLP(5,3,'Soft-MLP',config).to(get_device())
        restored.load_state_dict(checkpoint(model))
        p1,_=predict(model,loader(x,g,y,False),get_device())
        p2,_=predict(restored,loader(x,g,y,False),get_device())
        np.testing.assert_allclose(p1,p2,atol=1e-6)
        # An MLP with a zero-column gate tensor is valid during baseline tuning.
        baseline=StockMLP(5,0,'MLP',config).eval()
        self.assertEqual(tuple(baseline(torch.from_numpy(x[:4]),torch.empty((4,0))).shape),(4,1))

if __name__ == '__main__':
    unittest.main()
