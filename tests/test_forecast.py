import unittest
import numpy as np
import pandas as pd
from forecast import generate_data, make_features, evaluate, forecast_future, metrics

class ForecastTests(unittest.TestCase):
    def test_deterministic_data(self):
        data=generate_data()
        self.assertEqual(len(data),576)
        self.assertEqual(data.sku.nunique(),12)
        self.assertTrue(data.demand.ge(0).all())
        pd.testing.assert_frame_equal(data,generate_data())

    def test_lags_do_not_use_target(self):
        data=generate_data()
        before=make_features(data)
        target=data[(data.sku=="SKU-01") & (data.month=="2025-10-01")].index[0]
        data.loc[target,"demand"] += 10000
        after=make_features(data)
        cols=["lag_1","lag_3","lag_12","mean_3"]
        select=lambda df: df[(df.sku=="SKU-01") & (df.month=="2025-10-01")][cols].to_numpy()
        np.testing.assert_allclose(select(before),select(after))

    def test_holdout_and_forecast(self):
        data=generate_data()
        p,s,cutoff=evaluate(data)
        self.assertEqual(len(p),72)
        self.assertEqual(cutoff,p.month.min())
        self.assertTrue(p.random_forest.ge(0).all())
        self.assertEqual(len(s),3)
        f=forecast_future(data)
        self.assertEqual(len(f),36)
        self.assertTrue((f.month>data.month.max()).all())
        self.assertTrue(f.forecast_units.ge(0).all())

    def test_zero_denominator(self):
        self.assertIsNone(metrics([0,0],[0,1])["WAPE_percent"])

if __name__=="__main__":
    unittest.main()
