import unittest
import pandas as pd
from analysis import clean, features, candidates
from dataset import dataset
from evaluation import evaluate


class CarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cars = clean(pd.read_csv(dataset()))
        cls.x = features(cls.cars)

    def test_population(self):
        self.assertEqual(len(self.cars), 198)
        self.assertFalse(self.cars.duplicated().any())
        self.assertEqual(self.x.make.nunique(), 4)
        self.assertFalse(self.x.Car_Name.str.contains("pulsar|activa").any())

    def test_no_target_leakage(self):
        pd.testing.assert_frame_equal(features(self.cars.drop(columns="Selling_Price")), self.x)

    def test_new_car(self):
        sample = self.cars.iloc[:1].assign(Year=2018, Kms_Driven=900)
        self.assertEqual(features(sample).km_per_year.iat[0], 900)

    def test_invalid_distance(self):
        with self.assertRaises(ValueError):
            features(self.cars.iloc[:1].assign(Kms_Driven=-5))

    def test_unrecognised_model(self):
        with self.assertRaises(ValueError):
            features(self.cars.iloc[:1].assign(Car_Name="unknown"))

    def test_holdout(self):
        _, comparison, scores, out = evaluate(self.x, self.cars.Selling_Price, candidates())
        self.assertEqual(len(out), 40)
        self.assertEqual(scores.model.iloc[-1], comparison.model.iloc[0])
        self.assertLess(scores.mae.iloc[-1], scores.mae.iloc[0])
        self.assertAlmostEqual(scores.mae.iloc[-1], out.absolute_error.mean())
