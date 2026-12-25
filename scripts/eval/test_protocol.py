import json
import unittest
from collections import Counter
from conversation_suite import build, payload
from reference import CONFIG, demonstrations, rating


class ProtocolTest(unittest.TestCase):
    def test_matrix(self):
        matrix = [(r, t) for r,p in CONFIG['references'].items() for t in CONFIG[p['suite']+'_suite']]
        self.assertEqual(len(set(matrix)), 34)
        self.assertEqual(len(CONFIG['tasks']['bbh']['configs']), 27)

    def test_shots(self):
        result = demonstrations('gsm8k','main','train',100,5)
        self.assertEqual(result, demonstrations('gsm8k','main','train',100,5))
        result = demonstrations('bbh','word_sorting','train',50,3,exclude=15)
        self.assertEqual(len(set(result)), 3)
        self.assertNotIn(15, result)
        with self.assertRaises(ValueError):
            demonstrations('bbh','word_sorting','train',3,3,exclude=1)

    def test_judge(self):
        self.assertEqual(rating('{"rating":10}'), 10)
        for bad in ('{"rating":0}','{"rating":11}','[3]','{"rating":true}','{"rating":2,"extra":3}'):
            with self.assertRaises(ValueError):
                rating(bad)

    def test_fixtures(self):
        final, dev = build('final',7), build('development',42)
        self.assertEqual(final['counts'], {'fact_flip':100,'unanswerable':50,'multiturn':100})
        self.assertEqual(dev['counts'], {'fact_flip':20,'unanswerable':10,'multiturn':20})
        self.assertEqual(json.loads(payload(final)), final)
        self.assertNotEqual(payload(final), payload(build('final',8)))
        ids = [row['id'] for section in final['cases'].values() for row in section]
        self.assertEqual(len(set(ids)),250)
        for pair in final['cases']['fact_flip']:
            a,b = pair['variants']
            self.assertNotEqual(a['exact'],b['exact'])
            self.assertEqual(a['user'].replace(a['exact'],b['exact']),b['user'])
        self.assertEqual(Counter(d['category'] for d in final['cases']['multiturn']),
                         {'recall':34,'correction':33,'clarification':33})


if __name__ == '__main__':
    unittest.main()
