import json
import tempfile
import unittest
from pathlib import Path

from evaldash import dashboard, dataset, run as runmod, scorers


class ScorerTests(unittest.TestCase):
    def test_last_number_wins(self):
        self.assertEqual(scorers.final_number('7 pens cost 84 rupees. Answer: 16'), 16.0)
        self.assertEqual(scorers.final_number('1,284 / 3 = 428'), 428.0)
        self.assertEqual(scorers.final_number('the answer is 17:35'), 35.0)
        self.assertIsNone(scorers.final_number('no numbers here'))

    def test_format_needs_an_answer_line(self):
        self.assertTrue(scorers.format_ok('Answer: 16'))
        self.assertTrue(scorers.format_ok('final answer - 16'))
        self.assertFalse(scorers.format_ok('16'))

    def test_score_one(self):
        good = scorers.score_one('working ...\nAnswer: 16', 16)
        self.assertTrue(good['final_number_correct'])
        self.assertTrue(good['format_ok'])
        bad = scorers.score_one('Answer: 38', 16)
        self.assertFalse(bad['final_number_correct'])

    def test_summary_counts_over_all_items(self):
        records = [{'score': {'final_number_correct': True, 'format_ok': True}},
                   {'score': {'final_number_correct': False, 'format_ok': False}}]
        summary = scorers.summarise(records)
        self.assertEqual((summary['items'], summary['final_number_correct']), (2, 1))
        self.assertEqual(summary['final_number_accuracy'], 0.5)


class DatasetTests(unittest.TestCase):
    def write(self, text):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / 'd.jsonl'
        path.write_text(text)
        return path

    def test_loads_valid_rows(self):
        rows = dataset.load(self.write('{"id":"a","question":"q","answer":3}\n\n'))
        self.assertEqual(rows, [{'id': 'a', 'question': 'q', 'answer': 3}])

    def test_rejects_bad_rows(self):
        for text in ('{"id":"a","question":"q"}',
                     '{"id":"a","question":"q","answer":"3"}',
                     '{"id":"a","question":"","answer":3}',
                     '{"id":"a","question":"q","answer":3}\n{"id":"a","question":"r","answer":4}',
                     'not json'):
            with self.assertRaises(ValueError):
                dataset.load(self.write(text))

    def test_shipped_dataset_is_valid(self):
        rows = dataset.load(Path(__file__).resolve().parents[1] / 'data/arith-20.jsonl')
        self.assertEqual(len(rows), 20)


class RunTests(unittest.TestCase):
    def rows(self):
        return [{'id': 'a', 'question': 'What is 2+2?', 'answer': 4},
                {'id': 'b', 'question': 'What is 3+3?', 'answer': 6}]

    def test_run_records_prompt_output_and_score(self):
        seen = []

        def generate(prompt):
            seen.append(prompt)
            return 'Answer: 4' if '2+2' in prompt else 'Answer: 7'

        document = runmod.run(self.rows(), generate, model='stub', dataset_name='tiny')
        self.assertEqual(len(document['records']), 2)
        self.assertEqual(document['summary']['final_number_correct'], 1)
        self.assertIn('2+2', seen[0])
        self.assertEqual(document['dataset']['items'], 2)
        self.assertEqual(len(document['dataset']['sha256']), 64)

    def test_run_rejects_a_non_string_output(self):
        with self.assertRaises(ValueError):
            runmod.run(self.rows(), lambda prompt: None, model='stub')

    def test_save_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'run.json'
            document = runmod.run(self.rows(), lambda p: 'Answer: 4', model='stub')
            runmod.save(document, path)
            self.assertEqual(runmod.load(path)['model'], 'stub')


class DashboardTests(unittest.TestCase):
    def document(self, output='Answer: 4'):
        return runmod.run([{'id': 'a', 'question': 'What is <2+2>?', 'answer': 4}],
                          lambda prompt: output, model='stub/model',
                          settings={'backend': 'transformers'}, dataset_name='tiny')

    def test_page_shows_the_number_and_the_output(self):
        page = dashboard.render(self.document())
        self.assertIn('100.0%', page)
        self.assertIn('Answer: 4', page)
        self.assertIn('stub/model', page)

    def test_framing_comes_before_the_number(self):
        page = dashboard.render(self.document())
        self.assertLess(page.index('harness, not a leaderboard'),
                        page.index('% correct on'))
        self.assertIn('not a claim about model quality', page)

    def test_html_in_output_is_escaped(self):
        page = dashboard.render(self.document(output='<script>alert(1)</script> Answer: 9'))
        self.assertNotIn('<script>alert(1)</script>', page)
        self.assertIn('&lt;script&gt;', page)

    def test_no_javascript_in_the_page(self):
        page = dashboard.render(self.document())
        self.assertNotIn('<script', page.lower())


if __name__ == '__main__':
    unittest.main()
