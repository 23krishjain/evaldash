import json
import tempfile
import unittest
from pathlib import Path

from evaldash import baselines, dashboard, dataset, importers, run as runmod, scorers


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


class ChoiceTests(unittest.TestCase):
    def test_choice_from_output_prefers_the_answer_line(self):
        self.assertEqual(scorers.choice_from_output('B is tempting. Answer: C'), 'C')
        self.assertEqual(scorers.choice_from_output('Answer: (D)'), 'D')
        self.assertEqual(scorers.choice_from_output('no answer here'), None)
        self.assertEqual(scorers.choice_from_output('then A then B'), 'B')

    def test_score_choice(self):
        good = scorers.score_choice('Answer: B', 'B')
        self.assertTrue(good['choice_correct'])
        self.assertTrue(good['format_ok'])
        bad = scorers.score_choice('Answer: A', 'B')
        self.assertFalse(bad['choice_correct'])
        silent = scorers.score_choice('B', 'B')
        self.assertFalse(silent['format_ok'])

    def test_choice_summary_uses_choice_keys(self):
        records = [{'score': scorers.score_choice('Answer: A', 'A')},
                   {'score': scorers.score_choice('Answer: A', 'B')}]
        summary = scorers.summarise(records, 'choice')
        self.assertEqual((summary['task'], summary['correct'], summary['items']), ('choice', 1, 2))
        self.assertEqual(summary['accuracy'], 0.5)

    def test_choice_dataset_validates_letters(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / 'c.jsonl'
        good = {'id': 'a', 'question': 'pick one', 'options': ['x', 'y'], 'answer': 'b'}
        path.write_text(json.dumps(good) + '\n')
        rows = dataset.load(path)
        self.assertEqual((rows[0]['options'], rows[0]['answer']), (['x', 'y'], 'B'))
        self.assertEqual(dataset.task_of(rows), 'choice')

        for broken in ({'answer': 'C'}, {'answer': 1}, {'options': ['only one'], 'answer': 'A'},
                       {'options': ['x', ''], 'answer': 'A'}):
            row = dict(good, **broken)
            path.write_text(json.dumps(row) + '\n')
            with self.assertRaises(ValueError):
                dataset.load(path)

    def test_a_mixed_dataset_is_rejected(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / 'm.jsonl'
        path.write_text(json.dumps({'id': 'a', 'question': 'q', 'answer': 3}) + '\n' +
                        json.dumps({'id': 'b', 'question': 'q', 'options': ['x', 'y'],
                                    'answer': 'A'}) + '\n')
        with self.assertRaises(ValueError):
            dataset.load(path)

    def test_choice_prompt_lists_lettered_options(self):
        prompt = runmod.build_prompt('pick', ['first', 'second'])
        self.assertIn('A. first', prompt)
        self.assertIn('B. second', prompt)
        self.assertIn('Answer: <letter>', prompt)

    def test_terse_style_demands_one_line(self):
        prompt = runmod.build_prompt('pick', ['first', 'second'], style='terse')
        self.assertIn('nothing else', prompt)
        self.assertIn('A. first', prompt)
        self.assertEqual(runmod.prompt_template('choice', 'terse'),
                         runmod.CHOICE_PROMPT_TERSE)
        self.assertEqual(runmod.prompt_template('number'), runmod.PROMPT)
        with self.assertRaises(ValueError):
            runmod.prompt_template('choice', 'shouty')

    def test_a_terse_run_records_the_prompt_it_used(self):
        rows = [{'id': 'a', 'question': 'pick', 'options': ['x', 'y'], 'answer': 'B'}]
        document = runmod.run(rows, lambda prompt: 'Answer: B', model='stub',
                              dataset_name='tiny', prompt_style='terse')
        self.assertEqual(document['prompt_template'], runmod.CHOICE_PROMPT_TERSE)
        self.assertIn('nothing else', document['records'][0]['prompt'])

    def test_choice_run_records_options_and_letters(self):
        rows = [{'id': 'a', 'question': 'pick', 'options': ['x', 'y'], 'answer': 'B'}]
        document = runmod.run(rows, lambda prompt: 'Answer: B', model='stub',
                              dataset_name='tiny')
        self.assertEqual(document['task'], 'choice')
        self.assertEqual(document['records'][0]['gold'], 'B')
        self.assertEqual(document['records'][0]['options'], ['x', 'y'])
        self.assertEqual(document['summary']['correct'], 1)

    def test_choice_page_shows_the_options(self):
        rows = [{'id': 'a', 'question': 'pick', 'options': ['x', 'y'], 'answer': 'B'}]
        page = dashboard.render(runmod.run(rows, lambda prompt: 'Answer: A',
                                           model='stub', dataset_name='tiny'))
        self.assertIn('<li>x</li>', page)
        self.assertIn('chose the right option', page)
        self.assertIn('harness, not a leaderboard', page)


class MmluImportTests(unittest.TestCase):
    def source(self, count=3):
        rows = [{'row': {'question': 'q%d?' % i, 'choices': ['a', 'b', 'c', 'd'],
                         'answer': i % 4}} for i in range(count)]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / 'rows.json'
        path.write_text(json.dumps({'rows': rows}))
        return path

    def test_maps_index_to_letter_and_is_repeatable(self):
        path = self.source(6)
        first = importers.from_mmlu(path, 3)
        self.assertEqual(first, importers.from_mmlu(path, 3))
        self.assertEqual(len(first), 3)
        for row in first:
            self.assertEqual(len(row['options']), 4)
            self.assertIn(row['answer'], 'ABCD')

    def test_rejects_a_bad_answer_index(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / 'rows.json'
        path.write_text(json.dumps({'rows': [{'row': {'question': 'q', 'choices': ['a', 'b'],
                                                      'answer': 5}}]}))
        with self.assertRaises(ValueError):
            importers.from_mmlu(path, 1)

    def test_shipped_mmlu_subset_is_valid(self):
        root = Path(__file__).resolve().parents[1]
        rows = dataset.load(root / 'data/mmlu-hs-math-100.jsonl')
        self.assertEqual(len(rows), 100)
        self.assertEqual(dataset.task_of(rows), 'choice')


class BaselineTests(unittest.TestCase):
    def rows(self, count=3):
        return [{'id': 'i%d' % i, 'question': 'A bag has %d sweets and 2 are eaten.' % (i + 5),
                 'answer': 7} for i in range(count)]

    def test_first_choice_picks_a(self):
        generate, _ = baselines.get('first-choice')
        self.assertEqual(generate('anything'), 'Answer: A')

    def test_zero_always_answers_zero_in_format(self):
        generate, settings = baselines.get('zero')
        self.assertEqual(generate('anything'), 'Answer: 0')
        self.assertEqual(settings['backend'], 'baseline')

    def test_last_number_copies_the_last_number_in_the_question(self):
        generate, _ = baselines.get('last-number')
        self.assertEqual(generate(runmod.build_prompt('A bag has 12 sweets, 3 eaten, 1 gift.')),
                         'Answer: 1')
        self.assertEqual(generate(runmod.build_prompt('no digits here')), 'Answer: 0')

    def test_unknown_baseline_is_rejected(self):
        with self.assertRaises(ValueError):
            baselines.get('oracle')

    def test_a_baseline_run_records_and_scores(self):
        generate, settings = baselines.get('zero')
        document = runmod.run(self.rows(), generate, model='baseline:zero',
                              settings=settings, dataset_name='tiny')
        self.assertEqual(document['summary']['items'], 3)
        self.assertEqual(document['summary']['format_rate'], 1.0)
        self.assertEqual(document['records'][0]['output'], 'Answer: 0')


class TimingTests(unittest.TestCase):
    def rows(self, count=3):
        return [{'id': 'i%d' % i, 'question': 'q%d' % i, 'answer': i} for i in range(count)]

    def timed(self, seconds):
        def generate(prompt):
            generate.last_seconds = seconds
            return 'Answer: 0'
        return generate

    def test_each_record_keeps_its_own_time(self):
        document = runmod.run(self.rows(), self.timed(0.5), model='stub', dataset_name='tiny')
        self.assertEqual([record['seconds'] for record in document['records']], [0.5, 0.5, 0.5])
        self.assertEqual(document['settings']['mean_seconds_per_item'], 0.5)

    def test_a_generator_without_timings_records_none(self):
        document = runmod.run(self.rows(), lambda prompt: 'Answer: 0', model='stub',
                              dataset_name='tiny')
        self.assertNotIn('seconds', document['records'][0])
        self.assertNotIn('mean_seconds_per_item', document['settings'])

    def test_the_mean_covers_records_from_before_a_resume(self):
        rows = self.rows(4)
        first = self.timed(1.0)
        saved = []
        calls = {'n': 0}

        def flaky(prompt):
            calls['n'] += 1
            if calls['n'] > 2:
                raise RuntimeError('interrupted')
            flaky.last_seconds = 1.0
            return 'Answer: 0'

        with self.assertRaises(RuntimeError):
            runmod.run(rows, flaky, model='stub', dataset_name='tiny',
                       on_records=lambda records: saved.append(list(records)))
        partial = runmod.document(rows, saved[-1], model='stub', dataset_name='tiny')
        finished = runmod.resume(partial, rows, self.timed(2.0))
        self.assertEqual(finished['settings']['mean_seconds_per_item'], 1.5)


class ResumeTests(unittest.TestCase):
    def rows(self, count=4):
        return [{'id': 'i%d' % i, 'question': 'question %d' % i, 'answer': i} for i in range(count)]

    def test_partial_run_resumes_to_the_same_document(self):
        rows = self.rows()
        calls = {'n': 0}

        def flaky(prompt):
            calls['n'] += 1
            if calls['n'] > 2:
                raise RuntimeError('interrupted')
            return 'Answer: 0'

        saved = []
        with self.assertRaises(RuntimeError):
            runmod.run(rows, flaky, model='stub', dataset_name='tiny',
                       on_records=lambda records: saved.append(list(records)))
        self.assertEqual(len(saved), 2)
        partial = runmod.document(rows, saved[-1], model='stub', dataset_name='tiny')

        finished = runmod.resume(partial, rows, lambda prompt: 'Answer: 0')
        complete = runmod.run(rows, lambda prompt: 'Answer: 0', model='stub', dataset_name='tiny')
        self.assertEqual(finished['records'], complete['records'])
        self.assertEqual(finished['summary'], complete['summary'])
        self.assertEqual([record['id'] for record in finished['records']],
                         ['i0', 'i1', 'i2', 'i3'])

    def test_resume_rejects_records_outside_the_dataset(self):
        rows = self.rows(2)
        partial = runmod.document(rows, [{'id': 'zzz', 'question': 'q', 'prompt': 'p',
                                          'gold': 1, 'output': 'Answer: 1',
                                          'score': scorers.score_one('Answer: 1', 1)}],
                                  model='stub', dataset_name='tiny')
        with self.assertRaises(ValueError):
            runmod.resume(partial, rows, lambda prompt: 'Answer: 0')


class Gsm8kImportTests(unittest.TestCase):
    def source(self, count=4):
        rows = []
        for index in range(count):
            rows.append(json.dumps({
                'question': 'question %d?' % index,
                'answer': 'working\n#### %d' % (index + 7)}))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / 'test.jsonl'
        path.write_text('\n'.join(rows) + '\n')
        return path

    def test_final_number_after_hashes(self):
        self.assertEqual(importers.parse_gsm8k_answer('a\nb\n#### 18'), 18)
        self.assertEqual(importers.parse_gsm8k_answer('#### 1,284'), 1284)
        with self.assertRaises(ValueError):
            importers.parse_gsm8k_answer('no final line')
        with self.assertRaises(ValueError):
            importers.parse_gsm8k_answer('#### 3/4')

    def test_selection_is_by_content_hash_and_repeatable(self):
        path = self.source(6)
        first = importers.from_gsm8k(path, 3)
        second = importers.from_gsm8k(path, 3)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 3)
        self.assertEqual([row['id'] for row in first],
                         ['gsm8k-test-01', 'gsm8k-test-02', 'gsm8k-test-03'])
        self.assertTrue(all(isinstance(row['answer'], int) for row in first))

    def test_asks_for_more_than_the_file_holds(self):
        with self.assertRaises(ValueError):
            importers.from_gsm8k(self.source(2), 5)

    def test_shipped_subset_matches_its_provenance(self):
        root = Path(__file__).resolve().parents[1]
        rows = dataset.load(root / 'data/gsm8k-test-20.jsonl')
        facts = json.loads((root / 'data/gsm8k-test-20.provenance.json').read_text())
        self.assertEqual(len(rows), 20)
        self.assertEqual(facts['subset_items'], 20)
        self.assertIn('sha256(question)', facts['selection'])


class IndexTests(unittest.TestCase):
    def document(self, model='stub/model'):
        return runmod.run([{'id': 'a', 'question': 'What is 2+2?', 'answer': 4}],
                          lambda prompt: 'Answer: 4', model=model,
                          settings={'mean_seconds_per_item': 1.5},
                          dataset_name='data/tiny.jsonl')

    def test_index_puts_the_framing_before_the_table(self):
        page = dashboard.render_index([('tiny', self.document())])
        self.assertLess(page.index('harness, not a leaderboard'), page.index('<table'))

    def test_index_links_each_run_page(self):
        page = dashboard.render_index([('tiny', self.document())])
        self.assertIn('run-tiny.html', page)
        self.assertIn('1/1 (100.0%)', page)

    def test_a_partial_run_is_marked_and_sorted_last(self):
        whole = self.document('stub/whole')
        part = dict(self.document('stub/part'), complete=False)
        page = dashboard.render_index([('part', part), ('whole', whole)])
        self.assertIn('incomplete', page)
        self.assertLess(page.index('stub/whole'), page.index('stub/part'))

    def test_write_site_writes_one_page_per_run(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        runs = []
        for slug in ('one', 'two'):
            path = Path(tmp.name) / (slug + '.json')
            runmod.save(self.document(), path)
            runs.append(path)
        out = Path(tmp.name) / 'docs'
        written = dashboard.write_site(runs, out)
        names = sorted(path.name for path in written)
        self.assertEqual(names, ['index.html', 'run-one.html', 'run-two.html'])
        self.assertTrue(all(path.exists() for path in written))

    def test_write_site_drops_a_page_for_a_withdrawn_run(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        run = Path(tmp.name) / 'one.json'
        runmod.save(self.document(), run)
        out = Path(tmp.name) / 'docs'
        dashboard.write_site([run], out)
        stale = out / 'run-gone.html'
        stale.write_text('old page')
        dashboard.write_site([run], out)
        self.assertFalse(stale.exists())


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
