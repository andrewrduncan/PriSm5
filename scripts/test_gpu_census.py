import importlib.util
from pathlib import Path
import unittest
import tempfile

spec = importlib.util.spec_from_file_location('census', Path(__file__).with_name('gpu-census.py'))
census = importlib.util.module_from_spec(spec)
spec.loader.exec_module(census)


class CensusTests(unittest.TestCase):
    def test_control_binding_rejects_other_process_or_home(self):
        binding_spec = importlib.util.spec_from_file_location('window', Path(__file__).with_name('gpu-census-window.py'))
        binding = importlib.util.module_from_spec(binding_spec)
        binding_spec.loader.exec_module(binding)
        home, owner = Path('/owned/test-home'), Path('/owned/run')
        control = owner / 'runner.ctl'
        argv = ['prism5', '--control', str(control)]
        binding.check_binding(argv, str(home), home, control, owner)
        for bad_argv, actual_home, selected in [
            (['prism5'], str(home), control),
            (argv + ['--control', str(control)], str(home), control),
            (argv, '/other/home', control),
            (argv, str(home), owner / 'other.ctl'),
        ]:
            with self.assertRaises(ValueError):
                binding.check_binding(bad_argv, actual_home, home, selected, owner)

    def test_telemetry_preserves_missing_sensors_and_thread_cpu_fields(self):
        telemetry_spec = importlib.util.spec_from_file_location('telemetry', Path(__file__).with_name('gpu-census-telemetry.py'))
        telemetry = importlib.util.module_from_spec(telemetry_spec)
        telemetry_spec.loader.exec_module(telemetry)
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary:
            root = Path(temporary)
            task = root / 'process/task/123'
            task.mkdir(parents=True)
            (task / 'comm').write_text('gpu worker (1)\n')
            fields = ['0'] * 20
            fields[11:13] = ['47', '19']
            (task / 'stat').write_text('123 (gpu worker (1)) ' + ' '.join(fields))
            result = telemetry.sample(root / 'missing-device', root / 'process')
            self.assertIsNone(result['gpu']['gpu_busy_percent'])
            self.assertEqual(result['threads'][0]['utime_ticks'], 47)
            self.assertEqual(result['threads'][0]['stime_ticks'], 19)

    def test_mixed_shader_groups_and_queue_overlap(self):
        data = {'traceEvents': [
            {'ph': 'M', 'tid': 1, 'args': {'name': 'GPU segments'}},
            {'ph': 'M', 'tid': 2, 'args': {'name': 'flips'}},
            {'ph': 'X', 'tid': 1, 'ts': 0, 'dur': 2000, 'name': 'gpu-gfx: cs 0x1 + cs 0x2 (10 commands)'},
            {'ph': 'X', 'tid': 1, 'ts': 1000, 'dur': 2000, 'name': 'gpu-acb0x20: cs 0x3 (1 commands)'},
            {'ph': 'i', 'tid': 2, 'ts': 0}, {'ph': 'i', 'tid': 2, 'ts': 4000}]}
        result = census.summarize(data)
        self.assertEqual(result['gpu_segment_union_ms'], 3)
        self.assertEqual(len(result['top20_pass_groups']), 2)
        self.assertIn('cs 0x1 + cs 0x2', result['top20_pass_groups'][1]['group'])
        self.assertEqual(sum(r['total_ms'] for r in result['top20_pass_groups']), 4)

    def test_old_batch_trace_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'no GPU segments'):
            census.summarize({'traceEvents': []})

    def test_shader_counts_do_not_determine_rank(self):
        text = ('gpu time by barrier segment (DS_PROFILE_GPU_STAMPS=seg): 25 ms with commands\n'
                '      cs 0x1: 5 ms, 9000 commands, 0.6 us each; code abc\n'
                '      draws 0x2: 20 ms, 2 commands, 10000.0 us each; code def\n'
                '      segments without commands: barriers only 8 ms\n'
                '      cs 0x3: 999 ms, 1 commands, 999000.0 us each\n')
        rows = census.segment_shaders(text)
        self.assertEqual([r['address'] for r in rows], ['0x2', '0x1'])
        self.assertEqual(rows[0]['code_hash'], 'def')


if __name__ == '__main__':
    unittest.main()
