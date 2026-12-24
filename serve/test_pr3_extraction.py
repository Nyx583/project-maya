"""Scope checks for residency on top of the clean helper/monitor boundary."""
import ast
from pathlib import Path
import unittest
from unittest import mock

from serve import server
from serve import test_models as fixtures

ROOT = Path(__file__).resolve().parents[1]


class ExtractionScope(unittest.TestCase):
    def test_python_conflicts_resolved_with_prompt_retention_scoped_to_server(self):
        for name in ('maya.py', 'serve/server.py', 'serve/model_api.py'):
            text = (ROOT / name).read_text()
            with self.subTest(path=name):
                self.assertNotIn('<<<<<<<', text)
                ast.parse(text)
                self.assertNotIn('glimmer', text.lower())
                if name != 'serve/server.py':
                    self.assertNotIn('prompt_excerpt', text)
                    self.assertNotIn('def request_prompt', text)

    def test_dashboard_keeps_helper_and_on_demand_prompt_ui(self):
        for name in ('server.js', 'monitor.js', 'monitor.css'):
            text = (ROOT / 'serve/web' / name).read_text()
            with self.subTest(path=name):
                self.assertNotIn('<<<<<<<', text)
        self.assertIn('helper', (ROOT / 'serve/web/monitor.js').read_text())
        self.assertIn('loadRequestPrompt', (ROOT / 'serve/web/server.js').read_text())
        self.assertIn('promptButton', (ROOT / 'serve/web/monitor.js').read_text())


class DefaultBehavior(unittest.TestCase):
    def test_residency_is_an_explicit_opt_in(self):
        import os
        from unittest import mock
        from serve import server
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(server.model_switching_enabled({}))
            for value in ('0', 'false', 'off', 'no', ''):
                self.assertFalse(server.model_switching_enabled({'env': {'MAYA_MODEL_SWITCHING': value}}))
            self.assertTrue(server.model_switching_enabled({'env': {'MAYA_MODEL_SWITCHING': '1'}}))

    def test_removed_residency_flag_is_not_an_opt_in_alias(self):
        import os
        from unittest import mock
        from serve import server
        with mock.patch.dict(os.environ, {'MAYA_RESIDENCY': '1'}, clear=True):
            self.assertFalse(server.model_switching_enabled({}))
            self.assertFalse(server.model_switching_enabled({'env': {'MAYA_RESIDENCY': '1'}}))
            self.assertFalse(server.model_switching_enabled(
                {'env': {'MAYA_RESIDENCY': '1', 'MAYA_MODEL_SWITCHING': '0'}}))
        with mock.patch.dict(os.environ, {'MAYA_MODEL_SWITCHING': '1'}, clear=True):
            self.assertTrue(server.model_switching_enabled({}))
            self.assertFalse(server.model_switching_enabled({'env': {'MAYA_MODEL_SWITCHING': '0'}}))

    def test_disabled_activation_keeps_explicit_default(self):
        import maya
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {'LISTEN_FDS': '1', 'LISTEN_PID': str(os.getpid()),
                                        'MAYA_MODEL_SWITCHING': '0'}), \
                mock.patch('maya.read_json', return_value={}), \
                mock.patch('serve.models.current_config', return_value=Path('maya-other.json')):
            self.assertEqual(maya.service_config(Path('maya-default.json')), Path('maya-default.json'))


class ConflictInteractions(fixtures.Served):
    def setUp(self):
        import os
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop('MAYA_MONITOR_PROMPTS', None)
        with mock.patch.object(server.Service, 'start_telemetry'):
            super().setUp()

    def test_default_switch_keeps_legacy_restart_handoff(self):
        import os
        from serve import models
        with mock.patch.dict(os.environ, {'MAYA_RESTART_ON_UPDATE': '1'}), \
                mock.patch.object(self.svc, '_restart_for_models'), \
                mock.patch('threading.Thread'):
            out = self.svc.switch_model(self.other.name)
        self.assertTrue(out['restarts'])
        import json
        note = json.loads((self.d / models.SWITCH_FILE).read_text())
        self.assertEqual((note['why'], Path(note['config'])), ('switch', self.other))
        self.assertIsNone(self.svc.residency)

    def test_default_openai_model_remains_advisory(self):
        status, out = self.req('POST', '/v1/chat/completions', {
            'model': self.other.stem, 'messages': [{'role': 'user', 'content': 'hello'}]})
        self.assertEqual((status, out['model']), (200, self.svc.model))
        self.assertEqual(self.svc.config_path, str(self.cfg))

    def test_warm_swap_replaces_helper_metadata_and_drops_old_prompt_memo(self):
        import copy
        from serve import server
        self.svc.enable_residency(server.argparse.Namespace(engine='mock', gpu=None, fit_max_tokens=False,
                                                           idle_unload=None, script=None))
        self.svc.rhelper_extra_nv = [3]
        self.svc._prompt_memo = object()
        fresh = copy.copy(self.svc)
        fresh.rhelper_extra_nv = [7]
        fresh.config_path = str(self.other)
        fresh.model = 'fresh'
        with mock.patch.object(server, 'build_runtime', return_value=fresh):
            self.svc.swap_engine(self.other.name)
        self.assertEqual(self.svc.rhelper_extra_nv, [7])
        self.assertFalse(hasattr(self.svc, '_prompt_memo'))
        del fresh.rhelper_extra_nv
        with mock.patch.object(server, 'build_runtime', return_value=fresh):
            self.svc.swap_engine(self.cfg.name)
        self.assertIsNone(self.svc.rhelper_extra_nv)

    def test_request_history_keeps_switch_metadata_not_decoded_prompt(self):
        self.svc.enable_residency(server.argparse.Namespace(engine='mock', gpu=None, fit_max_tokens=False,
                                                           idle_unload=None, script=None))
        status, out = self.req('POST', '/v1/chat/completions', {
            'messages': [{'role': 'user', 'content': 'hello'}]})
        self.assertEqual(status, 200, out)
        row = self.req('GET', '/metrics')[1]['requests'][0]
        self.assertEqual(row['model'], self.svc.model)
        self.assertIn('switch_s', row)
        self.assertNotIn('prompt', row)
        self.assertNotIn('prompt_excerpt', row)
        self.assertEqual(self.req('GET', f"/metrics/requests/{row['id']}")[0], 404)
        self.assertFalse(self.svc.monitor_prompts)
        self.assertNotIn('prompt', self.svc.history[-1])
        with mock.patch.object(self.svc.tok, 'decode', side_effect=AssertionError('must not decode')) as decode:
            self.assertIsNone(self.svc._prompt_excerpt([1, 2, 3]))
            decode.assert_not_called()
        # Authentication is not consent: even a valid key cannot enable retention.
        self.svc.api_key = 'privacy-test'
        path = f"/metrics/requests/{row['id']}"
        self.assertEqual(self.req('GET', path)[0], 401)
        self.assertEqual(self.req('GET', path, headers={'Authorization': 'Bearer privacy-test'})[0], 404)


if __name__ == '__main__':
    unittest.main()