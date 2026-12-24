import json
import os
import tempfile
import unittest
from unittest import mock

import vibe_model_catalog as catalog


def row(id, name=None, **caps):
    return {'id': id, 'name': name or id, 'max_context_length': 1000,
            'capabilities': {'completion_chat': True, 'function_calling': True, **caps}}


class SelectChatModelsTest(unittest.TestCase):
    def test_aliases_collapse_to_the_id_matching_the_model_name(self):
        raw = [row('mistral-5-0-flash', 'mistral-5-flash'), row('mistral-5-flash', 'mistral-5-flash'),
               row('glm-5-latest', 'zai-glm-5-3'), row('zai-glm-5', 'zai-glm-5-3'), row('zai-glm-5-3')]
        self.assertEqual([m['id'] for m in catalog.select_chat_models(raw)], ['mistral-5-flash', 'zai-glm-5-3'])

    def test_group_without_a_matching_id_keeps_the_shortest(self):
        raw = [row('mistral-vibe-cli-with-tools', 'mistral-medium-latest'), row('mistral-medium', 'mistral-medium-latest')]
        self.assertEqual(catalog.select_chat_models(raw)[0]['id'], 'mistral-medium')

    def test_non_agentic_and_deprecated_rows_are_dropped(self):
        raw = [row('voxtral-small-latest', audio=True), row('ocr', ocr=True), row('old', ),
               {'id': 'embed', 'capabilities': {'embedding': True}},
               {'id': 'chat-only', 'capabilities': {'completion_chat': True}}]
        raw[2]['deprecation'] = '2026-01-01'
        self.assertEqual(catalog.select_chat_models(raw), [])

    def test_capabilities_are_carried(self):
        (model,) = catalog.select_chat_models([row('m', vision=True, reasoning=True)])
        self.assertEqual((model['context'], model['vision'], model['reasoning']), (1000, True, True))


class CacheTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = mock.patch.dict(os.environ, {'XDG_CACHE_HOME': tmp.name})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_stale_cache_is_ignored_with_a_max_age_but_still_readable_offline(self):
        catalog._write_cache([{'id': 'a'}])
        data = json.loads(catalog.cache_path().read_text())
        data['fetched_at'] -= 3600
        catalog.cache_path().write_text(json.dumps(data))
        self.assertIsNone(catalog.read_cache(catalog.TTL_SECONDS))
        self.assertEqual(catalog.read_cache(), [{'id': 'a'}])

    def test_failed_fetch_falls_back_to_the_stale_cache(self):
        catalog._write_cache([{'id': 'a'}])
        data = json.loads(catalog.cache_path().read_text())
        data['fetched_at'] -= 3600
        catalog.cache_path().write_text(json.dumps(data))
        with mock.patch.object(catalog.urllib.request, 'urlopen', side_effect=OSError):
            self.assertEqual(catalog.refresh('https://x/v1', 'key'), [{'id': 'a'}])

    def test_no_key_means_no_request(self):
        with mock.patch.object(catalog.urllib.request, 'urlopen') as opened:
            self.assertIsNone(catalog.refresh('https://x/v1', None))
        opened.assert_not_called()


if __name__ == '__main__':
    unittest.main()
