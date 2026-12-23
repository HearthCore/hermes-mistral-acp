"""Operator-bound routed profiles: opt-in only, dedicated Vibe home, distinct warm-pool identity."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import native_provider as native
from vibe_session_model import take_vibe_home


class BindingTest(unittest.TestCase):
    def setUp(self):
        from agent.secret_scope import reset_multiplex_context, set_multiplex_context
        from hermes_constants import hermes_home_key
        from hermes_scope import BoundSecrets, LOCAL_OWNER, LOCAL_TENANT, Scope, push_state
        self.addCleanup(reset_multiplex_context, set_multiplex_context(True))
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name).resolve()
        # Pin the launch home so the suite behaves the same inside any profile's process.
        self.launch = str(root / 'launch')
        launch_patch = patch('hermes_constants.get_routing_process_hermes_home',
                             return_value=Path(self.launch))
        launch_patch.start()
        self.addCleanup(launch_patch.stop)
        self.developer = str(root / 'profiles' / 'developer')
        self.infra = str(root / 'profiles' / 'infra-intern')
        self.dev_vibe = root / 'vibe-developer'
        self.infra_vibe = root / 'vibe-infra'
        for path in (self.dev_vibe, self.infra_vibe):
            path.mkdir()
            os.chmod(path, 0o700)
        self.hosted = Scope('test-tenant', self.developer, LOCAL_OWNER, owner=LOCAL_OWNER, can_administer=True)
        self.local = Scope(LOCAL_TENANT, self.developer, LOCAL_OWNER)
        self.stamped = BoundSecrets({}, self.developer)
        self.push_state = push_state
        self.hermes_key = hermes_home_key
        self.bindings = {hermes_home_key(self.developer): str(self.dev_vibe)}

    def bound(self, bindings=None):
        return patch.object(native, '_BINDINGS', self.bindings if bindings is None else bindings)

    def routed(self, scope=None, home=None, secrets=None):
        return self.push_state(scope=self.local if scope is None else scope,
                               home=self.developer if home is None else home,
                               secrets=self.stamped if secrets is None else secrets)

    # Positive opt-in ---------------------------------------------------------

    def test_bound_stamped_local_profile_gets_its_dedicated_home(self):
        with self.bound(), self.routed():
            self.assertEqual(native._pool_binding(), (self.hermes_key(self.developer), str(self.dev_vibe)))

    def test_launch_profile_keeps_its_own_account_without_bindings(self):
        from hermes_scope import BoundSecrets, LOCAL_OWNER, LOCAL_TENANT, Scope
        launch_scope = Scope(LOCAL_TENANT, self.launch, LOCAL_OWNER)
        with self.bound({}), self.push_state(scope=launch_scope, home=self.launch,
                                             secrets=BoundSecrets({}, None)):
            self.assertEqual(native._pool_binding(), (self.hermes_key(self.launch), None))

    def test_launch_profile_without_secret_scope_is_refused(self):
        with self.bound({}), self.push_state(scope=self.local, home=self.launch, secrets=None):
            self.assertIsNone(native._pool_binding())

    # Negative: default, foreign, hosted, unbound, mismatch, cross-pool --------

    def test_default_without_bindings_is_refused(self):
        with self.bound({}), self.routed():
            self.assertIsNone(native._pool_binding())

    def test_foreign_scope_home_is_refused(self):
        infra = self.infra
        with self.bound(), self.push_state(scope=self.local, home=self.developer,
                                           secrets=self.stamped):
            with self.push_state(scope=self.local, home=infra, secrets=self.stamped):
                self.assertIsNone(native._pool_binding())

    def test_hosted_scope_is_refused(self):
        with self.bound(), self.routed(scope=self.hosted):
            self.assertIsNone(native._pool_binding())

    def test_unstamped_secrets_are_refused(self):
        from hermes_scope import BoundSecrets
        with self.bound(), self.routed(secrets=BoundSecrets({}, None)):
            self.assertIsNone(native._pool_binding())

    def test_secret_stamp_for_another_home_is_refused(self):
        from hermes_scope import BoundSecrets
        with self.bound(), self.routed(secrets=BoundSecrets({}, self.infra)):
            self.assertIsNone(native._pool_binding())

    def test_no_scope_is_refused(self):
        with self.bound(), self.push_state(scope=None, home=self.developer, secrets=None):
            self.assertIsNone(native._pool_binding())

    def test_binding_to_launch_account_is_refused(self):
        launch_account = Path.home() / '.vibe'
        with self.bound({self.hermes_key(self.developer): str(launch_account)}), self.routed():
            self.assertIsNone(native._pool_binding())

    def test_binding_with_group_or_world_access_is_refused(self):
        os.chmod(self.dev_vibe, 0o755)
        with self.bound(), self.routed():
            self.assertIsNone(native._pool_binding())

    def test_binding_through_symlink_is_refused(self):
        link = Path(self.tmp.name) / 'link-vibe'
        os.symlink(self.dev_vibe, link)
        with self.bound({self.hermes_key(self.developer): str(link)}), self.routed():
            self.assertIsNone(native._pool_binding())

    def test_missing_binding_directory_is_refused(self):
        with self.bound({self.hermes_key(self.developer): str(self.dev_vibe / 'absent')}), self.routed():
            self.assertIsNone(native._pool_binding())

    def test_binding_is_per_profile_no_cross_pool(self):
        bindings = {self.hermes_key(self.developer): str(self.dev_vibe)}
        from hermes_scope import BoundSecrets
        with self.bound(bindings), self.push_state(scope=self.local, home=self.infra,
                                                   secrets=BoundSecrets({}, self.infra)):
            self.assertIsNone(native._pool_binding())

    # Parsing and pool identity -----------------------------------------------

    def test_bindings_parse_fails_closed(self):
        self.assertEqual(native.load_profile_bindings(''), {})
        self.assertEqual(native.load_profile_bindings('{not json'), {})
        self.assertEqual(native.load_profile_bindings('["list"]'), {})
        self.assertEqual(native.load_profile_bindings('{"relative": "/abs"}'), {})

    def test_bindings_parse_valid_entry(self):
        raw = '{"%s": "%s"}' % (self.developer, self.dev_vibe)
        self.assertEqual(native.load_profile_bindings(raw), {self.hermes_key(self.developer): str(self.dev_vibe)})

    def test_pool_key_separates_profile_account_model_and_workspace(self):
        base = native.pool_key('/p/dev', '/v/a', 'cmd', ('--hermes-native',), '/w', 'm')
        self.assertNotEqual(base, native.pool_key('/p/infra', '/v/a', 'cmd', ('--hermes-native',), '/w', 'm'))
        self.assertNotEqual(base, native.pool_key('/p/dev', '/v/b', 'cmd', ('--hermes-native',), '/w', 'm'))
        self.assertNotEqual(base, native.pool_key('/p/dev', None, 'cmd', ('--hermes-native',), '/w', 'm'))
        self.assertNotEqual(base, native.pool_key('/p/dev', '/v/a', 'cmd', ('--hermes-native',), '/x', 'm'))
        self.assertNotEqual(base, native.pool_key('/p/dev', '/v/a', 'cmd', ('--hermes-native',), '/w', 'n'))
        self.assertEqual(base, native.pool_key('/p/dev', '/v/a', 'cmd', ('--hermes-native',), '/w', 'm'))


class ShimArgumentTest(unittest.TestCase):
    def test_vibe_home_pair_is_consumed_and_path_returned(self):
        argv = ['shim.py', '--hermes-native', '--vibe-home', '/tmp/v home', 'acp']
        self.assertEqual(take_vibe_home(argv), '/tmp/v home')
        self.assertEqual(argv, ['shim.py', '--hermes-native', 'acp'])

    def test_absent_vibe_home_is_none(self):
        argv = ['shim.py', 'acp']
        self.assertIsNone(take_vibe_home(argv))
        self.assertEqual(argv, ['shim.py', 'acp'])

    def test_dangling_vibe_home_flag_fails(self):
        with self.assertRaises(SystemExit):
            take_vibe_home(['shim.py', '--vibe-home'])


if __name__ == '__main__':
    unittest.main()
