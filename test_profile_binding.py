"""Operator-allowlisted routed profiles on one shared Vibe account: deny by default, distinct pools."""
import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import native_provider as native
from vibe_session_model import take_vibe_home


class RoutedBindingTest(unittest.TestCase):
    def setUp(self):
        from agent.secret_scope import reset_multiplex_context, set_multiplex_context
        from hermes_constants import hermes_home_key
        from hermes_scope import BoundSecrets, LOCAL_OWNER, LOCAL_TENANT, Scope, push_state
        self.addCleanup(reset_multiplex_context, set_multiplex_context(True))
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name).resolve()
        self.launch = str(root / 'launch')
        launch_patch = patch('hermes_constants.get_routing_process_hermes_home', return_value=Path(self.launch))
        launch_patch.start()
        self.addCleanup(launch_patch.stop)
        self.alpha = str(root / 'profiles' / 'alpha')
        self.beta = str(root / 'profiles' / 'beta')
        # One shared, owner-only Vibe account home used by every allowlisted profile.
        self.shared = root / 'shared-vibe-account'
        self.shared.mkdir()
        os.chmod(self.shared, 0o700)
        self.local = Scope(LOCAL_TENANT, self.alpha, LOCAL_OWNER)
        self.hosted = Scope('test-tenant', self.alpha, LOCAL_OWNER, owner=LOCAL_OWNER, can_administer=True)
        self.stamped = BoundSecrets({}, self.alpha)
        self.push_state = push_state
        self.BoundSecrets = BoundSecrets
        self.LOCAL_OWNER, self.LOCAL_TENANT, self.Scope = LOCAL_OWNER, LOCAL_TENANT, Scope
        self.key = hermes_home_key
        self.allow = [self.alpha]

    def configured(self, shared=None, allow=None):
        """Patch the launch-set config (what the operator put in the launch environment)."""
        shared_value = str(self.shared) if shared is None else (shared or None)
        allow_value = self.allow if allow is None else allow
        stack = ExitStack()
        stack.enter_context(patch.object(native, '_SHARED_HOME', shared_value))
        stack.enter_context(patch.object(native, '_ROUTED_HOMES',
                                         frozenset(self.key(h) for h in allow_value)))
        self.addCleanup(stack.close)
        return stack

    def routed(self, scope=None, home=None, secrets=None):
        return self.push_state(scope=self.local if scope is None else scope,
                               home=self.alpha if home is None else home,
                               secrets=self.stamped if secrets is None else secrets)

    # Positive ------------------------------------------------------------------

    def test_allowlisted_stamped_local_profile_uses_the_shared_home(self):
        self.configured()
        with self.routed():
            self.assertEqual(native._pool_binding(), (self.key(self.alpha), str(self.shared)))

    def test_launch_profile_keeps_its_own_account_unchanged(self):
        self.configured(allow=[])
        with self.push_state(scope=self.Scope(self.LOCAL_TENANT, self.launch, self.LOCAL_OWNER),
                             home=self.launch, secrets=self.BoundSecrets({}, None)):
            self.assertEqual(native._pool_binding(), (self.key(self.launch), None))

    # Deny by default / unauthorized ---------------------------------------------

    def test_routed_profile_is_refused_when_allowlist_is_empty(self):
        self.configured(allow=[])
        with self.routed():
            self.assertIsNone(native._pool_binding())

    def test_profile_not_on_allowlist_is_refused(self):
        self.configured(allow=[self.beta])
        with self.routed():
            self.assertIsNone(native._pool_binding())

    def test_missing_shared_home_refuses_even_for_allowlisted_profile(self):
        self.configured(shared='')
        with self.routed():
            self.assertIsNone(native._pool_binding())

    def test_shared_home_with_group_or_world_access_is_refused(self):
        os.chmod(self.shared, 0o755)
        self.configured()
        with self.routed():
            self.assertIsNone(native._pool_binding())

    def test_shared_home_through_symlink_is_refused(self):
        link = Path(self.tmp.name) / 'link-vibe'
        os.symlink(self.shared, link)
        self.configured(shared=str(link))
        with self.routed():
            self.assertIsNone(native._pool_binding())

    def test_missing_shared_directory_is_refused(self):
        self.configured(shared=str(self.shared / 'absent'))
        with self.routed():
            self.assertIsNone(native._pool_binding())

    # Hosted / conflicting / missing context ------------------------------------

    def test_hosted_scope_is_refused(self):
        self.configured()
        with self.routed(scope=self.hosted):
            self.assertIsNone(native._pool_binding())

    def test_foreign_scope_home_is_refused(self):
        self.configured()
        with self.push_state(scope=self.local, home=self.alpha, secrets=self.stamped):
            with self.push_state(scope=self.local, home=self.beta, secrets=self.stamped):
                self.assertIsNone(native._pool_binding())

    def test_unstamped_secrets_are_refused(self):
        self.configured()
        with self.routed(secrets=self.BoundSecrets({}, None)):
            self.assertIsNone(native._pool_binding())

    def test_secret_stamp_for_another_home_is_refused(self):
        self.configured()
        with self.routed(secrets=self.BoundSecrets({}, self.beta)):
            self.assertIsNone(native._pool_binding())

    def test_no_scope_is_refused(self):
        self.configured()
        with self.push_state(scope=None, home=self.alpha, secrets=None):
            self.assertIsNone(native._pool_binding())

    def test_launch_profile_without_secret_scope_is_refused(self):
        self.configured()
        with self.push_state(scope=self.Scope(self.LOCAL_TENANT, self.launch, self.LOCAL_OWNER),
                             home=self.launch, secrets=None):
            self.assertIsNone(native._pool_binding())

    # Shared account, distinct pools --------------------------------------------

    def test_two_profiles_share_one_account_but_never_one_pool(self):
        self.configured(allow=[self.alpha, self.beta])
        with self.routed():
            dev_home, dev_vibe = native._pool_binding()
        infra_scope = self.Scope(self.LOCAL_TENANT, self.beta, self.LOCAL_OWNER)
        with self.push_state(scope=infra_scope, home=self.beta, secrets=self.BoundSecrets({}, self.beta)):
            infra_home, infra_vibe = native._pool_binding()
        self.assertEqual(dev_vibe, infra_vibe)  # one shared account
        args = ('--hermes-native', '--vibe-home', dev_vibe)
        self.assertNotEqual(native.pool_key(dev_home, dev_vibe, 'cmd', args, '/w', 'm'),
                            native.pool_key(infra_home, infra_vibe, 'cmd', args, '/w', 'm'))

    def test_pool_key_separates_profile_account_command_args_model_and_workspace(self):
        base = native.pool_key('/p/dev', '/v/a', 'cmd', ('--hermes-native',), '/w', 'm')
        self.assertNotEqual(base, native.pool_key('/p/infra', '/v/a', 'cmd', ('--hermes-native',), '/w', 'm'))
        self.assertNotEqual(base, native.pool_key('/p/dev', '/v/b', 'cmd', ('--hermes-native',), '/w', 'm'))
        self.assertNotEqual(base, native.pool_key('/p/dev', None, 'cmd', ('--hermes-native',), '/w', 'm'))
        self.assertNotEqual(base, native.pool_key('/p/dev', '/v/a', 'other', ('--hermes-native',), '/w', 'm'))
        self.assertNotEqual(base, native.pool_key('/p/dev', '/v/a', 'cmd', ('--x',), '/w', 'm'))
        self.assertNotEqual(base, native.pool_key('/p/dev', '/v/a', 'cmd', ('--hermes-native',), '/x', 'm'))
        self.assertNotEqual(base, native.pool_key('/p/dev', '/v/a', 'cmd', ('--hermes-native',), '/w', 'n'))
        self.assertEqual(base, native.pool_key('/p/dev', '/v/a', 'cmd', ('--hermes-native',), '/w', 'm'))


class LaunchConfigTest(unittest.TestCase):
    def test_shared_home_must_be_absolute(self):
        self.assertIsNone(native.load_shared_vibe_home(''))
        self.assertIsNone(native.load_shared_vibe_home('relative/vibe'))
        self.assertEqual(native.load_shared_vibe_home('/abs/vibe'), '/abs/vibe')

    def test_allowlist_fails_closed_on_malformed_input(self):
        self.assertEqual(native.load_routed_profiles(''), frozenset())
        self.assertEqual(native.load_routed_profiles('{not json'), frozenset())
        self.assertEqual(native.load_routed_profiles('{"/a": "/b"}'), frozenset())  # object, not list
        self.assertEqual(native.load_routed_profiles('"/a"'), frozenset())

    def test_allowlist_rejects_mixed_invalid_entries_and_canonicalizes_valid_paths(self):
        from hermes_constants import hermes_home_key
        self.assertEqual(native.load_routed_profiles(json.dumps(['/abs/profiles/alpha', 'rel/alpha', 7])),
                         frozenset())
        self.assertEqual(native.load_routed_profiles(json.dumps(['/abs/profiles/alpha'])),
                         frozenset({hermes_home_key('/abs/profiles/alpha')}))

    def test_launcher_args_require_binding_and_reject_caller_selected_home(self):
        with self.assertRaises(RuntimeError):
            native.bound_launcher_args(('--hermes-native',), None)
        with self.assertRaises(RuntimeError):
            native.bound_launcher_args(('--vibe-home', '/other'), ('/p', '/v'))
        with self.assertRaises(RuntimeError):
            native.bound_launcher_args(('--vibe-home=/other',), ('/p', '/v'))
        self.assertEqual(native.bound_launcher_args(('--hermes-native',), ('/p', '/v')),
                         ('--hermes-native', '--vibe-home', '/v'))
        self.assertEqual(native.bound_launcher_args(('--hermes-native',), ('/p', None)),
                         ('--hermes-native',))


class ShimVibeHomeTest(unittest.TestCase):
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

    def test_relative_or_duplicate_vibe_home_fails(self):
        with self.assertRaises(SystemExit):
            take_vibe_home(['shim.py', '--vibe-home', 'relative'])
        with self.assertRaises(SystemExit):
            take_vibe_home(['shim.py', '--vibe-home', '/a', '--vibe-home', '/b'])


if __name__ == '__main__':
    unittest.main()
