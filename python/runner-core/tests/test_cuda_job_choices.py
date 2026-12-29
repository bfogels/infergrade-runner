import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
from contextlib import ExitStack
import copy
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

from infergrade import cuda_device_policy as policy, cuda_job_choices as choices
from infergrade.models import RunRequest
from infergrade.native_cuda_devices import Device, environment_kwargs

A = 'GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa'
B = 'GPU-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb'
DEVICES = (Device(A, 0, 'pci-a', 'Card A', 16384), Device(B, 1, 'pci-b', 'Card B', 24576))


class CudaJobChoicesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name) / 'config'
        patcher = mock.patch.dict(os.environ, {'INFERGRADE_CONFIG_DIR': str(self.directory)})
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch('infergrade.cuda_device_policy.inventory', return_value=DEVICES)
        patcher.start()
        self.addCleanup(patcher.stop)

    def request(self, **change):
        return RunRequest(model='test/model', backend='llama.cpp', tier='canary', simulate=False, execution_mode='local_native', **change)

    def job(self, saved=None):
        offers, _ = choices._offers(saved, DEVICES)
        selected = next(c for c in offers['choices'] if c['revision'] == offers['all_revision'])
        return {'native_device_policy_revision': policy.descriptor(saved)['revision'] if saved else None,
                'native_device_inventory_revision': offers['inventory_revision'], 'native_device_choice': selected}

    def test_offers_are_uuid_free_and_preserve_configured_order_and_explicit_unset(self):
        unset, _ = choices._offers(None, DEVICES)
        self.assertEqual(len(unset['choices']), 3)
        self.assertNotIn('GPU-', json.dumps(unset))
        self.assertNotIn('uuid', json.dumps(unset))
        policy.set_policy([B, A])
        saved = policy.load_policy()
        offers, private = choices._offers(saved, DEVICES)
        self.assertEqual([d['uuid'] for d in private[offers['all_revision']]['devices']], [B, A])
        self.assertEqual(private[offers['preferred_single_revision']]['devices'][0]['uuid'], B)
        self.assertNotEqual(offers['inventory_revision'], unset['inventory_revision'])
        self.assertEqual(len(offers['choices']), 3)

    def test_explicit_job_choice_uses_one_fresh_probe_and_never_changes_default(self):
        policy.set_policy([B])
        saved = copy.deepcopy(policy.load_policy())
        job = self.job(saved)
        request = self.request()
        with mock.patch('infergrade.cuda_job_choices.inventory', return_value=DEVICES) as probe, mock.patch('infergrade.native_cuda_devices.inventory') as second:
            result = choices.apply_job_choice(request, job)
        self.assertEqual(result, job['native_device_choice'])
        probe.assert_called_once_with()
        second.assert_not_called()
        self.assertEqual(request.cuda_device_uuids, [B, A])
        self.assertEqual(policy.load_policy(), saved)
        policy.set_policy([A])
        self.assertEqual(environment_kwargs(request)['env']['CUDA_VISIBLE_DEVICES'], B + ',' + A)

    def test_unset_default_requires_explicit_null_and_can_request_both_without_writes(self):
        job = self.job()
        with mock.patch('infergrade.cuda_job_choices.inventory', return_value=DEVICES):
            choices.apply_job_choice(self.request(), job)
        self.assertFalse(self.directory.exists())
        for field in ('native_device_policy_revision', 'native_device_inventory_revision', 'native_device_choice'):
            incomplete = dict(job)
            incomplete.pop(field)
            with self.assertRaises(RuntimeError):
                choices.apply_job_choice(self.request(), incomplete)

    def test_stale_or_malformed_choices_fail_before_freezing(self):
        job = self.job()
        for change in ({'native_device_inventory_revision': '0' * 64}, {'native_device_choice': None},
                       {'native_device_choice': {**job['native_device_choice'], 'device_count': True}},
                       {'native_device_choice': {**job['native_device_choice'], 'uuid': A}},
                       {'native_device_choice': {**job['native_device_choice'], 'revision': '0' * 64}}):
            request = self.request()
            with mock.patch('infergrade.cuda_job_choices.inventory', return_value=DEVICES), self.assertRaises(RuntimeError):
                choices.apply_job_choice(request, {**job, **change})
            self.assertIsNone(getattr(request, '_native_cuda_selection', None))
        for physical in ((DEVICES[0],), tuple(reversed(DEVICES)),
                         (Device(A, 0, 'pci', 'Changed Card', 16384), DEVICES[1]),
                         (Device(A, 0, 'pci', 'Card A', 32768), DEVICES[1])):
            with mock.patch('infergrade.cuda_job_choices.inventory', return_value=physical), self.assertRaises(RuntimeError):
                choices.apply_job_choice(self.request(), job)

    def test_default_change_during_probe_is_rejected_and_other_lanes_preserved(self):
        job = self.job()
        def discover():
            policy.set_policy([B])
            return DEVICES
        with mock.patch('infergrade.cuda_job_choices.inventory', side_effect=discover), self.assertRaises(RuntimeError):
            choices.apply_job_choice(self.request(), job)
        for change in ({'execution_mode': 'local_container'}, {'backend': 'ollama'}, {'runtime_selector': {'accelerator': {'api': 'cpu'}}}):
            request = self.request()
            for key, value in change.items():
                setattr(request, key, value)
            self.assertIsNone(choices.apply_job_choice(request, {}))
            with self.assertRaisesRegex(RuntimeError, 'native CUDA'):
                choices.apply_job_choice(request, job)

    def test_heartbeat_does_not_wait_for_held_probe_and_never_uses_expired_inventory(self):
        entered, release = threading.Event(), threading.Event()
        now = [0.0]
        probes = []
        def discover():
            probes.append(True)
            entered.set()
            release.wait(2)
            return DEVICES
        cache = choices.InventoryCache(discover, lambda: now[0])
        self.addCleanup(release.set)
        self.assertIsNone(cache.read())
        self.assertTrue(entered.wait(1))
        with mock.patch.object(choices, '_CACHE', cache):
            result = choices.heartbeat_metadata({'native_device_policy': None, 'message': 'active job'})
            self.assertIsNone(result['native_device_choices'])
            self.assertEqual(result['message'], 'active job')
            policy.set_policy([B])
            current = policy.descriptor(policy.load_policy())
            for _ in range(10):
                self.assertIsNone(choices.heartbeat_metadata({'native_device_policy': current})['native_device_choices'])
            self.assertEqual(len(probes), 1)
            release.set()
            for _ in range(100):
                if not cache.busy:
                    break
                time.sleep(.01)
            first = choices.heartbeat_metadata({'native_device_policy': current})
            self.assertIsNotNone(first['native_device_choices'])
            all_choice = next(c for c in first['native_device_choices']['choices'] if c['revision'] == first['native_device_choices']['all_revision'])
            self.assertEqual(all_choice['devices'][0]['model'], 'Card B')
            policy.set_policy([A])
            current = policy.descriptor(policy.load_policy())
            changed = choices.heartbeat_metadata({'native_device_policy': current})
            self.assertNotEqual(changed['native_device_choices']['inventory_revision'], first['native_device_choices']['inventory_revision'])
            # An old heartbeat baseline cannot advertise a choice for a new default.
            self.assertIsNone(choices.heartbeat_metadata({'native_device_policy': None})['native_device_choices'])
            with cache.lock:
                cache.busy = True
            now[0] = choices.TTL_SECONDS + 1
            stale = choices.heartbeat_metadata({'native_device_policy': current})
            self.assertIsNone(stale['native_device_choices'])
            self.assertEqual(stale['native_device_policy'], current)
            self.assertNotIn('native_device_policy_warning', stale)

    def test_worker_rejects_stale_explicit_choice_before_doctor_or_artifacts(self):
        from infergrade.worker import execute_run_job
        job = {**self.job(), 'run_id': 'run-choice', 'run_config_id': 'config-choice',
               'native_device_inventory_revision': '0' * 64}
        request = self.request()
        with ExitStack() as stack:
            stack.enter_context(mock.patch('infergrade.cuda_job_choices.inventory', return_value=DEVICES))
            stack.enter_context(mock.patch('infergrade.transport.heartbeat_runner'))
            stack.enter_context(mock.patch('infergrade.transport.heartbeat_run_job'))
            stack.enter_context(mock.patch('infergrade.transport.fetch_run_config', return_value={}))
            stack.enter_context(
                mock.patch('infergrade.worker.job.request_from_run_config_document', return_value=request)
            )
            stack.enter_context(
                mock.patch(
                    'infergrade.worker.job.resolve_worker_output_dir', return_value=str(Path(self.tmp.name) / 'bundle')
                )
            )
            doctor = stack.enter_context(mock.patch('infergrade.worker.job.run_doctor'))
            execute = stack.enter_context(mock.patch('infergrade.worker.job.run_infergrade'))
            failure = stack.enter_context(mock.patch('infergrade.transport.fail_run_job'))

            result = execute_run_job('http://127.0.0.1:8000', job, 'worker-choice')
            self.assertFalse(result['completed'])
            self.assertIn('queue the benchmark again', result['error'])
            doctor.assert_not_called()
            execute.assert_not_called()
            failure.assert_called_once()
            self.assertIsNone(getattr(request, '_native_cuda_selection', None))
        self.assertFalse((Path(self.tmp.name) / 'bundle').exists())

    def test_exported_closed_schema_and_simulation_gate(self):
        from infergrade.contracts import load_contract_manifest, repo_root
        from infergrade.json_schema_subset import validate_json_schema
        path = repo_root() / 'schemas/json/native_cuda_job_choices.schema.json'
        self.assertIn('schemas/json/native_cuda_job_choices.schema.json', load_contract_manifest()['schema_files'])
        schema = json.loads(path.read_text())
        offers, _ = choices._offers(None, DEVICES)
        self.assertEqual(validate_json_schema(offers, schema, path), [])
        job = self.job()
        self.assertEqual(validate_json_schema(job, schema, path), [])
        for count in range(1, 17):
            candidate = copy.deepcopy(job)
            candidate['native_device_choice']['device_count'] = count
            candidate['native_device_choice']['devices'] = [copy.deepcopy(job['native_device_choice']['devices'][0]) for _ in range(count)]
            self.assertEqual(validate_json_schema(candidate, schema, path), [])
            candidate['native_device_choice']['devices'].pop()
            self.assertTrue(validate_json_schema(candidate, schema, path))
            candidate['native_device_choice']['devices'] += [copy.deepcopy(job['native_device_choice']['devices'][0])] * 2
            self.assertTrue(validate_json_schema(candidate, schema, path))
        for changed in ({**job, 'uuid': A}, {**job, 'native_device_policy_revision': False},
                        {**job, 'native_device_choice': {**job['native_device_choice'], 'device_count': True}}):
            self.assertTrue(validate_json_schema(changed, schema, path))
        request = self.request()
        request.simulate = True
        with mock.patch('infergrade.cuda_job_choices.inventory') as probe, self.assertRaises(ValueError):
            choices.apply_job_choice(request, job)
        probe.assert_not_called()

    def test_invalid_inventory_projection_and_missing_schema_never_leak_paths(self):
        tiny = (Device(A, 0, 'pci', 'Card A', 1),)
        with self.assertRaisesRegex(RuntimeError, 'no fallback'):
            choices._offers(None, tiny)
        choices._binding_schema.cache_clear()
        self.addCleanup(choices._binding_schema.cache_clear)
        with mock.patch('infergrade.cuda_job_choices.runner_root', return_value=Path(self.tmp.name) / 'private-path'):
            with self.assertRaises(RuntimeError) as failure:
                choices._binding_schema()
        self.assertNotIn('private-path', str(failure.exception))

    def test_subset_primary_order_and_maximum_inventory_are_bounded(self):
        physical = tuple(Device('GPU-%08x-aaaa-aaaa-aaaa-aaaaaaaaaaaa' % i, i, 'pci', 'Card %d' % i, 16384)
                         for i in range(16))
        saved = choices._policy([physical[7], physical[2]])
        offers, private = choices._offers(saved, physical)
        self.assertEqual(len(offers['choices']), 18)
        self.assertEqual(private[offers['all_revision']]['devices'][:2], saved['devices'])
        self.assertEqual(private[offers['preferred_single_revision']]['devices'], saved['devices'][:1])
        self.assertIn(policy.descriptor(saved)['revision'], private)
        self.assertNotIn('uuid', json.dumps(offers))

    def test_discovery_failure_clears_offer_cache_without_erasing_saved_policy(self):
        cache = choices.InventoryCache(lambda: (_ for _ in ()).throw(RuntimeError('private path')))
        cache.busy = True
        cache._refresh()
        self.assertFalse(cache.busy)
        self.assertIsNone(cache.devices)
        policy.set_policy([A])
        current = policy.descriptor(policy.load_policy())
        with mock.patch.object(choices, '_CACHE', mock.Mock(read=lambda: None)):
            metadata = choices.heartbeat_metadata({'native_device_policy': current, 'message': 'active'})
        self.assertEqual(metadata['native_device_policy'], current)
        self.assertEqual(metadata['message'], 'active')
        self.assertIsNone(metadata['native_device_choices'])
        self.assertNotIn('private path', str(metadata))


class ConfirmedMissingDeviceHeartbeatTests(unittest.TestCase):
    """An unavailable inventory alone must not invalidate a saved GPU preference."""

    setUp = CudaJobChoicesTests.setUp

    def beat(self, devices, extra=None):
        base = policy.policy_heartbeat_metadata(dict(extra or {}))
        with mock.patch.object(choices, '_CACHE', mock.Mock(read=lambda: devices)):
            return choices.heartbeat_metadata(base)

    def assert_healthy(self, metadata, offers_expected):
        self.assertNotIn('native_device_policy_warning', metadata)
        self.assertEqual(metadata['native_device_choices'] is not None, offers_expected)
        if not offers_expected:
            self.assertIn('native_device_choices_warning', metadata)

    def assert_blocked(self, metadata, saved_descriptor):
        self.assertEqual(metadata['native_device_policy_warning'], choices.MISSING_DEVICE_WARNING)
        self.assertEqual(metadata['native_device_policy'], saved_descriptor)  # preference kept, not erased
        self.assertIsNone(metadata['native_device_choices'])
        self.assertIn('native_device_choices_warning', metadata)
        self.assertNotIn('GPU-', json.dumps(metadata))

    def test_automatic_mode_never_blocks(self):
        self.assert_healthy(self.beat(DEVICES), True)
        self.assert_healthy(self.beat(None), False)  # startup, stale or inaccessible inventory
        self.assert_healthy(self.beat((DEVICES[0],)), True)  # a device disappearing is irrelevant without a saved choice

    def test_present_saved_device_is_healthy_with_fresh_or_unconfirmable_inventory(self):
        policy.set_policy([B])
        self.assert_healthy(self.beat(DEVICES), True)
        unconfirmable = self.beat(None)
        self.assert_healthy(unconfirmable, False)
        self.assertEqual(unconfirmable['native_device_policy'], policy.descriptor(policy.load_policy()))

    def test_unrelated_choices_failure_does_not_block_a_present_saved_device(self):
        policy.set_policy([B])
        with mock.patch.object(choices, '_binding_schema', side_effect=RuntimeError('schema unavailable')):
            metadata = self.beat(DEVICES)
        self.assert_healthy(metadata, False)

    def test_confirmed_missing_saved_device_sets_constant_policy_warning(self):
        policy.set_policy([B])
        saved = policy.descriptor(policy.load_policy())
        self.assert_blocked(self.beat((DEVICES[0],)), saved)

    def test_changed_saved_device_snapshot_sets_policy_warning(self):
        policy.set_policy([B])
        saved = policy.descriptor(policy.load_policy())
        changed_memory = (DEVICES[0], Device(B, 1, 'pci-b', 'Card B', 20480))
        self.assert_blocked(self.beat(changed_memory), saved)
        changed_model = (DEVICES[0], Device(B, 1, 'pci-b', 'Card C', 24576))
        self.assert_blocked(self.beat(changed_model), saved)

    def test_multi_device_preference_blocks_when_any_member_is_missing(self):
        policy.set_policy([B, A])
        saved = policy.descriptor(policy.load_policy())
        self.assert_healthy(self.beat(DEVICES), True)
        self.assert_blocked(self.beat((DEVICES[1],)), saved)

    def test_missing_device_with_expired_inventory_is_not_confirmed(self):
        policy.set_policy([B])
        cache = choices.InventoryCache(lambda: (DEVICES[0],), lambda: choices.TTL_SECONDS + 1)
        with cache.lock:
            cache.devices, cache.captured, cache.busy = (DEVICES[0],), 0.0, True  # expired, no refresh thread
        with mock.patch.object(choices, '_CACHE', cache):
            metadata = choices.heartbeat_metadata(policy.policy_heartbeat_metadata({}))
        self.assert_healthy(metadata, False)

    def test_warning_clears_on_the_next_heartbeat_once_the_device_is_back(self):
        policy.set_policy([B])
        saved = policy.descriptor(policy.load_policy())
        blocked = self.beat((DEVICES[0],))
        self.assert_blocked(blocked, saved)
        self.assert_healthy(self.beat(DEVICES, extra=blocked), True)

    def test_invalid_preference_file_keeps_existing_warning(self):
        policy.set_policy([B])
        (self.directory / 'cuda-device-policy.json').write_text('invalid JSON', encoding='utf-8')
        metadata = self.beat(DEVICES)
        self.assertNotEqual(metadata['native_device_policy_warning'], choices.MISSING_DEVICE_WARNING)
        self.assertIsNotNone(metadata['native_device_policy_warning'])
        self.assertIsNone(metadata['native_device_policy'])

    def test_heartbeat_never_starts_new_discovery_for_the_mismatch_check(self):
        policy.set_policy([B])
        with mock.patch('infergrade.cuda_job_choices.inventory', side_effect=AssertionError('no discovery')), \
                mock.patch('infergrade.native_cuda_devices.inventory', side_effect=AssertionError('no discovery')):
            self.assert_blocked(self.beat((DEVICES[0],)), policy.descriptor(policy.load_policy()))
