import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from infergrade import native_ifeval
from infergrade.capabilities import _benchmark_spec_for_request, capability_images_for_request
from infergrade.models import RunRequest


class NativeIFEvalExecutionTests(unittest.TestCase):
    def _fixture(self, root):
        manifest = {'source_files': {}, 'nltk_resources': {}, 'dataset': {'sha256': hashlib.sha256(b'fixture').hexdigest()}}
        (root / 'manifest.json').write_text(json.dumps(manifest))
        data = root / 'source/instruction_following_eval/data/input_data.jsonl'
        data.parent.mkdir(parents=True)
        data.write_bytes(b'fixture')
        (root / 'bootstrap.py').write_text('raise AssertionError("must not execute")')
        (root / 'python').write_text('not an interpreter')
        manifest_sha = native_ifeval._digest(root / 'manifest.json')
        receipt = {'schema_version':'infergrade.native_ifeval_receipt.v1', 'protocol_id':native_ifeval.PROTOCOL_ID,
                   'container_parity':'unqualified_distinct_protocol', 'target':'fixture', 'python_version':native_ifeval.PYTHON_VERSION,
                   'manifest_sha256':manifest_sha, 'executable':'python', 'links':{},
                   'files':{p.relative_to(root).as_posix():native_ifeval._digest(p) for p in root.rglob('*') if p.is_file()}}
        path = root / native_ifeval.RECEIPT_NAME
        path.write_text(json.dumps(receipt))
        trusted = SimpleNamespace(IDENTITY={'target':'fixture','manifest_sha256':manifest_sha,'receipt_sha256':native_ifeval._digest(path)})
        return receipt, trusted, manifest_sha

    def test_self_rehashed_receipt_cannot_authorize_changed_bootstrap(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            receipt, trusted, manifest_sha = self._fixture(root)
            with mock.patch.object(native_ifeval, '_target', return_value='fixture'), mock.patch.object(native_ifeval, 'MANIFEST_SHA256', manifest_sha), mock.patch.dict(sys.modules, {'infergrade._native_ifeval_identity':trusted}):
                native_ifeval.verify_bundle(root)
                (root / 'bootstrap.py').write_text('changed executable code')
                receipt['files']['bootstrap.py'] = native_ifeval._digest(root / 'bootstrap.py')
                (root / native_ifeval.RECEIPT_NAME).write_text(json.dumps(receipt))
                with mock.patch.object(native_ifeval, '_execute', side_effect=AssertionError('must not execute')):
                    with self.assertRaisesRegex(ValueError, 'trusted package identity'):
                        native_ifeval.preflight(root)

    def test_unrecorded_dependency_and_manifest_change_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            receipt, trusted, manifest_sha = self._fixture(root)
            with mock.patch.object(native_ifeval, '_target', return_value='fixture'), mock.patch.object(native_ifeval, 'MANIFEST_SHA256', manifest_sha), mock.patch.dict(sys.modules, {'infergrade._native_ifeval_identity':trusted}):
                (root / 'injected.py').write_text('pass')
                with self.assertRaisesRegex(ValueError, 'unrecorded file'):
                    native_ifeval.verify_bundle(root)
                (root / 'injected.py').unlink()
                (root / 'manifest.json').write_text('{}')
                with self.assertRaisesRegex(ValueError, 'file verification'):
                    native_ifeval.verify_bundle(root)

    def test_native_assistant_selection_does_not_mutate_container_spec(self):
        native = RunRequest(model='fixture', backend='llama.cpp', use_case='general_assistant', tier='canary', capability='auto', execution_mode='local_native')
        container = RunRequest(model='fixture', backend='llama.cpp', use_case='general_assistant', tier='canary', capability='auto', execution_mode='local_container')
        self.assertEqual(_benchmark_spec_for_request(native,'ifeval').execution_mode,'native_evaluator')
        self.assertEqual(_benchmark_spec_for_request(container,'ifeval').execution_mode,'container')
        self.assertEqual(capability_images_for_request(native),[])
        self.assertEqual(capability_images_for_request(container)[0]['benchmark_id'],'ifeval')

    def test_quarantined_ifeval_tasks_keep_raw_outcomes_without_qualified_scores(self):
        from infergrade.capabilities import _write_ifeval_capability_run_artifact
        request = RunRequest(model='unit-test-fixture', backend='llama.cpp', tier='canary', execution_mode='local_native')
        spec = _benchmark_spec_for_request(request,'ifeval')
        cases = [{'case_id':str(i),'prompt':'fixture '+str(i),'instruction_id_list':['fixture_instruction']} for i in range(25)]
        predictions = [{'case_id':row['case_id'],'response':'fixture response','generation_status':'completed'} for row in cases]
        scored = [{'prompt':row['prompt'],'response':'fixture response','instruction_id_list':row['instruction_id_list'],
                   'follow_instruction_list':[True],'follow_all_instructions':True} for row in cases]
        summary = {'status':'not_comparable','primary_metric':{'value':None},
                   'metrics':{'total_count':25,'prompt_strict_correct_count':25},
                   'output_shape_gate':{'status':'blocked'},'native_evaluator':{'protocol_id':native_ifeval.PROTOCOL_ID}}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'benchmark_metadata.json').write_text(json.dumps({'selection_sha256':hashlib.sha256('\n'.join(sorted(row['case_id'] for row in cases)).encode()).hexdigest()}))
            for name in ('strict_results.jsonl','loose_results.jsonl'):
                (root/name).write_text(''.join(json.dumps(row)+'\n' for row in scored))
            path = _write_ifeval_capability_run_artifact(request,spec,str(root),cases,predictions,summary)
            artifact = json.loads(Path(path).read_text())
            self.assertEqual(artifact['summary']['not_comparable_count'],25)
            self.assertEqual(artifact['summary']['passed_count'],0)
            for task in artifact['tasks']:
                self.assertEqual(task['state'],'not_comparable')
                self.assertIsNone(task['score'])
                self.assertIsNone(task['scorer_type'])
                self.assertEqual(task['strict_raw_prompt_score'],1.0)
            scored[0]['response']='different response'
            (root/'strict_results.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in scored))
            with self.assertRaisesRegex(ValueError,'generated response'):
                _write_ifeval_capability_run_artifact(request,spec,str(root),cases,predictions,summary)

    def test_child_environment_drops_credentials_and_host_python_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'bootstrap.py').write_text('import os;assert "HF_TOKEN" not in os.environ;assert "PYTHONPATH" not in os.environ;print("ok")')
            with mock.patch.dict(os.environ, {'HF_TOKEN':'fixture-only', 'PYTHONPATH':'fixture-only'}):
                result = native_ifeval._execute(root, {'executable':sys.executable}, [])
            self.assertEqual(result.strip(), b'ok')

    def test_probe_failure_does_not_replay_evaluated_text(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'bootstrap.py').write_text('import sys;sys.stderr.write("fixture sensitive response");raise SystemExit(1)')
            with self.assertRaisesRegex(RuntimeError, 'no score was accepted') as error:
                native_ifeval._execute(root, {'executable':sys.executable}, [])
            self.assertNotIn('fixture sensitive response',str(error.exception))


if __name__ == '__main__':
    unittest.main()
