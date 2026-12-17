"""Kaggle orchestration checks; no network requests or real GPU allocation."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
import zipfile
from unittest.mock import patch

import test_data_integrity as fixtures
from test_data_integrity import module_from_file,ROOT

prepare=module_from_file('kaggle_preparation',ROOT/'scripts/kaggle_prepare.py')
session=module_from_file('kaggle_session',ROOT/'scripts/kaggle_session.py')
merge=module_from_file('kaggle_merge',ROOT/'scripts/merge_kaggle_results.py')
builder=module_from_file('kaggle_notebook_builder',ROOT/'tools/build_kaggle_notebooks.py')


class KaggleTests(unittest.TestCase):
    def test_embedded_bootstrap_runs_without_network_and_checks_paths(self):
        revision='a'*40
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'code'
            archived=io.BytesIO()
            with zipfile.ZipFile(archived,'w') as output:
                output.writestr('scripts/example.py','print("fixture")\n')
            with patch.object(builder.subprocess,'check_output',return_value=archived.getvalue()):
                bundle=builder.source_bundle(revision)
            def bootstrap(value):
                return builder.bootstrap_cell(revision,value).replace(
                    'CODE = Path("/kaggle/temp/unseen-iot-code-" + CODE_REVISION[:12])',
                    'CODE = Path('+repr(str(root))+')')
            with patch.object(builder.subprocess,'run') as mocked,contextlib.redirect_stdout(io.StringIO()):
                exec(bootstrap(bundle),{})
                mocked.assert_not_called()
            self.assertTrue((root/'scripts/example.py').exists())
            self.assertEqual(prepare.source_revision(root),revision)
            self.assertFalse((root/'.git').exists())
            malicious=io.BytesIO()
            with zipfile.ZipFile(malicious,'w') as output:
                output.writestr('../escape.txt','invalid')
            with self.assertRaises(ValueError):exec(bootstrap(malicious.getvalue()),{})
            self.assertFalse((Path(temp)/'escape.txt').exists())

    def test_embedded_source_revision_does_not_require_git(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);revision='a'*40
            (root/'SOURCE_REVISION').write_text(revision+'\n')
            with patch.object(prepare.subprocess,'check_output') as mocked:
                self.assertEqual(prepare.source_revision(root),revision)
                mocked.assert_not_called()
            (root/'SOURCE_REVISION').write_text('invalid')
            with self.assertRaises(ValueError):prepare.source_revision(root)

    def test_chunk_plan_preserves_the_full_study(self):
        jobs=[]
        for holdout in ['Recon','Web','Mirai']:
            for seed in [17,29,43]:
                main=session.choose_jobs(holdout,seed,'main')
                self.assertEqual(len(main),5)
                self.assertEqual(sum(len(j['pipeline']['label_fractions']) for j in main),9)
                jobs+=main+session.choose_jobs(holdout,seed,'baseline')
        for seed in [17,29,43]:jobs+=session.choose_jobs('Recon',seed,'ablations')
        self.assertEqual(len(jobs),69)
        self.assertEqual(len({j['pipeline']['id'] for j in jobs}),69)
        self.assertEqual(sum(len(session.fit_directories(Path('runs'),j)) for j in jobs),105)

    def test_expired_budget_starts_no_jobs(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            args=argparse.Namespace(output=root,threads_per_worker=1)
            with patch.object(session.subprocess,'Popen') as mocked,contextlib.redirect_stdout(io.StringIO()):
                result=session.run_queue(session.choose_jobs('Recon',17,'main'),root/'runs',root,
                                         root/'cache',args,[None],time.monotonic()-1)
            self.assertEqual(result,[]);mocked.assert_not_called()

    def test_publication_is_complete_and_preserves_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'scratch/prepared';source.mkdir(parents=True)
            (source/'_SUCCESS').write_text('prepared')
            metadata=dict(subset_for_testing_only=False,source_revision='fixture',source_records=3,
                          retained_unique_records=2,features=['a','b'])
            (source/'metadata.json').write_text(json.dumps(metadata))
            output=root/'saved/prepared_v1'
            manifest=prepare.publish(source,output,'code-fixture')
            self.assertTrue((output/'_SUCCESS').exists())
            self.assertEqual(manifest['retained_unique_records'],2)
            self.assertFalse(source.exists())
            self.assertEqual(json.loads((output/'metadata.json').read_text()),metadata)
            with self.assertRaises(ValueError):
                self._reject_subset(output,root)

    def _reject_subset(self,output,root):
        meta=json.loads((output/'metadata.json').read_text());meta['subset_for_testing_only']=True
        (output/'metadata.json').write_text(json.dumps(meta))
        prepare.publish(output,root/'other','different')

    def test_cache_identity_mismatch_is_rejected_before_skipping(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);jobs=session.choose_jobs('Recon',17,'main')
            cache=root/'cache';cache.mkdir();(cache/'metadata.json').write_text(json.dumps(dict(cache_fingerprint='expected')))
            target=root/'runs'/jobs[0]['pipeline']['id']/'pretrain';target.mkdir(parents=True)
            (target/'identity.json').write_text(json.dumps(dict(pipeline=jobs[0]['pipeline'],config={},cache_fingerprint='wrong',code_sha256='wrong')))
            args=argparse.Namespace(pretrain_epochs=30,finetune_epochs=60,batch_size=4096)
            with self.assertRaises(ValueError):session.validate_existing(root/'runs',jobs,cache,args)

    def test_cpu_worker_runs_real_training_and_saves_chunk_progress(self):
        fixtures.DataIntegrityTests.setUpClass()
        try:
            root=fixtures.DataIntegrityTests.root
            args=argparse.Namespace(prepared=fixtures.DataIntegrityTests.prepared,output=root/'kaggle_output',
                scratch=root/'kaggle_scratch',holdout='Recon',seed=17,study='main',max_train=700,eval_cap=0,
                workers=1,threads_per_worker=1,hours=.2,pretrain_epochs=1,finetune_epochs=1,batch_size=128,
                resume_runs=None,cpu_test=True)
            # The local validation environment supplies compatibility wheels to child workers.
            with contextlib.redirect_stdout(io.StringIO()):session.main(args)
            summary=json.loads((args.output/'session_summary.json').read_text())
            self.assertEqual(summary['completed_fits'],9)
            self.assertEqual(summary['status'],'complete')
            self.assertTrue(summary['test_only'])
            fits,_=merge.find_fits([args.output])
            self.assertEqual(fits,{})
        finally:
            fixtures.DataIntegrityTests.tearDownClass()
