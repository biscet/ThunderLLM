"""Synthetic unit/integration fixtures; these never supply research measurements."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import bench

GOOD='load_tensors: offloaded 66/66 layers to GPU\nload_tensors: CUDA0 model buffer size = 22000.00 MiB\n'


class Planning(unittest.TestCase):
    def setUp(self):self.c=json.loads((ROOT/'configs/host.json').read_text())
    def test_every_case_disables_fit_and_requests_all_layers(self):
        for case in bench.CASES:
            p=bench.plan(self.c,case)
            for argv in [p['main_argv'],p['auxiliary_argv']]:
                if argv:
                    self.assertEqual(argv[argv.index('--fit')+1],'off')
                    self.assertEqual(argv[argv.index('--gpu-layers')+1],'all')
                    self.assertNotIn('CPU',' '.join(argv))
    def test_explicit_uuid_mapping_avoids_smi_ordinal(self):
        p=bench.plan(self.c,'single-rtx')
        self.assertEqual(p['logical_devices']['CUDA1'],self.c['gpu_uuids'][1])
        self.assertEqual(p['main_argv'][p['main_argv'].index('--device')+1],'CUDA1')
        self.assertEqual(p['main_argv'][p['main_argv'].index('--main-gpu')+1],'0')
    def test_split_modes_are_distinct(self):
        for case in ['layer','row','tensor']:
            self.assertEqual(bench.plan(self.c,case)['split_mode'],case)
    def test_draft_is_pinned_to_rtx(self):
        a=bench.plan(self.c,'draft')['main_argv']
        self.assertEqual(a[a.index('--spec-draft-device')+1],'CUDA1')
        self.assertEqual(a[a.index('--spec-draft-ngl')+1],'all')
        self.assertEqual(a[a.index('--spec-draft-override-tensor')+1],'.*=CUDA1')
    def test_auxiliary_control_changes_only_placement(self):
        a=bench.plan(self.c,'aux-isolated')['auxiliary_argv']
        b=bench.plan(self.c,'aux-colocated')['auxiliary_argv']
        self.assertEqual(a[a.index('--model')+1],b[b.index('--model')+1])
        self.assertEqual(a[a.index('--device')+1],'CUDA1')
        self.assertEqual(b[b.index('--device')+1],'CUDA0')
    def test_rejects_invalid_context_and_ratio(self):
        self.c['context_size']=128
        with self.assertRaises(bench.Refused):bench.plan(self.c,'single-v100')
        self.c['context_size']=8192;self.c['layer_ratios']=[3,0]
        with self.assertRaises(bench.Refused):bench.plan(self.c,'layer')
    def test_rejects_placement_in_ngram_arguments(self):
        self.c['ngram_args']=['--gpu-layers','0']
        with self.assertRaises(bench.Refused):bench.plan(self.c,'ngram')
    def test_unified_memory_and_llama_env_are_removed(self):
        with patch.dict(os.environ,{'GGML_CUDA_ENABLE_UNIFIED_MEMORY':'1','LLAMA_ARG_N_GPU_LAYERS':'0'}):
            env=bench.environment(self.c)
            self.assertNotIn('GGML_CUDA_ENABLE_UNIFIED_MEMORY',env)
            self.assertNotIn('LLAMA_ARG_N_GPU_LAYERS',env)


class Placement(unittest.TestCase):
    def test_complete_offload(self):
        self.assertEqual(bench.placement_proof(GOOD,[0])['status'],'verified_loader_log')
    def test_partial_offload_refused(self):
        with self.assertRaises(bench.Refused):bench.placement_proof(GOOD.replace('66/66','65/66'),[0])
    def test_cpu_weights_refused_even_if_layers_all_offloaded(self):
        for label in ['CPU','CPU_Mapped','CPU_Host']:
            with self.assertRaises(bench.Refused):bench.placement_proof(GOOD+f'{label} model buffer size = 0.01 MiB\n',[0])
    def test_cpu_compute_buffer_is_not_a_model_weight_buffer(self):
        bench.placement_proof(GOOD+'CPU compute buffer size = 50.00 MiB\n',[0])
    def test_cuda_mapped_weights_are_host_resident(self):
        for label in ['CUDA0_Mapped_Weights','CUDA1_Mapped_Weights','CUDA0_Mapped','CUDA0_Host']:
            with self.subTest(label=label), self.assertRaises(bench.Refused):
                bench.placement_proof(GOOD+f'{label} model buffer size = 994.63 MiB\n',[0])
    def test_empty_mapped_weight_buffer_is_allowed(self):
        bench.placement_proof(GOOD+'CUDA0_Mapped_Weights model buffer size = 0.00 MiB\n',[0])
    def test_cuda_mapped_compute_is_not_a_weight_buffer(self):
        bench.placement_proof(GOOD+'CUDA0_Mapped compute buffer size = 3.00 MiB\n',[0])
    def test_draft_requires_two_full_offloads_and_rtx_buffer(self):
        with self.assertRaises(bench.Refused):bench.placement_proof(GOOD,[0,1],2)
        bench.placement_proof(GOOD+'offloaded 6/6 layers to GPU\nCUDA1 model buffer size = 1200 MiB\n',[0,1],2)
    def test_unknown_log_format_refused(self):
        with self.assertRaises(bench.Refused):bench.placement_proof('server ready',[0])


class Lifecycle(unittest.TestCase):
    def test_busy_gpu_never_launches_or_stops_a_process(self):
        c=json.loads((ROOT/'configs/host.json').read_text())
        with tempfile.TemporaryDirectory() as d, patch.object(bench.platform,'system',return_value='Linux'), patch.object(bench,'gpu_snapshot',return_value={'processes_csv':c['gpu_uuids'][0]}), patch.object(bench.subprocess,'Popen') as launch:
            out=Path(d)/'busy'
            self.assertEqual(bench.run(c,bench.plan(c,'single-v100'),out),2)
            self.assertEqual(json.loads((out/'run.json').read_text())['status'],'refused')
            launch.assert_not_called()
    def test_mock_server_startup_and_cleanup(self):
        # HTTP fixture only: no CUDA, no weights, no performance values, no retained results.
        code='''import http.server,json,sys\nprint(%r,flush=True)\nclass H(http.server.BaseHTTPRequestHandler):\n def do_GET(self):\n  self.send_response(200);self.end_headers();self.wfile.write(b'{"status":"ok"}')\n def log_message(self,*args):pass\nhttp.server.HTTPServer(('127.0.0.1',int(sys.argv[sys.argv.index('--port')+1])),H).serve_forever()\n''' % GOOD
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);fake=root/'server.py';fake.write_text(code)
            server=bench.Server([sys.executable,str(fake)],dict(os.environ),root/'main',[0])
            try:
                server.start(5)
                self.assertIsNone(server.proc.poll())
                self.assertEqual(server.proof['cuda_model_buffers'],[0])
            finally:server.close()
            self.assertIsNotNone(server.proc.poll())


class Qualification(unittest.TestCase):
    def setUp(self):
        self.sample=dict(request={'cache_prompt':False},response=dict(
            tokens_evaluated=128,tokens_predicted=128,truncated=False,tokens_cached=255,
            timings=dict(cache_n=0,prompt_n=128,predicted_n=128,prompt_ms=1000,
                         predicted_ms=2000,prompt_per_second=128,predicted_per_second=63.5)))
    def test_native_decode_counts_first_token_in_output_but_not_decode_steps(self):
        q=bench.validate_sample(self.sample,128,128)
        self.assertEqual(q['decode_steps'],127)
        # tokens_cached is slot occupancy, not reused prompt tokens in this runtime.
        self.assertEqual(q['prompt_cache_reused'],0)
    def test_missing_cache_counter_is_not_assumed_zero(self):
        del self.sample['response']['timings']['cache_n']
        with self.assertRaises(bench.Refused):bench.validate_sample(self.sample,128,128)
    def test_short_prompt_processing_is_rejected(self):
        self.sample['response']['timings']['prompt_n']=127
        with self.assertRaises(bench.Refused):bench.validate_sample(self.sample,128,128)
    def test_nonzero_prompt_reuse_is_rejected(self):
        self.sample['response']['timings']['cache_n']=1
        with self.assertRaises(bench.Refused):bench.validate_sample(self.sample,128,128)
    def test_output_counter_disagreement_is_rejected(self):
        self.sample['response']['timings']['predicted_n']=127
        with self.assertRaises(bench.Refused):bench.validate_sample(self.sample,128,128)
    def test_wrong_decode_denominator_is_rejected(self):
        self.sample['response']['timings']['predicted_per_second']=64
        with self.assertRaises(bench.Refused):bench.validate_sample(self.sample,128,128)
    def test_wrong_target_cannot_be_pinned_by_changing_config(self):
        info=dict(path=bench.TARGET_NAME,size_bytes=bench.TARGET_BYTES,full_file_sha256='0'*64)
        with self.assertRaises(bench.Refused):bench.validate_model(info,'0'*64)
    def test_mapped_allocator_and_unrecognized_host_buffers_are_rejected(self):
        for suffix in ['mapped weights host buffer for device 0: 0.5 MiB without a NUMA policy',
                       'Host model buffer size = 1.00 MiB']:
            with self.subTest(suffix=suffix),self.assertRaises(bench.Refused):
                bench.placement_proof(GOOD+suffix,[0])
    def test_dlopen_library_is_hashed_from_actual_maps(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);lib=root/'libcuda.so.1';lib.write_bytes(b'synthetic library fixture')
            st=lib.stat();device=f'{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}'
            raw=f'1000-2000 r-xp 00000000 {device} {st.st_ino} {lib}\n'
            def factory(value):
                return SimpleNamespace(read_text=lambda:raw) if str(value)=='/proc/123/maps' else Path(value)
            with patch.object(bench,'Path',side_effect=factory):
                info=bench.mapped_libraries(123,root,'test')
            self.assertEqual(info[str(lib.resolve())]['sha256'],bench.sha(lib))


if __name__=='__main__':unittest.main()
