"""Full FP32 comparison with the official mini_val benchmark protocol, including provenance."""
from pathlib import Path
from time import perf_counter

from tools import benchmark_occupancy as benchmark
from tools.online_stream import fast_occfusion_runtime as runtime


class ExactProjectionSession(benchmark.BaselineSession):
    def __init__(self,context,warmup_forwards):
        super().__init__(context,warmup_forwards)
        runtime.accelerate_preprocessor(self.model.data_preprocessor)
        stats = runtime.install_cached_csr_view_transform(self.model,optimized=True,exact=True)
        if not stats['patched_modules']:
            raise ValueError('No compatible projection layer')
        self.initialization['projection_stats']=stats

    def predict(self,*args,**kwargs):
        try:
            return super().predict(*args,**kwargs)
        finally:
            # Limit retained blocks between variable-size frames on the 4 GiB WSL GPU.
            # The benchmark wall-clock timer includes this cost.
            if self.device.type=='cuda' and self.torch.cuda.memory_reserved(self.device)>3*1024**3:
                self.torch.cuda.empty_cache()


def main():
    args = benchmark.parse_args()
    out = benchmark.inference.repo_path(args.out_dir)
    with benchmark.output_lock(out,args.resume):
        start = perf_counter()
        context = benchmark.prepare_context(args)
        shared = context['shared']
        for path in (Path(__file__),Path(runtime.__file__)):
            shared['source_hashes'][path.resolve().relative_to(benchmark.ROOT).as_posix()] = benchmark.inference.file_hash(path)
        shared['runtime'] = 'exact_projection_csr_and_stable_voxel_packing'
        context['shared_fingerprint'] = benchmark.fingerprint(shared)
        context['setup_wall_s'] = perf_counter()-start
        context['bootstrap_wall_s'] = start-benchmark.PROCESS_STARTED
        result = benchmark.execute(args,context,session_factory=ExactProjectionSession)
        print(result['status'],result['successful_frame_count'],result['failed_frame_count'])
        return 0 if result['status']=='complete' else 2


if __name__=='__main__':
    raise SystemExit(main())
