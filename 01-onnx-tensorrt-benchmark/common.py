"""Shared helpers: data loading, timing, TensorRT build (FP32 / INT8) and run."""
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"    # ONNX files, engines, calibration caches (not committed)
RES = HERE / "results"      # numbers and figures (committed)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
LOG = trt.Logger(trt.Logger.ERROR)

# TUM RGB-D sequences (640x480 colour frames). Calibration and test use different sequences.
CALIB_SEQS = ["rgbd_dataset_freiburg1_room", "rgbd_dataset_freiburg2_xyz", "rgbd_dataset_freiburg1_desk2"]
TEST_SEQS = ["rgbd_dataset_freiburg3_long_office_household", "rgbd_dataset_freiburg1_desk"]


def frame_paths(root: str, seqs: list, per_seq: int) -> list:
    """Pick `per_seq` evenly spaced colour frames from each sequence."""
    out = []
    for s in seqs:
        files = sorted((Path(root) / s / "rgb").glob("*.png"))
        idx = np.linspace(0, len(files) - 1, per_seq).round().astype(int)
        out += [files[i] for i in idx]
    return out


def load_frame(path, size: int) -> torch.Tensor:
    """Read one frame, resize it to size x size, normalise, return a (3, size, size) tensor."""
    img = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
    x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def load_frames(paths, size: int) -> torch.Tensor:
    return torch.stack([load_frame(p, size) for p in paths])


def time_gpu(fn, warmup: int = 30, runs: int = 300) -> dict:
    """Time fn() on the GPU, one synchronised forward pass per run. Times are in milliseconds."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t = np.empty(runs)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for i in range(runs):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        t[i] = start.elapsed_time(end)
    med = float(np.median(t))
    return {"median_ms": med, "mean_ms": float(t.mean()), "p95_ms": float(np.percentile(t, 95)),
            "p99_ms": float(np.percentile(t, 99)), "fps": 1000.0 / med, "runs": runs}


SKIP_TYPES = {trt.LayerType.CONSTANT, trt.LayerType.SHAPE, trt.LayerType.SHUFFLE, trt.LayerType.SLICE,
              trt.LayerType.CONCATENATION, trt.LayerType.GATHER, trt.LayerType.IDENTITY}


class _CalibratorBase:
    """Feeds calibration frames to TensorRT one at a time from GPU memory."""

    def __init__(self, frames: torch.Tensor, cache_path: Path):
        self.base.__init__(self)
        self.frames, self.cache_path, self.i = frames, cache_path, 0
        self.buf = torch.empty((1,) + tuple(frames.shape[1:]), dtype=torch.float32, device="cuda")

    def get_batch_size(self):
        return 1

    def get_batch(self, names):
        if self.i >= len(self.frames):
            return None
        self.buf.copy_(self.frames[self.i:self.i + 1])
        self.i += 1
        return [self.buf.data_ptr()]

    def read_calibration_cache(self):
        return self.cache_path.read_bytes() if self.cache_path.exists() else None

    def write_calibration_cache(self, cache):
        self.cache_path.write_bytes(cache)


class EntropyCalibrator(_CalibratorBase, trt.IInt8EntropyCalibrator2):
    base = trt.IInt8EntropyCalibrator2


class MinMaxCalibrator(_CalibratorBase, trt.IInt8MinMaxCalibrator):
    base = trt.IInt8MinMaxCalibrator


CALIBRATORS = {"entropy": EntropyCalibrator, "minmax": MinMaxCalibrator}


def build_engine(onnx_path: Path, engine_path: Path, calib_frames: torch.Tensor = None,
                 keep_fp32=None, calib_cache: Path = None, calibrator: str = "entropy") -> dict:
    """Build a TensorRT engine. FP32 by default; INT8 when calibration frames are given.

    keep_fp32(layer) -> bool marks layers that must stay in FP32 inside an INT8 engine.
    """
    import time
    builder = trt.Builder(LOG)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, LOG)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if calib_frames is not None:
        config.set_flag(trt.BuilderFlag.INT8)
        cal = CALIBRATORS[calibrator](calib_frames, calib_cache or engine_path.with_suffix(".calib"))
        config.int8_calibrator = cal
        if keep_fp32 is not None:
            config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
            n_kept = 0
            for i in range(network.num_layers):
                layer = network.get_layer(i)
                if layer.type in SKIP_TYPES or any(layer.get_output(j).dtype != trt.float32
                                                   for j in range(layer.num_outputs)):
                    continue  # constants, shape maths and integer tensors carry no precision choice
                if keep_fp32(layer):
                    layer.precision = trt.float32
                    for j in range(layer.num_outputs):
                        if layer.get_output(j).dtype == trt.float32:
                            layer.set_output_type(j, trt.float32)
                    n_kept += 1
            print(f"  kept {n_kept} of {network.num_layers} layers in FP32")
    t0 = time.time()
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("engine build failed")
    engine_path.write_bytes(blob)
    return {"build_s": round(time.time() - t0, 1), "engine_mb": round(engine_path.stat().st_size / 1e6, 1)}


class TrtRunner:
    """Run an engine with torch CUDA tensors as its input and output buffers (batch 1)."""

    def __init__(self, engine_path: Path):
        self.engine = trt.Runtime(LOG).deserialize_cuda_engine(engine_path.read_bytes())
        self.ctx = self.engine.create_execution_context()
        self.buf, self.inp, self.out = {}, None, None
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            self.buf[name] = torch.empty(tuple(self.engine.get_tensor_shape(name)), dtype=torch.float32, device="cuda")
            self.ctx.set_tensor_address(name, self.buf[name].data_ptr())
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inp = name
            else:
                self.out = name
        self.stream = torch.cuda.current_stream().cuda_stream

    def __call__(self, x: torch.Tensor = None) -> torch.Tensor:
        if x is not None:
            self.buf[self.inp].copy_(x)
        self.ctx.execute_async_v3(self.stream)
        torch.cuda.current_stream().synchronize()
        return self.buf[self.out]


def export_onnx(net: torch.nn.Module, example: torch.Tensor, path: Path, opset: int = 17):
    import onnx
    torch.onnx.export(net.cpu().eval(), example.cpu(), str(path), input_names=["input"],
                      output_names=["output"], opset_version=opset, do_constant_folding=True)
    onnx.checker.check_model(onnx.load(str(path)))


def env_info() -> dict:
    import platform
    return {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "tensorrt": trt.__version__,
            "cuda": torch.version.cuda, "python": platform.python_version()}
