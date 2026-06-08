"""GGUF Modifier — llama.cpp 格式导出.

端侧部署标配 (Mac Metal / CPU), 支持 Q2_K ~ Q8_0。
工具: llama.cpp 的 convert_hf_to_gguf.py + llama-quantize。
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Optional, TYPE_CHECKING

from ..modifier_base import QuantModifier

if TYPE_CHECKING:
    from ...core.types import ModifierConfig, LayerQuantSpec

logger = logging.getLogger(__name__)

_GGUF_TYPE_MAP = {
    2: "q2_k", 3: "q3_k_m", 4: "q4_k_m",
    5: "q5_k_m", 6: "q6_k", 8: "q8_0", 16: "f16",
}


class GGUFModifier(QuantModifier):
    name = "gguf"
    requires_calibration = False
    requires_gpu = False

    def initialize(self, model_path: str, config: ModifierConfig) -> None:
        self._model_path = model_path
        self._config = config

    def quantize(
        self,
        model_path: str,
        layer_specs: list[LayerQuantSpec],
        calib_data_dir: str,
        output_dir: str,
    ) -> str:
        config = self._config if hasattr(self, "_config") else None
        bits = layer_specs[0].weight_bits if layer_specs else 4

        if config and config.gguf_type:
            quant_type = config.gguf_type
        else:
            quant_type = _GGUF_TYPE_MAP.get(bits, "q4_k_m")

        fp16_gguf = Path(output_dir) / "model-fp16.gguf"
        convert_script = _find_convert_script()
        if convert_script is None:
            raise FileNotFoundError(
                "llama.cpp convert_hf_to_gguf.py not found. "
                "Install: git clone https://github.com/ggerganov/llama.cpp"
            )

        subprocess.run(
            ["python", convert_script, model_path,
             "--outfile", str(fp16_gguf), "--outtype", "f16"],
            check=True,
        )

        if quant_type == "f16":
            logger.info(f"GGUF F16 (no quantization) -> {fp16_gguf}")
            return output_dir

        quantize_bin = shutil.which("llama-quantize")
        if quantize_bin is None:
            raise FileNotFoundError("llama-quantize not found in PATH")

        output_gguf = Path(output_dir) / f"model-{quant_type}.gguf"
        subprocess.run(
            [quantize_bin, str(fp16_gguf), str(output_gguf), quant_type.upper()],
            check=True,
        )

        fp16_gguf.unlink(missing_ok=True)
        logger.info(f"GGUF {quant_type} done -> {output_gguf}")
        return output_dir

    def finalize(self, output_dir: str) -> None:
        pass


def _find_convert_script() -> Optional[str]:
    candidates = [
        Path.home() / "llama.cpp" / "convert_hf_to_gguf.py",
        Path("/usr/local/share/llama.cpp/convert_hf_to_gguf.py"),
        Path("./llama.cpp/convert_hf_to_gguf.py"),
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    return shutil.which("convert_hf_to_gguf.py")
