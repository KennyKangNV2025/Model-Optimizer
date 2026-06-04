# SPDX-FileCopyrightText: Copyright (c) 2023-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from pathlib import Path

import yaml
from _test_utils.examples.run_command import run_example_command

_MODELS_YAML = (
    Path(__file__).resolve().parents[2] / "_test_utils" / "examples" / "llm_ptq_models.yaml"
)


def _dataset_path(default_value: str) -> str:
    return os.environ.get("MODELOPT_DATASET_PATH", default_value)


def _model_path(default_value: str) -> str:
    return os.environ.get("MODELOPT_MODEL_PATH", default_value)


def _export_path(default_value: str) -> str:
    return os.environ.get("MODELOPT_EXPORT_PATH", default_value)


def _load_models_config() -> dict:
    with _MODELS_YAML.open() as f:
        return yaml.safe_load(f)


class PTQCommand:
    def __init__(self, gpu_arch: str, model: str, recipe: str):
        self.gpu_arch = gpu_arch
        self.model = model
        self.recipe = recipe

        models_config = _load_models_config()
        if model not in models_config:
            raise KeyError(f"Model '{model}' not found in {_MODELS_YAML}")
        ptq_cmd_args = models_config[model].get("ptq_cmd_args", {})

        dataset_path = _dataset_path("/local/cnn_dailymail")
        model_path = _model_path(f"/local/${model}")
        export_path = _export_path(f"/local/{model}-{recipe}")
        cmd = [
            "python",
            "hf_ptq.py",
            "--dataset",
            f"{dataset_path}",
            "--model",
            f"{model_path}",
            "--recipe",
            f"general/ptq/{recipe}",
        ]
        for key, value in ptq_cmd_args.items():
            if isinstance(value, bool):
                if value:
                    cmd.append(f"--{key}")
            else:
                cmd.extend([f"--{key}", str(value)])
        cmd.extend(
            [
                "--export_path",
                f"{export_path}",
                "--trust_remote_code",
            ]
        )
        self.ptq_cmd = cmd

    def run(self):
        ptq_cmd = " ".join(str(x) for x in self.ptq_cmd)
        print(f"ptq_cmd: {ptq_cmd}")
        run_example_command(self.ptq_cmd, "llm_ptq")

    def testcase_ids(self):
        return f"{self.gpu_arch}_{self.model}_{self.recipe}".replace(",", "_")
