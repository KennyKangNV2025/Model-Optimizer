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
from pathlib import Path

import pytest
import yaml
from _test_utils.examples.llm_ptq_utils import PTQCommand

_TESTSCOPE = Path(__file__).parent / "config" / "ptq_general_recipe_testscope.yaml"


def _load_commands() -> list[PTQCommand]:
    with _TESTSCOPE.open() as f:
        scope = yaml.safe_load(f)
    commands = []
    for gpu_arch, models in scope.items():
        for model, recipes in models.items():
            for recipe in recipes:
                commands.append(PTQCommand(gpu_arch=gpu_arch, model=model, recipe=recipe))
    return commands


@pytest.mark.parametrize("command", _load_commands(), ids=PTQCommand.testcase_ids)
def test_ptq_general_recipe(command):
    command.run()
